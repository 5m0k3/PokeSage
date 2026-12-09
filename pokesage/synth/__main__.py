"""python -m pokesage.synth <command>  (docs/dataset_a.md)

  templates                   table Q&A by code (no LLM)            -> data/synth/templates.jsonl
  manifest [--pilot [NAME]]   plan every LLM call                   -> data/synth[/pilot[_<name>]]/batches/
  run [--pilot [NAME]]        generate -> check -> [judge] -> retry, until done, the budget or a stop; re-run to resume
  status [--pilot [NAME]]    progress, pass rates, spend per 5-hour window
  sample [--pilot [NAME]]    stratified samples + sources for review (/synth-review) -> reviews/
                              --blind: paired, model-hidden spot-check file + .map.json
  compare [--pilot NAME]     per-model pass rates, costs, scores   -> reviews/model-compare-*.md
  waves                       per bucket: pending calls, est. $ and hours (the main run's wave plan; no API)
  regen --pilot NAME [--limit-batches N]   re-pack one bucket x tier for another model (`replace` rule) -> its root
  build                       final train/val files                 -> data/synth/final/

`--pilot` with no value is the original Haiku/Sonnet pilot (data/synth/pilot); `--pilot models` is the
model-comparison pilot (configs/synth.yaml `pilot_models`, data/synth/pilot_models).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pokesage.ingest.common import setup_logging

from . import build, compare, context, manifest, regen, templates, validate
from .worker import DIRS, STOP_FILE, Runner, account_spend, provider_cfg, window_spend

log = logging.getLogger("pokesage.synth")


def judges_for(pilot: str | None) -> list[str]:
    """The judge(s) for a root: a named pilot's primary + shadow judge, or the production judge."""
    cfg = context.config()
    pm = cfg.get(f"pilot_{pilot}") if pilot and pilot != "pilot" else None
    if pm:
        return [pm["judge"]] + ([pm["shadow_judge"]] if pm.get("shadow_judge") else [])
    return [cfg["models"].get("judge")]  # None: no LLM judge (code checks + in-session spot checks)


def run(root: Path, args: argparse.Namespace) -> None:
    cfg = context.config()["run"]
    pc = context.config().get(f"pilot_{args.pilot}") if args.pilot and args.pilot != "pilot" else None
    r = Runner(root, args.workers or cfg["workers"], cfg["effort"], cfg["timeout_s"], budget_usd=args.budget_usd,
               offpeak_only=args.offpeak_only, prompts=(pc or {}).get("prompts"))
    r.retries_only = args.retries_only
    if args.wave_usd is not None:  # a cap for this wave alone, on top of what this dir has already spent
        r.budget = min(r.budget if r.budget is not None else float("inf"), r.spent + args.wave_usd)
    judges = judges_for(args.pilot)
    judge = judges[0]
    while not r.stop.is_set():  # each pass: new outputs create judge batches and retries for the next pass
        n = r.run("generate", args.bucket, args.max_calls, args.model)
        validate.check(root)
        if not args.no_judge and judge:
            pm = context.config().get(f"pilot_{args.pilot}") if args.pilot and args.pilot != "pilot" else {}
            validate.plan_judging(root, judges, cfg["batch_tokens"], (pm or {}).get("cap_per_batch"))
            n += r.run("judge", None, args.max_calls)  # --model names a generator; judge batches are blind to it
        if not args.no_judge:  # judge None: retries come from code-check fails alone
            n += validate.plan_retries(root, cfg["max_attempts"], judge, code_only=not judge)
        if not n or args.max_calls:
            break
    if r.limit_message:
        log.warning("stopped cleanly. Fix it and run the same command:\n  %s", r.limit_message)
    status(root, judge)
    if STOP_FILE.exists():  # CLAUDE.md: a policy event halts all work until a human has read it
        print(f"\n{'!' * 72}\nPOLICY STOP: {STOP_FILE}\nAll work is halted. Read the file, then delete it to continue."
              f"\n{'!' * 72}")
        raise SystemExit(2)
    if r.limit_message:  # a cap, window or peak hours stopped it: a wave script must not go on to the next bucket
        raise SystemExit(3)


def status(root: Path, judge: str | None = None) -> None:
    for kind, (src, dst) in DIRS.items():
        total = len(list((root / src).glob("*.json")))
        done = len(list((root / dst).glob("*.jsonl")))
        print(f"{kind:9} batches: {done}/{total} done, {len(list((root / 'errors').glob('*.txt')))} with errors")
    states = validate.slot_states(root, judge, code_only=not judge)
    by = defaultdict(Counter)
    rate = defaultdict(Counter)
    for st in states.values():
        row = next((r for r in st["rows"] if not r.get("missing")), None)
        if row:
            by[row["bucket"]][st["state"]] += 1
            rate[(row["model"], row["complexity"][:2])][st["state"]] += 1
    print("\nslots by bucket (pass / fail / pending / skip):")
    for b, c in sorted(by.items()):
        print(f"  {b:12} {c['pass']:6} {c['fail']:6} {c['pending']:6} {c['skip']:6}")
    print(f"\njudge pass rate by model x tier (judged slots only, judge: {judge or 'any'}):")
    for (m, t), c in sorted(rate.items()):
        judged = c["pass"] + c["fail"]
        print(f"  {m:7} {t}  {c['pass'] / judged:6.1%} of {judged}" if judged else f"  {m:7} {t}  -")
    _spend(root)


def _spend(root: Path) -> None:
    now, history = datetime.now(timezone.utc), account_spend()
    for prov, pc in (context.config().get("providers") or {}).items():
        if pc.get("window_usd"):  # account-wide, every ledger: the plan's caps don't care which dir spent it
            w = window_spend(history, prov, now)
            print(f"\n{prov} account spend: 5h ${w['5h'][0]:.2f} of ${pc['window_usd']:.2f} guard, "
                  f"week ${w['week'][0]:.2f} of ${pc['week_usd']:.2f} guard")
    ledger = root / "ledger.jsonl"
    if not ledger.exists():
        return
    calls = [json.loads(line) for line in ledger.open(encoding="utf-8")]
    windows: list[list[dict]] = []
    for c in sorted(calls, key=lambda c: c["ts"]):  # a 5-hour window opens at the first call after the last one
        t = datetime.fromisoformat(c["ts"])
        if not windows or t - datetime.fromisoformat(windows[-1][0]["ts"]) > timedelta(hours=5):
            windows.append([])
        windows[-1].append(c)
    cost = Counter()
    for c in calls:
        cost[c["model"]] += c["cost_usd"]
    print("\nspend ($): "
          + ", ".join(f"{m} ${v:.2f}" for m, v in cost.items()))
    for w in windows:
        print(f"  window from {w[0]['ts'][:16]}: {len(w)} calls, ${sum(c['cost_usd'] for c in w):.2f}")
    gen = [c for c in calls if c["kind"] == "generate"]
    left = len(list((root / "batches").glob("*.json"))) - len(list((root / "raw").glob("*.jsonl")))
    if gen and left > 0:
        per = sum(c["cost_usd"] for c in gen) / len(gen)
        print(f"  ~{left} generation batches left, ~${per * left:.2f} at the average so far (plus judging)")


def sample(root: Path, n: int, failed: bool, judge: str | None = None) -> Path:
    """n samples spread over bucket x tier (passed, or failed with their reasons), each with its source,
    written as one Markdown file for the Opus reviewer."""
    rng = random.Random()
    states = [st for st in validate.slot_states(root, judge, code_only=not judge).values()
              if st["state"] == ("fail" if failed else "pass")]
    cells = defaultdict(list)
    for st in states:
        r = st["rows"][0]
        if not any(x.get("missing") for x in st["rows"]):  # a slot the model never wrote has nothing to show
            cells[(r["bucket"], r["complexity"][:2])].append(st)
    picked = []
    while len(picked) < n and any(cells.values()):
        for k in list(cells):
            if cells[k] and len(picked) < n:
                picked.append(cells[k].pop(rng.randrange(len(cells[k]))))
    sources = {j["job_id"]: validate.grounding(j) for p in (root / "batches").glob("*.json")
               for j in json.loads(p.read_text(encoding="utf-8"))["jobs"]}
    out = [f"# {'Failed' if failed else 'Passed'} samples ({len(picked)}), {datetime.now():%Y-%m-%d %H:%M}\n"]
    for i, st in enumerate(picked, 1):
        r0 = st["rows"][0]
        out.append(f"## {i}. {r0['bucket']} · {r0['persona']} · {r0['complexity']} · {r0['model']} · `{r0['slot_key']}`")
        if st["reason"]:
            out.append(f"**Failed because:** {st['reason']}")
        for r in st["rows"]:
            out.append(f"**Q:** {r['question']}\n\n**Reasoning:** {r['reasoning'] or '—'}\n\n**A:** {r['answer']}"
                       + (f"\n\n**Evidence:** {r['evidence']}" if r.get("evidence") else ""))
        out.append("<details><summary>source</summary>\n\n" + sources.get(r0["job_id"], "")[:6000] + "\n\n</details>\n")
    path = root / "reviews" / f"sample-{'failed-' if failed else ''}{datetime.now():%Y%m%d-%H%M}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(out), encoding="utf-8")
    return path


def waves(root: Path, workers: int) -> str:
    """The main run's wave plan: per bucket (config order), pending calls and samples, estimated $ and hours from
    this dir's measured $ and seconds per written sample (fallback: the CommandCode smoke test 2026-11-07,
    $0.00083 and 14.6 s per sample; hours are an upper bound, as bigger calls are cheaper per sample). No API."""
    led = [json.loads(line) for line in (root / "ledger.jsonl").open(encoding="utf-8")] \
        if (root / "ledger.jsonl").exists() else []
    gen = [c for c in led if c["kind"] == "generate"]
    written = sum(1 for f in (root / "raw").glob("*.jsonl") for r in map(json.loads, f.open(encoding="utf-8"))
                  if not r.get("skip")) if gen else 0
    usd = sum(c["cost_usd"] for c in gen) / written if written else 0.00083
    secs = sum(c["secs"] for c in gen) / written if written else 14.6
    calls, samples = Counter(), Counter()
    for p in Runner(root, 1, "low", 1).pending("generate"):
        b = p.stem.removeprefix("retry-").split("-")[0]
        calls[b] += 1
        samples[b] += sum(2 if s["twin"] else 1 for j in json.loads(p.read_text(encoding="utf-8"))["jobs"]
                          for s in j["slots"])
    rows = ["| bucket | pending calls | samples | est. $ (x1.15 retries) | est. hours (upper bound) |",
            "|---|---|---|---|---|"]
    for b in [*context.config()["buckets"], "**all**"]:
        n, c = (sum(samples.values()), sum(calls.values())) if b == "**all**" else (samples[b], calls[b])
        if n:
            rows.append(f"| {b} | {c} | {n} | {n * usd * 1.15:.2f} | {n * secs / workers / 3600:.1f} |")
    return (f"$/sample {usd:.5f}, s/sample {secs:.1f}, {workers} workers; off-peak prices (peak hours cost 2x)\n\n"
            + "\n".join(rows))


def blind(root: Path, quota: dict[str, int] | None, seed: int = 0, bucket: str | None = None) -> Path:
    """The spot check's input: `quota` slots per tier, taken from slots every model wrote cleanly (a paired
    comparison), or with `quota` None EVERY slot with whatever each model kept, each slot's source shown ONCE with every model's sample under a short code, shuffled, so the
    reviewer can't tell the models apart. The code -> sample id map goes to a separate .map.json."""
    rng = random.Random(seed)
    by_slot: dict[str, list[dict]] = defaultdict(list)
    for (key, _), st in validate.slot_states(root, code_only=True).items():
        if st["state"] == "pass" and (not bucket or st["rows"][0].get("bucket") == bucket):
            by_slot[key].append(st)
    models = {m for (_, m) in validate.slot_states(root, code_only=True)}
    full = sorted(k for k, sts in by_slot.items() if {s["rows"][0]["model"] for s in sts} == models)
    picked = sorted(by_slot) if quota is None else []
    rng.shuffle(picked)
    for tier, n in (quota or {}).items():
        cands = [k for k in full if by_slot[k][0]["rows"][0]["complexity"].startswith(tier)]
        picked += rng.sample(cands, min(n, len(cands)))
    jobs = {j["job_id"]: j for p in (root / "batches").glob("*.json")
            for j in json.loads(p.read_text(encoding="utf-8"))["jobs"]}
    codes, out = {}, [f"# Blind spot check ({len(picked)} slots × {len(models)} models), {datetime.now():%Y-%m-%d}\n",
                      "Each slot: its source once, then one sample per model in random order. Record a verdict per "
                      "code (pass/fail, and for a fail the wrong or unsupported claim).\n"]
    for i, key in enumerate(picked, 1):
        r0 = by_slot[key][0]["rows"][0]
        j = jobs[r0["job_id"]]
        out.append(f"## Slot {i}: {r0['bucket']} · {r0['persona']} · {r0['complexity']}"
                   + (f" · premise {r0['premise']}" if r0.get("premise") else ""))
        out.append("<details><summary>source</summary>\n\n" + j["source"] + "\n\n</details>")  # whole: claims cite its tail
        if j.get("facts"):
            out.append("<details><summary>facts</summary>\n\n" + j["facts"] + "\n\n</details>")
        sts = by_slot[key][:]
        rng.shuffle(sts)
        for st in sts:
            for r in st["rows"]:
                code = f"s{len(codes) + 1}"
                codes[code] = r["id"]
                out.append(f"### {code}\n\n**Q:** {r['question']}\n\n**Reasoning:** {r['reasoning'] or '—'}\n\n"
                           f"**A:** {r['answer']}" + (f"\n\n**Evidence:** {r['evidence']}" if r.get("evidence") else ""))
    path = root / "reviews" / f"blind-{datetime.now():%Y%m%d-%H%M}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(out) + "\n", encoding="utf-8")
    path.with_suffix(".map.json").write_text(json.dumps(codes, indent=1), encoding="utf-8")
    return path


def recheck(root: Path, judge: str | None) -> str:
    """Re-run TODAY's code checks over everything generated so far, so a rule found in a newer wave also catches
    the same error in older waves, then plan retries for every newly failing slot with attempts left. The old
    checked/ files move to _checked_history/<time>/ (nothing is deleted); raw/ is never touched."""
    hist = root / "_checked_history" / datetime.now().strftime("%Y%m%d-%H%M%S")
    hist.mkdir(parents=True, exist_ok=True)
    before = Counter(st["state"] for st in validate.slot_states(root, judge, code_only=not judge).values())
    for f in (root / "checked").glob("*.jsonl"):
        f.rename(hist / f.name)
    n = validate.check(root)
    after = Counter(st["state"] for st in validate.slot_states(root, judge, code_only=not judge).values())
    planned = validate.plan_retries(root, context.config()["run"]["max_attempts"], judge, code_only=not judge)
    return (f"recheck: {n} batches re-checked; pass {before['pass']} -> {after['pass']}, fail {before['fail']} -> "
            f"{after['fail']}; {planned} retry batches planned (old checks in {hist})")


def wave_blind(root: Path, bucket: str, n: int, tag: str, seed: int = 0) -> Path:
    """A wave's spot-check map: whole source pages (every code-clean sample of a job, so the judge reads each
    source once) picked at random from `bucket` until about n samples, skipping samples in any earlier blind map.
    Fixed name reviews/blind-<tag>.map.json: if it exists it is returned unchanged, so an interrupted judging
    session resumes on the same samples. Read it with temp_files/scripts/blind_view.py."""
    path = root / "reviews" / f"blind-{tag}.map.json"
    if path.exists():
        return path
    seen = {i for p in (root / "reviews").glob("blind-*.map.json")
            for i in json.loads(p.read_text(encoding="utf-8")).values()}
    by_job: dict[str, list[str]] = defaultdict(list)
    for st in validate.slot_states(root, code_only=True).values():
        if st["state"] == "pass":
            for r in st["rows"]:
                if r.get("bucket") == bucket and not r.get("missing") and r["id"] not in seen:
                    by_job[r["job_id"]].append(r["id"])
    jobs = sorted(by_job)
    random.Random(seed).shuffle(jobs)
    ids: list[str] = []
    for j in jobs:
        if len(ids) >= n:
            break
        ids += sorted(by_job[j])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic_text(path, json.dumps({f"s{i}": rid for i, rid in enumerate(ids, 1)}, indent=1))
    return path


def write_atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokesage.synth", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["templates", "manifest", "run", "status", "sample", "compare", "build", "waves",
                                        "recheck", "regen"])
    ap.add_argument("--pilot", nargs="?", const="pilot", default=None, metavar="NAME",
                    help="work in a pilot dir: no value = data/synth/pilot; a name = the configs' pilot_<name>")
    ap.add_argument("--workers", type=int, help="parallel calls (default: configs/synth.yaml, 4)")
    ap.add_argument("--budget-usd", type=float, help="run: stop before this dir's ledger would pass this many $")
    ap.add_argument("--offpeak-only", action="store_true", help="run: start no call in the provider's peak (2x) hours")
    ap.add_argument("--wave-usd", type=float, help="run: stop once THIS run has spent this many $ (on top of earlier spend)")
    ap.add_argument("--bucket", help="run: only this bucket's generation batches")
    ap.add_argument("--model", help="run: only this model's batches (a pilot runs one model at a time)")
    ap.add_argument("--max-calls", type=int, help="run: at most this many calls per kind, then stop (testing)")
    ap.add_argument("--no-judge", action="store_true", help="run: generate and check only")
    ap.add_argument("--retries-only", action="store_true", help="run: only retry batches (any bucket), no first attempts")
    ap.add_argument("--limit-batches", type=int, help="regen: write only the first N batches (a pilot)")
    ap.add_argument("--n", type=int, default=40, help="sample: how many")
    ap.add_argument("--failed", action="store_true", help="sample: failed slots instead of passed")
    ap.add_argument("--all", action="store_true", help="sample --blind: every slot, not a 20-slot quota")
    ap.add_argument("--tag", help="sample --blind --bucket: wave spot check of whole pages, ~--n samples, "
                                  "fixed file reviews/blind-<tag>.map.json (kept if it exists: resumable)")
    ap.add_argument("--blind", action="store_true",
                    help="sample: paired blind spot-check file (same slots, every model, codes hide the model)")
    args = ap.parse_args(argv)
    setup_logging()
    root = manifest.pilot_root(args.pilot)
    root.mkdir(parents=True, exist_ok=True)
    judge = judges_for(args.pilot)[0]
    if args.command == "templates":
        print(json.dumps(templates.build(manifest.SYNTH), indent=2))
    elif args.command == "manifest":
        print(json.dumps(manifest.build(pilot=args.pilot), indent=2))
    elif args.command == "run":
        run(root, args)
    elif args.command == "status":
        status(root, judge)
    elif args.command == "sample":
        quota = None if args.all else ({t: 5 for t in ("L1", "L2", "L3", "L4")} if args.bucket  # a wave: every tier
                                       else {"L4": 8, "L3": 8, "L2": 4})
        if args.blind and args.bucket and args.tag:
            print(wave_blind(root, args.bucket, args.n, args.tag))
        else:
            print(blind(root, quota, bucket=args.bucket) if args.blind
                  else sample(root, args.n, args.failed, judge))
    elif args.command == "compare":
        print(compare.report(root, judge))
    elif args.command == "recheck":
        print(recheck(root, judge))
    elif args.command == "waves":
        print(waves(root, args.workers or context.config()["run"]["workers"]))
    elif args.command == "regen":  # --pilot names the `replace` rule's root (regen.py)
        print(json.dumps(regen.plan(regen.rule_for(args.pilot), limit_batches=args.limit_batches), indent=2))
    elif args.command == "build":
        print(json.dumps(build.build(root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""R4 Task 6 (plan 37): C2 rows. The teacher answers a seed question from the 7 sources NaiveRAG would see (the same prompt,
byte for byte); code checks every name, number and citation; GLM checks the answer against the Dataset A answer and screens every
kept think (`screen`).

Plan 38: a think is trained only when it is >= 300 tokens (Phase 2's 58-135-token targets taught the student to think 68
tokens); a clean answer with a shorter think is a thinking-off row. `mix` then holds C2 at 75% on / 25% off, 30% of the off
rows being stripped L2-L4 thinks, so thinking-off also sees multi-source answers. L1 seeds are capped at 10% of the jobs.
Run directories carry the teacher's name (dataset_c.teachers.c2), so a resume never mixes teachers.

    python -m pokesage.synth.c2 pilot [N] [EFFORT]    # N rows (default 200); no EFFORT = half low, half medium -> c2_pilot_<teacher>
    python -m pokesage.synth.c2 pilot-from JOBS DIR   # re-run a saved jobs.jsonl (the E21 200) -> DIR
    python -m pokesage.synth.c2 full [EFFORT] [N]     # retrieved seeds not in the pilot (first N) -> c2_<teacher>
    python -m pokesage.synth.c2 finish DIR [--judge]  # check (and with --judge, GLM agree + think screen), mix -> DIR/c2.jsonl
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from pokesage.agents import prompts
from pokesage.agents.contract import ANSWER_SCHEMA, Answer
from pokesage import tracing
from pokesage.finetune import qwen_format
from pokesage.synth import context, screen, teacher, validate

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "data" / "synth" / "c"
SYSTEM = (Path(__file__).parent / "prompts" / "grounded.md").read_text(encoding="utf-8")
BACK_REF = re.compile(r"\b(above|as (?:calculated|noted|verified|shown)|earlier|in my reasoning)\b", re.I)
MIN_THINK = 300   # tokens; shorter thinks are never trained (see the module note)
_META_OR_STYLE_FAIL = re.compile(
    r"\b(talks? about (?:the |an? )?(?:instructions?|requirements?|rules?|task|example|training data)|meta[- ]?talk|writing style|style only)\b",
    re.I,
)
_FACTUAL_FAIL = re.compile(
    r"\b(contradict\w*|disagree\w*|unsupported|not support\w*|neither support\w*|not contain\w*|not found|nowhere in"
    r"|absent from|not present|not appear|not mention\w*|never mention\w*|wrong (?:number|name|game|generation|cause)"
    r"|introduces? (?:a |game |base )?(?:number|name|claim|game)|states? (?:a )?factual claim"
    r"|adds? (?:a |an )?(?:factual|etymology) claim|asserts? a (?:number|factual))\b",
    re.I,
)


def _is_nonfactual_screen_fail(reason: str) -> bool:
    """Only pure meta-talk/style GLM screen failures may be stripped to thinking-off; factual screen fails hard-drop."""
    return bool(_META_OR_STYLE_FAIL.search(reason)) and not bool(_FACTUAL_FAIL.search(reason))


def jobs(n: int | None = None, efforts: tuple = ("medium",), seed: int = 7, l1_max: float | None = None) -> list[dict]:
    """One job per retrieved seed with sources (n: a seeded sample, efforts alternating); carries the Dataset A gold for the judge
    and the seed's tier. L1 seeds are at most `l1_max` (default `dataset_c.c2_l1_max`, 0.05) of the jobs."""
    if l1_max is None:
        l1_max = float((teacher.config().get("dataset_c") or {}).get("c2_l1_max", 0.05))
    tier = {s["id"]: s["tier"] for s in map(json.loads, (C / "seeds.jsonl").open(encoding="utf-8"))}
    ret = [{**r, "tier": tier.get(r["id"], "")} for r in map(json.loads, (C / "retrieved.jsonl").open(encoding="utf-8")) if r["contexts"]]
    ret = cap_l1(ret, l1_max, seed)
    gold = {}
    for line in open(ROOT / "data/synth/final/train_shuffled.jsonl", encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = {"gold": r["answer"], "evidence": r["evidence"], "premise": r["premise"]}
    if n:
        random.Random(seed).shuffle(ret)
        ret = ret[:n]
    return [{"id": r["id"], "question": r["question"], "sources": r["rendered_E"], "contexts": r["contexts"], "doc": r["doc"],
             "gold_in_sources": r["gold_in_sources"], "tier": r["tier"], "effort": efforts[i % len(efforts)], **gold[r["id"]]}
            for i, r in enumerate(ret)]


def cap_l1(rows: list[dict], l1_max: float, seed: int = 7) -> list[dict]:
    """Keep every non-L1 row and a seeded sample of L1 rows so L1 is at most l1_max of the result (order otherwise kept)."""
    l1 = [r for r in rows if r["tier"].startswith("L1")]
    room = int(l1_max * (len(rows) - len(l1)) / (1 - l1_max))
    keep = {r["id"] for r in random.Random(seed).sample(l1, min(room, len(l1)))}
    return [r for r in rows if not r["tier"].startswith("L1") or r["id"] in keep]


def build(job: dict) -> dict:
    user = prompts.load("answer_with_context").render(sources=job["sources"], question=job["question"])   # exactly NaiveRAG's request
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], "effort": job["effort"],
            "schema": ANSWER_SCHEMA, "max_tokens": 8000}


def check(job: dict, res: dict) -> tuple[dict | None, list[str]]:
    """(row, []) for a clean result, else (None, problems). A think of >= MIN_THINK tokens is trained (thinking-on); a shorter one
    makes a thinking-off row, unless the answer refers back to it (then the row is dropped)."""
    try:
        ans = Answer.model_validate_json(qwen_format.normalize_output(res["content"], Answer))
    except ValueError as e:
        return None, [f"schema: {str(e)[:80]}"]
    think = res["reasoning"].strip()
    probs = validate.grounded_problems(ans.model_dump(), think, job["contexts"], job["question"], lo=0) if think else ["no thinking returned"]
    if probs:
        return None, probs
    n = context.tokens(think)
    on = n >= MIN_THINK
    if not on and BACK_REF.search(ans.answer):
        return None, [f"think length {n} under {MIN_THINK} and the answer refers back to it"]
    user = build(job)["messages"][1]
    return {"id": f"c2/{job['id']}", "part": "C2", "doc": job["doc"], "question": job["question"], "gold_in_sources": job["gold_in_sources"],
            "tier": job.get("tier", ""), "think_tokens": n, "train_think": on, "reasoning": think if on else "",
            "messages": [user, qwen_format.assistant_turn(think if on else "", None, ans.model_dump_json())]}, []


def strip(r: dict) -> dict:
    """The thinking-off copy of a row: same request and answer, empty think."""
    return {**r, "train_think": False, "reasoning": "", "messages": [r["messages"][0], qwen_format.assistant_turn("", None, r["messages"][-1]["content"])]}


def mix(rows: list[dict], off_share: float = 0.25, strip_share: float = 0.30, seed: int = 7) -> tuple[list[dict], dict]:
    """Hold the kept rows at `off_share` thinking-off. Off quota Q solves Q = off_share * (on + (1 - strip_share) * Q); strip_share
    of it comes from L2-L4 rows with a 300-800-token think (never one whose answer refers back), the rest from the off rows;
    surplus off rows get drop="off_quota". -> (rows, counts). With fewer off rows than the quota, all are kept (a cap, not a fill)."""
    rng = random.Random(seed)
    on = [r for r in rows if r["train_think"]]
    off = [r for r in rows if not r["train_think"]]
    q = off_share * len(on) / (1 - off_share * (1 - strip_share))
    n_off = min(len(off), round((1 - strip_share) * q))
    cands = [r for r in on if not r.get("tier", "").startswith("L1") and MIN_THINK <= r.get("think_tokens", 0) <= 800
             and not BACK_REF.search(Answer.model_validate_json(r["messages"][-1]["content"]).answer)]
    n_strip = min(len(cands), round(strip_share / (1 - strip_share) * n_off))   # stripped rows = strip_share of the off rows kept
    stripped = {r["id"] for r in rng.sample(cands, n_strip)}
    kept_off = {r["id"] for r in rng.sample(off, n_off)}
    out = [strip(r) if r["id"] in stripped else r for r in on] + [r if r["id"] in kept_off else {**r, "drop": "off_quota"} for r in off]
    return out, {"on": len(on) - n_strip, "off_short": n_off, "off_stripped": n_strip, "dropped_off_quota": len(off) - n_off}


def agree(rows: list[dict], jobs_by_id: dict, run_dir: Path, workers: int = 16, judge=None) -> list[dict]:
    """GLM (the training-data judge) against the Dataset A answer. Keep `correct`; keep `partially_correct` only when the gold page
    is missing from the sources and the answer says what is missing (assumptions). Adds `judge_verdict` (or `drop`). Calls are
    ledgered in run_dir/judge/, so the account guard and the cost report see them. A verdict that fails drops its row only
    (`judge_failed`; a re-run asks again); a policy stop or an exhausted plan still stops everything."""
    if judge is None:
        from pokesage.cache.base import JsonlCache
        from pokesage.judges.llm import LLMJudge
        from pokesage.llm.client import get_client
        client = get_client("pokesage-train-judge")
        judge = LLMJudge(client, JsonlCache(C / "judge_cache.jsonl"), model_id=client.model)

    def one(r: dict) -> dict:
        j = jobs_by_id[r["id"][3:]]
        ans = Answer.model_validate_json(r["messages"][-1]["content"])
        try:
            v = judge.grade({"id": j["id"], "question": j["question"], "answer": j["gold"], "evidence": j["evidence"], "premise": j["premise"]}, ans)
        except (ValueError, RuntimeError):
            return {**r, "drop": "judge_failed"}
        keep = v.label == "correct" or (v.label == "partially_correct" and not r["gold_in_sources"] and bool(ans.assumptions))
        return {**r, "judge_verdict": v.label} if keep else {**r, "drop": v.label}

    tracing.start_run("c2_judge", run_id="judge", runs_dir=run_dir)
    try:
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(one, rows))
    finally:
        tracing.end_run()


def screen_thinks(rows: list[dict], jobs_by_id: dict, run_dir: Path, screen_fn: Callable = screen.screen) -> tuple[list[dict], Counter]:
    """GLM reads each kept think against the sources and the row's answer. Factual failures are dropped (`think_failed`);
    pure meta-talk/style failures are stripped to thinking-off unless the answer refers back to the think."""
    items = [{"id": r["id"], "notes": jobs_by_id[r["id"][3:]]["sources"], "question": r["question"],
              "answer": Answer.model_validate_json(r["messages"][-1]["content"]).answer, "think": r["reasoning"]}
             for r in rows if r["train_think"]]
    verdicts = screen_fn(items, run_dir) if items else {}
    out = []
    for r in rows:
        sv = verdicts.get(r["id"], {"verdict": "pass", "reason": ""})
        if sv.get("verdict", "pass") != "pass":
            content = r["messages"][-1]["content"]
            if BACK_REF.search(Answer.model_validate_json(content).answer) or not _is_nonfactual_screen_fail(sv.get("reason", "")):
                r = {**r, "drop": "think_failed"}
            else:
                r = {**r, "train_think": False, "reasoning": "",
                     "messages": [r["messages"][0], qwen_format.assistant_turn("", None, content)]}
        out.append(r)
    return out, Counter(v["verdict"] for v in verdicts.values())


def finish(run_dir: Path, judge: bool = False) -> dict:
    """Code checks (and with judge=True the GLM agreement and think screen) over a run -> run_dir/c2.jsonl, rejected.jsonl and the report,
    overall and per effort (E20 reads think length, kept share and cost per effort)."""
    js = {j["id"]: j for j in map(json.loads, (run_dir / "jobs.jsonl").open(encoding="utf-8"))}
    res, why, clean, rejected = teacher.read(run_dir), Counter(), [], []
    for i, j in js.items():
        r = res.get(i)
        if not r or not r["ok"]:
            why["call failed" if r else "no result"] += 1
            continue
        row, probs = check(j, r)
        if row:
            clean.append(row)
        else:
            why[re.sub(r"[:\d].*", "", probs[0]).strip()] += 1
            rejected.append({"id": i, "problems": probs, "content": r["content"], "reasoning": r["reasoning"]})
    kept, verdicts, screened = clean, Counter(), Counter()
    if judge:
        print(json.dumps({"judging": len(clean)}), flush=True)   # the monitor counts judge verdicts against this
        out = agree(clean, js, run_dir)
        verdicts = Counter(r.get("judge_verdict") or r["drop"] for r in out)
        agreed, screened = screen_thinks([r for r in out if "drop" not in r], js, run_dir)
        out = [r for r in out if "drop" in r] + agreed
        kept = [r for r in agreed if "drop" not in r]
        rejected += [{"id": r["id"][3:], "problems": [f"judge: {r['drop']}"], "content": r["messages"][-1]["content"]} for r in out if "drop" in r]
    mixed, mixed_counts = mix(kept)
    kept = [r for r in mixed if "drop" not in r]
    extra_off = [{k: v for k, v in r.items() if k != "drop"} for r in mixed if r.get("drop") == "off_quota"]
    rejected += [{"id": r["id"][3:], "problems": ["off_quota"], "content": r["messages"][-1]["content"]} for r in extra_off]
    for name, rows in (("c2.jsonl", kept), ("c2_extra_off.jsonl", extra_off), ("rejected.jsonl", rejected)):
        (run_dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def ledger(f: Path) -> float:
        return sum(json.loads(line)["cost_usd"] or 0 for line in f.open(encoding="utf-8")) if f.exists() else 0.0

    by = {}
    for e in sorted({j["effort"] for j in js.values()}):
        ids = [i for i, j in js.items() if j["effort"] == e and res.get(i, {}).get("ok")]
        by[e] = {"answered": len(ids), "code_clean": sum(js[r["id"][3:]]["effort"] == e for r in clean),
                 "kept": sum(js[r["id"][3:]]["effort"] == e for r in kept),
                 "median_think_tokens": statistics.median([context.tokens(res[i]["reasoning"]) for i in ids]) if ids else 0,
                 "teacher_usd": round(sum(res[i]["cost_usd"] for i in ids), 4)}
    spent, glm = ledger(run_dir / "ledger.jsonl"), ledger(run_dir / "judge" / "ledger.jsonl")
    return {"jobs": len(js), "code_clean": len(clean), "kept": len(kept), "rejected_by": dict(why), "judge": dict(verdicts),
            "screen": dict(screened), "mix": mixed_counts, "kept_think_on": sum(bool(r.get("train_think")) for r in kept),
            "gold_in_sources": round(sum(j["gold_in_sources"] for j in js.values()) / max(len(js), 1), 3), "by_effort": by,
            "teacher_usd": round(spent, 4), "glm_usd": round(glm, 4), "usd_per_kept": round((spent + glm) / max(len(kept), 1), 5)}


def _run(js: list[dict], d: Path) -> dict:
    from pokesage.eval.data import eval_ids
    n = len(js)
    js = [j for j in js if j["id"] not in eval_ids()]   # 88 of the 4,000 seeds are eval v2 dev/test rows (plan 38)
    print(json.dumps({"dropped_eval_ids": n - len(js)}), flush=True)
    d.mkdir(parents=True, exist_ok=True)
    (d / "jobs.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in js), encoding="utf-8")
    return teacher.run(js, d, build, part="c2")


def reuse_pilots(dst: Path, pilot_dirs: tuple[Path, ...]) -> int:
    """Seed `dst/results.jsonl` with ok results from `pilot_dirs` not already recorded in `dst`, so `full` never double-pays
    for completed pilot/repilot jobs (ledger.jsonl stays in its original pilot dir so window_spend is not double-counted)."""
    dst.mkdir(parents=True, exist_ok=True)
    have = {i for i, r in teacher.read(dst).items() if r.get("ok")}
    added = 0
    with (dst / "results.jsonl").open("a", encoding="utf-8") as f:
        for src in pilot_dirs:
            if not src.exists():
                continue
            for i, r in teacher.read(src).items():
                if r.get("ok") and i not in have:
                    f.write(json.dumps({**r, "reused_from": src.name}, ensure_ascii=False) + "\n")
                    have.add(i)
                    added += 1
    return added


if __name__ == "__main__":
    cmd, name = sys.argv[1], teacher.teacher("c2")[0]
    pilot_dir = C / f"c2_pilot_{name}"
    if cmd == "pilot":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        efforts = (sys.argv[3],) if len(sys.argv) > 3 else ("low", "medium")
        d = Path(sys.argv[4]) if len(sys.argv) > 4 else pilot_dir
        print(json.dumps(_run(jobs(n, efforts), d)))
        print(json.dumps(finish(d, judge=True)))
    elif cmd == "pilot-from":   # pilot-from JOBS DIR: the same jobs again (E21's 200), e.g. after a prompt change
        d = Path(sys.argv[3])
        print(json.dumps(_run(list(map(json.loads, open(sys.argv[2], encoding="utf-8"))), d)))
        print(json.dumps(finish(d, judge=True)))
    elif cmd == "full":   # full EFFORT [N]: all retrieved seeds -> c2_<teacher>, reusing pilot + repilot + prior cc results
        d = C / f"c2_{name}"
        reused = reuse_pilots(d, (pilot_dir, C / "c2_repilot_flash_med", C / "c2_qwen-cc"))
        all_jobs = jobs(efforts=tuple(sys.argv[2:3]) or ("medium",))
        n = int(sys.argv[3]) if len(sys.argv) > 3 else None
        if n is not None:
            done = {i for i, r in teacher.read(d).items() if r.get("ok")}
            todo = [j for j in all_jobs if j["id"] not in done][:n]
            run_jobs = [j for j in all_jobs if j["id"] in done] + todo
        else:
            run_jobs = all_jobs
        print(json.dumps({"reused_pilot_rows": reused}), flush=True)
        print(json.dumps(_run(run_jobs, d)))
        print(json.dumps(finish(d, judge=True)))
    else:
        print(json.dumps(finish(Path(sys.argv[2]), judge="--judge" in sys.argv)))

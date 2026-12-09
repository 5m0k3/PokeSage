"""Box: the verdicts of the manual steps, printed from the files on disk with the roadmap's rules, so nothing is worked
out by hand while the box bills (plan 23; steps 10, 11 and 13 are `sweep_report.py pick|prefix`).
  python3 scripts/m7/ops/verdicts.py presence     Phase 1 step 15, once step 14's runs are graded (grade.sh)
  python3 scripts/m7/ops/verdicts.py trace-eta    Phase 1 step 17, after step 16 (pilot)
Phase 2 (plan 26), each after `scripts/m7/ops/p2steps.sh <same name>` (lr after steps 09-11):
  memory | resume | adapter | lora-merged | lr | render | gate
R12 (plan 55), called by m7.sh's steps 08 and 16: cap | parity
R13 (plan 57), called by m7.sh's r13_stack: accept
Exit 0 = PASS (and `SET KEY=VALUE` lines for state/settings.env), 1 = FAIL with the reason (the operator decides),
2 = an input is missing or partial (named). Plain python3, no repo imports.
env: M7_ROOT (/workspace/pokesage), USD_PER_H (the box's price)."""
import gzip
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

R = Path(os.environ.get("M7_ROOT", "/workspace/pokesage"))
TIMEOUT = re.compile(r"timeout|timed out", re.I)
GEN = "langfuse.observation.type"


def runs(prefix):
    """{runs.map key: run id} for the keys starting with prefix (the last id per key wins, as in bench.sh)."""
    m = R / "out/runs.map"
    return dict(l.split("\t")[:2] for l in m.read_text().splitlines() if l.startswith(prefix)) if m.exists() else {}


def rows(rid):
    f = R / f"runs/{rid}/results.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def spans(rid):
    """Generation spans of a run (bench.sh gzips the trace when the run ends)."""
    for f in (R / f"runs/{rid}/trace.jsonl", R / f"runs/{rid}/trace.jsonl.gz"):
        if f.exists():
            lines = (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)).read().splitlines()
            return [s for s in map(json.loads, lines) if s.get("attrs", {}).get(GEN) == "generation"]
    return []


def val(x, empty):
    """A span attribute: trace.jsonl keeps lists/dicts as they are (OTel would hold JSON strings)."""
    return json.loads(x) if isinstance(x, str) else (x or empty)


def q(v, p):
    return sorted(v)[min(len(v) - 1, int(len(v) * p))] if v else float("nan")


def timeouts(p99):   # roadmap 1b: node = p99 x 1.5, wall clock = max(180 s, 4 x node)
    if p99 != p99:   # NaN: no generation spans were traced
        return "unmeasured (no generation spans traced)"
    node = round(p99 * 1.5)
    return f"node {node} s, wall {max(180, 4 * node)} s"


def presence():
    """Use presence 0 for a mode only on >= 5 points AND >= 5 JSON first-try events gained (S2 + S2a pilot rows);
    the off runs set agents.yaml vllm_off: and must have zero client timeouts."""
    by = defaultdict(list)   # (p15|p0, on|off) -> rows
    off_ids = []
    for key, rid in runs("presence/").items():
        value, think = key.split("|")[0].split("/")[1], key.split("|")[1].split()[2]
        by[value, think] += rows(rid)
        if think == "off":
            off_ids.append(rid)
    if not by:
        sys.exit("step 15 presence: FAIL: no presence runs in out/runs.map (step 14)")
    if any(r.get("verdict", "ungraded") == "ungraded" for rs in by.values() for r in rs):
        sys.exit("step 15 presence: FAIL: rows still ungraded: wait for grade.sh (or `eval grade runs/<id>`)")
    fail = []
    for think in ("on", "off"):
        a, b = by["p15", think], by["p0", think]
        if not (a and b):
            fail.append(f"no {think} rows for both values")
            continue
        acc = lambda rs: 100 * sum(r["verdict"] == "correct" for r in rs) / len(rs)
        first = lambda rs: sum(bool((r.get("meta") or {}).get("schema_first_try")) for r in rs)
        pts, ev = acc(b) - acc(a), first(b) - first(a)
        zero = pts >= 5 and ev >= 5
        print(f"thinking {think}: presence 0 vs 1.5: {pts:+.1f} points, {ev:+d} JSON first-try events -> "
              + (f"settings.env: PRESENCE_{think.upper()}=0" if zero else "keep 1.5 (leave it unset)"))
    tos = sum(bool(TIMEOUT.search(r.get("error") or "")) for rid in off_ids for r in rows(rid))
    lat = [s["duration_ms"] / 1000 for rid in off_ids for s in spans(rid)]
    print(f"agents.yaml vllm_off: {timeouts(q(lat, .99))} (p99 {q(lat, .99):.1f} s over {len(lat)} thinking-off calls)")
    if not lat:
        fail.append("no thinking-off generation spans to set vllm_off from")
    if tos:
        fail.append(f"{tos} client timeouts in the off runs: set vllm_off as above, then rerun the off rows")
    if fail:
        sys.exit("step 15 presence: FAIL: " + "; ".join(fail))
    print("step 15 presence: PASS")


def metrics(name):
    f = R / f"out/metrics_{name}"
    if not f.exists():
        return None, None
    lines = f.read_text().splitlines()
    tot = sum(float(m[1]) for l in lines[:-1] if (m := re.match(r"^vllm:request_success_total(?:\{[^}]*\})? ([0-9.eE+-]+)$", l)))
    return tot, int(lines[-1])


def settings():
    f = R / "state/settings.env"
    return dict(l.split("=", 1) for l in f.read_text().splitlines() if "=" in l) if f.exists() else {}


def trace_eta():
    """Trace completeness on the pilot (every answered vLLM request is a send on a generation span; reasoning on every
    thinking-on span), then the ETA and cost of the bench matrices left, from the chosen sweep's steady tok/s."""
    fail = []
    ids = list(runs("pilot|").values())
    # only our vLLM's spans: the grading lane adds the judge's (CommandCode) spans to the same traces (Japan, 2026-11-23)
    gen = [s for rid in ids for s in spans(rid) if s["attrs"].get("backend", "vllm") == "vllm"]
    sends = sum(sum(bool(x.get("response", {}).get("choices")) for x in val(s["attrs"].get("sends"), []))
                for s in gen)
    no_text = [s for s in gen if s["attrs"].get("thinking")
               and not val(s["attrs"].get("langfuse.observation.output"), {}).get("reasoning")]
    bare = sum(s["attrs"].get("reasoning_tokens", 1) > 0 for s in no_text)   # reasoning made but not traced
    if len(no_text) > bare:
        print(f"{len(no_text) - bare} thinking-on spans with 0 reasoning tokens (the model skipped reasoning; nothing to trace)")
    (a, t0), (b, t1) = metrics("pilot.start"), metrics("pilot.end")
    if not gen:
        fail.append("no generation spans in the pilot runs")
    elif a is None or b is None:
        fail.append("no out/metrics_pilot.start/.end (step 16 writes them)")
    elif b < a:
        fail.append("vLLM restarted during the pilot (its counter went down): the request count can't be compared")
    else:
        pf = R / "out/logs/probe.log"   # health.py's probe requests also reach vLLM: "EPOCH REQUESTS RESULT" lines
        probes = sum(int(l.split()[1]) for l in (pf.read_text().splitlines() if pf.exists() else [])
                     if len(l.split()) > 1 and t0 <= int(l.split()[0]) <= t1)
        print(f"trace: {sends} answered sends on {len(gen)} generation spans; vLLM answered {b - a:.0f} requests "
              f"(- {probes} probe requests)")
        if sends != b - a - probes:
            fail.append(f"{b - a - probes - sends:+.0f} vLLM requests without a span")
    if bare:
        fail.append(f"{bare} thinking-on spans without reasoning")

    st = settings()
    c, prefix = st.get("C", "48"), "prefix" if st.get("PREFIX_CACHE") == "1" else ""
    tag = f"c{c}{prefix}{st.get('SWEEP_TAG', '')}"
    f = R / f"out/sweep_{tag}.json"
    tok_s = json.loads(f.read_text())["tok_s"] if f.exists() else 0
    usd = float(os.environ.get("USD_PER_H") or 0)
    if not tok_s:
        fail.append(f"no steady tok/s for the chosen settings (out/sweep_{tag}.json)")
    else:
        print(f"ETA at {tok_s:.0f} tok/s (sweep {tag}; estimate: decode only, the fine-tuned model counted at base's "
              f"tokens; check it against base-dev's real time):")
        for phase, ms in (("1 rest", ["base-dev"]), ("2 (+ training)", ["ft-dev"]), ("3", ["test-on"]),
                          ("4 (+ training)", ["test-off", "shuf-dev"])):
            tok = sum(int(subprocess.run(["bash", str(R / "scripts/m7/bench.sh"), "--need", m], capture_output=True,
                                         text=True, check=True, env={**os.environ, "M7_ROOT": str(R)}).stdout) for m in ms)
            h = tok / tok_s / 3600
            print(f"  phase {phase}: {'+'.join(ms)} {tok / 1e6:.1f}M tokens -> {h:.1f} h" + (f", ${h * usd:.2f}" if usd else ""))
    if fail:
        sys.exit("step 17 trace/ETA: FAIL: " + "; ".join(fail))
    print("step 17 trace/ETA: PASS")


# ------------------------------------------------------------------ Phase 2 (plan 26)
def missing(what):
    print(f"MISSING: {what}")
    sys.exit(2)


def verdict(step, fail, sets=()):
    if fail:
        sys.exit(f"VERDICT FAIL {step}: " + "; ".join(fail))
    for kv in sets:
        print(f"SET {kv}")
    print(f"VERDICT PASS {step}")


def jsonl(path):
    f = R / path
    if not f.exists() or not f.read_text().strip():
        missing(path)
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def losses(run):   # {step: training loss} (eval lines carry eval_*_loss, not loss)
    return {x["step"]: x["loss"] for x in jsonl(f"runs/finetune/{run}/train_metrics.jsonl") if "loss" in x}


def memory():
    """2b-memory: peak < 90% of reported VRAM -> gradient checkpointing off, else on (an OOM is "on"); the probe loaded
    Qwen/Qwen3.5-9B at the pinned revision, and the HF cache holds no unsloth mirror."""
    rc = (R / "out/memprobe.rc").read_text().strip() if (R / "out/memprobe.rc").exists() else missing("out/memprobe.rc")
    log = (R / "out/logs/memprobe.log").read_text() if (R / "out/logs/memprobe.log").exists() else missing("out/logs/memprobe.log")
    fail = []
    m = re.search(r"loaded \S+ from (\S+) \(want [^@]*@(\w+)", log)
    if not m or m[1] != "Qwen/Qwen3.5-9B" or not m[2].startswith("c2022362"):
        fail.append(f"the probe did not load Qwen/Qwen3.5-9B@c2022362 ({m[0] if m else 'no loaded-model line'})")
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    if list(hub.glob("models--unsloth--*")):
        fail.append(f"an unsloth mirror is in {hub}: Unsloth left the pinned model")
    if not list(hub.glob("models--Qwen--Qwen3.5-9B/snapshots/c2022362*")):
        fail.append(f"no models--Qwen--Qwen3.5-9B snapshot c2022362… in {hub}")
    if rc != "0":
        if "out of memory" not in log.lower():
            fail.append(f"the probe failed (rc {rc}) without an OOM: see out/logs/memprobe.log")
        verdict("memory", fail, ["GRAD_CKPT=unsloth"] if not fail else ())
        return
    samples = [tuple(map(float, l.split(","))) for l in (R / "out/memprobe_gpu.csv").read_text().splitlines()
               if l.count(",") == 1] if (R / "out/memprobe_gpu.csv").exists() else missing("out/memprobe_gpu.csv")
    if not samples:
        missing("GPU samples in out/memprobe_gpu.csv")
    peak, total = max(u for u, _ in samples), samples[0][1]
    tps = [x["tokens_per_s"] for x in jsonl("runs/finetune/memprobe/train_metrics.jsonl") if x.get("tokens_per_s")]
    rate = statistics.median(tps) if tps else 0
    # estimate: 151.2 real tokens per row (Colab, 2026-11-22); 2c = 4 x 1 epoch of train_6k, 2d = 2 epochs of train.jsonl
    rows = sum(1 for _ in open(R / "data/synth/final/train.jsonl")) if (R / "data/synth/final/train.jsonl").exists() else 24315
    eta = (4 * 6000 + 2 * rows) * 151.2 / rate / 3600 if rate else float("nan")
    print(f"peak {peak:.0f} of {total:.0f} MiB ({100 * peak / total:.1f}%); training {rate:.0f} tok/s with checkpointing off "
          f"-> 2c + 2d about {eta:.1f} h (estimate; slower with checkpointing on)")
    verdict("memory", fail, [f"GRAD_CKPT={'off' if peak < 0.9 * total else 'unsloth'}"])


def resume():
    """2b-resume: smoke-kill's losses after step 15 within 1e-3 of the uninterrupted smoke run's."""
    a, b = losses("smoke"), losses("smoke-kill")
    common = sorted(s for s in set(a) & set(b) if s > 15)
    if not common:
        missing("loss lines after step 15 in both smoke and smoke-kill train_metrics.jsonl")
    diff = max(abs(a[s] - b[s]) for s in common)
    print(f"steps {common}: max |loss diff| {diff:.2e}")
    verdict("resume", [f"loss differs by {diff:.2e} > 1e-3 after the resume"] if diff > 1e-3 else [])


def check(name):
    """llm.check on adapter `name` (p2steps.sh check): tool calls >= 95% and JSON >= 95%, thinking on and off.
    Returns (fail list, thinking-on contract rows)."""
    fail, contract_on = [], []
    for mode in ("on", "off"):
        log = R / f"out/logs/p2_check_{name}_{mode}.log"
        m = re.search(r"^run (\S+):", log.read_text(), re.M) if log.exists() else None
        if not m:
            missing(f"out/logs/p2_check_{name}_{mode}.log with its run line (p2steps.sh check)")
        rs = jsonl(f"runs/{m[1]}/results.jsonl")
        for test in ("tool", "contract"):
            t = [r for r in rs if r["test"] == test]
            share = sum(r["ok"] for r in t) / len(t) if t else 0
            print(f"{name} thinking {mode}: {test} {sum(r['ok'] for r in t)}/{len(t)}")
            if share < 0.95:
                fail.append(f"{name} thinking {mode}: {test} valid {100 * share:.0f}% < 95%")
        if mode == "on":
            contract_on = [r for r in rs if r["test"] == "contract"]
    return fail, contract_on


def models():
    req = urllib.request.Request(os.environ.get("VLLM_URL", "http://127.0.0.1:8000") + "/v1/models",
                                 headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["data"]
    except OSError as e:
        missing(f"the vLLM server ({e}): start it with p2steps.sh check smoke=runs/finetune/smoke/final")


def served_nll(model, rows):
    """Mean NLL per trained token (labels != -100) from the server's prompt_logprobs, token-weighted like the trainer.
    shortcut: shape from vLLM 0.34's docs, not a recorded response; record one in 2b and replace the test fixture."""
    tot = n = 0
    for r in rows:
        body = {"model": model, "prompt": r["input_ids"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1}
        req = urllib.request.Request(os.environ.get("VLLM_URL", "http://127.0.0.1:8000") + "/v1/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json",
                                     "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            lp = json.load(resp)["choices"][0].get("prompt_logprobs")
        if not isinstance(lp, list) or len(lp) != len(r["input_ids"]):
            missing(f"unrecognised prompt_logprobs shape from {model}: {str(lp)[:200]}")
        for i, (tok, lab) in enumerate(zip(r["input_ids"], r["labels"])):
            if lab == -100 or i == 0:
                continue
            e = lp[i].get(str(tok)) if isinstance(lp[i], dict) else None
            if not isinstance(e, dict) or "logprob" not in e:
                missing(f"unrecognised prompt_logprobs shape from {model} at position {i}: {str(lp[i])[:200]}")
            tot, n = tot - e["logprob"], n + 1
    return tot / n if n else missing("trained tokens in the 20 rows")


def adapter():
    """2b-adapter-applied: no LoRA target warnings, no vision/MTP weights in the adapter, served loss on 20 trained
    rows below base's and within 5% of the trainer's; llm.check on the smoke adapter (tools, JSON >= 95%)."""
    fail, _ = check("smoke")
    log = R / "out/logs/vllm.log"
    warn = sum("not in the model's supported LoRA target modules" in l for l in log.read_text().splitlines()) \
        if log.exists() else missing("out/logs/vllm.log")
    if warn:
        fail.append(f"{warn} 'not in the model's supported LoRA target modules' lines in out/logs/vllm.log")
    st = R / "runs/finetune/smoke/final/adapter_model.safetensors"
    if not st.exists():
        missing(str(st.relative_to(R)))
    with open(st, "rb") as f:
        keys = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    bad = [k for k in keys if "visual." in k or "mtp." in k]
    if bad:
        fail.append(f"{len(bad)} vision/MTP weights in the adapter, e.g. {bad[0]}")
    # shortcut: the file's first 20 rows; the smoke run trained 960 of 6,000 (window-sorted), so they may be unseen,
    # which at 30 steps changes the loss little (train ~ val); if the 5% check fails narrowly, try trained rows
    rows = jsonl("runs/finetune/smoke/train.prepared.jsonl")[:20]
    base = next((m["id"] for m in models() if not m.get("parent")), None)
    tr = losses("smoke")
    trainer = tr[max(tr)] if tr else missing("training loss lines in runs/finetune/smoke/train_metrics.jsonl")
    b, s = served_nll(base, rows), served_nll("smoke", rows)
    print(f"served loss on 20 rows: base {b:.4f}, smoke {s:.4f}; trainer's last loss {trainer:.4f}")
    if not s < b:
        fail.append("the served adapter's loss is not below base's: the adapter is not applied")
    if abs(s - trainer) > 0.05 * trainer:
        fail.append(f"served loss {s:.4f} is not within 5% of the trainer's {trainer:.4f}")
    verdict("adapter", fail)


def lora_merged():
    """2b-lora-vs-merged: LoRA tok/s >= 90% of merged -> lora; else merged, if temp-0 agreement >= 18/20."""
    a, b = (json.loads((R / f"out/lora_vs_merged_{m}.json").read_text()) if (R / f"out/lora_vs_merged_{m}.json").exists()
            else missing(f"out/lora_vs_merged_{m}.json") for m in ("lora", "merged"))
    agree = sum(x == y for x, y in zip(a["texts"], b["texts"]))
    print(f"LoRA {a['tok_s']} tok/s, merged {b['tok_s']} tok/s ({100 * a['tok_s'] / b['tok_s']:.0f}%); temp-0 agreement {agree}/20")
    if a["tok_s"] >= 0.9 * b["tok_s"]:
        verdict("lora-merged", [], ["SERVE_MODE=lora"])
    else:
        verdict("lora-merged", [f"merged is faster but agrees on {agree}/20 < 18: check merge.py"] if agree < 18 else [],
                ["SERVE_MODE=merged"])


def lr():
    """2c-lr: lowest final val loss wins; within 0.01 of 1e-4's -> 1e-4. A 2e-4 win needs llm.check on it."""
    val = {}
    for x in ("5e-5", "1e-4", "2e-4"):
        ev = [r["eval_all_loss"] for r in jsonl(f"runs/finetune/lr{x}/train_metrics.jsonl") if "eval_all_loss" in r]
        val[x] = ev[-1] if ev else missing(f"a val loss (eval_all_loss) in runs/finetune/lr{x}/train_metrics.jsonl")
    win = min(val, key=val.get)
    pick = "1e-4" if val["1e-4"] - val[win] <= 0.01 else win
    print("final val loss: " + ", ".join(f"{k} {v:.4f}" for k, v in val.items()) + f" -> lowest {win}, pick {pick}")
    if pick == "2e-4":
        print("2e-4 wins: run `p2steps.sh check lr2e-4=runs/finetune/lr2e-4/final`; tools or JSON < 95% -> LR=1e-4")
    verdict("lr", [], [f"LR={pick}"])


# vLLM counts the empty <think>\n\n</think> block as 1 reasoning token (Phase 2 render probe, 2026-11-24)
EMPTY_THINK = 1


def render():
    """2c-render: split only if its L3/L4 empty-reasoning rate is >= 10 points lower than the LR winner's (all_on)."""
    lr_ = settings().get("LR", "1e-4")
    rate = {}
    for m in ("win", "split"):
        rid = next((v for k, v in runs(f"render/lr{lr_}|s0 dev on {m} ").items()), None) or missing(f"the render/lr{lr_} {m} run in out/runs.map")
        rs = [r for r in jsonl(f"runs/{rid}/results.jsonl") if r.get("tier") in ("L3", "L4")]
        if len(rs) < 20:
            missing(f"20 L3/L4 rows in runs/{rid} (has {len(rs)}): the run is unfinished")
        empty = sum(((r.get("meta") or {}).get("reasoning_tokens") or 0) <= EMPTY_THINK for r in rs)
        rate[m] = 100 * empty / len(rs)
    print(f"L3/L4 empty reasoning: all_on (winner) {rate['win']:.0f}%, split {rate['split']:.0f}%")
    verdict("render", [], [f"RENDERING={'split' if rate['win'] - rate['split'] >= 10 else 'all_on'}"])


def gate():
    """2e-gate: llm.check on ft-main (tools, JSON >= 95%); brevity (reasoning p50 <= 1,000 and non-empty >= 80%: a fail
    is recorded, not blocking); citations valid >= 95% and S2a tool calls >= half of base's on the same 20 rows."""
    fail, contract = check("ft-main")
    if fail:
        verdict("gate", fail + ["-> train contract_mix now (roadmap 2e), then gate it"])
    rt = [r.get("reasoning_tokens", 0) for r in contract]
    p50 = statistics.median(rt) if rt else float("nan")
    nonempty = 100 * sum(t > EMPTY_THINK for t in rt) / len(rt) if rt else 0
    # shortcut: llm.check's contract questions carry no tier, so the non-empty share is over all of them
    print(f"brevity: reasoning p50 {p50:.0f} tokens, non-empty on {nonempty:.0f}% of contract answers"
          + ("" if p50 <= 1000 and nonempty >= 80 else " -> BREVITY FAIL: record it, re-estimate, continue (roadmap 2e)"))
    tag = Path(settings().get("FT_MAIN", "runs/finetune/main/final")).parent.name
    ids = {json.loads(l)["id"] for l in (R / "data/eval/p2_gate_ids.jsonl").read_text().splitlines()} \
        if (R / "data/eval/p2_gate_ids.jsonl").exists() else missing("data/eval/p2_gate_ids.jsonl")
    ft = {}
    for s_ in ("naive_rag", "s2a"):
        rid = next(iter(runs(f"gate/{tag}|{s_} dev on ft-main ").values()), None) or missing(f"the gate/{tag} {s_} run in out/runs.map")
        ft[s_] = [r for r in jsonl(f"runs/{rid}/results.jsonl") if r["id"] in ids]
        if len(ft[s_]) < len(ids):
            missing(f"{len(ids)} rows in runs/{rid} (has {len(ft[s_])}): the run is unfinished")
    rows_ = ft["naive_rag"] + ft["s2a"]
    cit = 100 * sum(bool((r.get("meta") or {}).get("citations_valid")) for r in rows_) / len(rows_)   # an errored row has none: invalid
    base_id = runs("base-dev|s2a dev on base").get("base-dev|s2a dev on base") or missing("base-dev's S2a run in out/runs.map")
    calls = lambda rs: sum((r.get("meta") or {}).get("tool_calls", 0) for r in rs)
    base_calls = calls([r for r in jsonl(f"runs/{base_id}/results.jsonl") if r["id"] in ids])
    print(f"citations valid {cit:.0f}% on {len(rows_)} rows; S2a tool calls ft-main {calls(ft['s2a'])} vs base {base_calls}")
    out = []
    if cit < 95:
        out.append(f"citations valid {cit:.0f}% < 95%")
    if calls(ft["s2a"]) < base_calls / 2:
        out.append(f"S2a tool calls {calls(ft['s2a'])} < half of base's {base_calls}")
    verdict("gate", out + (["-> end-phase and ask the user (roadmap 2e)"] if out else []))


# ------------------------------------------------------------------ R12 (plan 55)
CAP_SLACK = 32   # vLLM forces the end-of-thinking token at the budget; its own tokens may run a little past it


def cap():
    """08_cap_pre: does vLLM's thinking_token_budget hold on Qwen3.5 without breaking calls? From the 10-row S2a and S0
    pre-runs: every call's reasoning <= its budget + 32, no tool-call parse error, no errored row. Both -> CAP=all (B on
    all 4 systems); S0 only -> lite (S0 + RAG, no tools); neither -> skip (B is not run as "capped")."""
    ok = {}
    for s_ in ("s2a", "s0"):
        rid = next(iter(runs(f"r12-cap-pre|{s_} dev3 on-cap base").values()), None) or missing(f"the r12-cap-pre {s_} run")
        man = R / f"runs/{rid}/manifest.json"
        budget = (json.loads(man.read_text()).get("agent_override") or {}).get("thinking_budget") \
            if man.exists() else missing(f"runs/{rid}/manifest.json")
        if budget is None:
            missing(f"runs/{rid}/manifest.json: no thinking_budget in agent_override (not an on-cap run?)")
        sp, res = spans(rid), rows(rid)
        if not sp or not res:
            missing(f"runs/{rid}: no trace or rows")
        over = [a["reasoning_tokens"] for a in (x["attrs"] for x in sp) if (a.get("reasoning_tokens") or 0) > budget + CAP_SLACK]
        bad = sum(x["attrs"].get("tool_call_errors") or 0 for x in sp) + sum(bool(r.get("error")) for r in res)
        ok[s_] = not over and not bad
        print(f"{s_}: budget {budget}, {len(sp)} calls, {len(over)} over budget (max {max(over, default=0)}), "
              f"{bad} tool-call errors or errored rows -> {'ok' if ok[s_] else 'NOT ok'}")
    c = "all" if ok["s2a"] and ok["s0"] else "lite" if ok["s0"] else "skip"
    verdict("cap", [], [f"CAP={c}"])


def parity():
    """16_merged: the merged model answers as the LoRA it came from. Greedy, thinking off, the same 30 S0 questions on
    both: the answers' shared prefix (characters ≈ 3.8 per token) has median >= 120 (≈ 32 tokens) and >= 80% of rows
    reach 60 (≈ 16). Exact equality would fail on bf16 rounding alone; a wrong α (1.0 for 0.5) diverges in a few."""
    got = {}
    for m in ("ft-all325a16", "ft-merged"):
        rid = next(iter(runs(f"r12-parity|s0 dev3 off0 {m} ").values()), None) or missing(f"the r12-parity run of {m}")
        got[m] = {r["id"]: json.dumps(r.get("answer"), sort_keys=True, ensure_ascii=False) for r in rows(rid)}
        if not got[m]:
            missing(f"runs/{rid}/results.jsonl")
    ids = sorted(got["ft-all325a16"].keys() & got["ft-merged"].keys())
    if len(ids) < max(len(v) for v in got.values()):
        missing(f"parity runs cover different questions ({[len(v) for v in got.values()]} rows, {len(ids)} shared)")
    pre = [len(os.path.commonprefix([got["ft-all325a16"][i], got["ft-merged"][i]])) for i in ids]
    med, share = statistics.median(pre), sum(x >= 60 for x in pre) / len(pre)
    print(f"parity on {len(ids)} rows: shared prefix median {med:.0f} chars, {share:.0%} of rows >= 60 chars")
    fail = [] if med >= 120 and share >= 0.8 else [f"median {med:.0f} < 120 or {share:.0%} < 80% of rows >= 60 chars: "
                                                   "the merged model is not the adapter (α? a dropped tensor?)"]
    with open(R / "out/parity.json", "w") as f:
        json.dump({"rows": len(ids), "prefix_chars": dict(zip(ids, pre)), "median": med, "share_ge_60": share,
                   "pass": not fail}, f, indent=1)
    verdict("parity", fail)


# ------------------------------------------------------------------ R13 (plan 57)
ACCEPT_MIN = 0.25    # R12 measured MTP's per-step cost at 1.10-1.21x: below 10-21% accepted, drafting is a loss
ACCEPT_TOKENS = 1000  # the smoke + speedbench draft ≈ 2.3k tokens; fewer and the share is noise


def accept():
    """r13_stack: does the FP8-quantized MTP drafter earn its keep? From the live server's spec-decode counters (the
    smoke and speedbench just ran on it): accepted / drafted tokens >= 0.25 -> STACK_MODE=fp8mtp, else fp8only (plain FP8
    serves the rest). Never a FAIL: the fallback is the decision."""
    url = os.environ.get("VLLM_URL", "http://127.0.0.1:8000") + "/metrics"
    try:
        text = urllib.request.urlopen(url, timeout=10).read().decode()
    except OSError as e:
        print(f"accept: {url} unreadable ({e}) -> fp8")
        return verdict("accept", [], ["STACK_MODE=fp8only"])
    tot = lambda n: sum(float(m[1]) for m in re.finditer(rf"^vllm:spec_decode_num_{n}_total(?:\{{[^}}]*\}})? ([0-9.eE+-]+)$", text, re.M))  # noqa: E731
    drafted, acc = tot("draft_tokens"), tot("accepted_tokens")
    share = acc / drafted if drafted else 0.0
    ok = drafted >= ACCEPT_TOKENS and share >= ACCEPT_MIN
    print(f"accept: {acc:.0f} of {drafted:.0f} drafted tokens accepted ({share:.1%}; bar {ACCEPT_MIN:.0%} of >= {ACCEPT_TOKENS})"
          f" -> {'fp8mtp' if ok else 'fp8only'}")
    verdict("accept", [], [f"STACK_MODE={'fp8mtp' if ok else 'fp8only'}"])


if __name__ == "__main__":
    {"presence": presence, "trace-eta": trace_eta, "memory": memory, "resume": resume, "adapter": adapter,
     "lora-merged": lora_merged, "lr": lr, "render": render, "gate": gate, "cap": cap, "parity": parity, "accept": accept}[sys.argv[1]]()

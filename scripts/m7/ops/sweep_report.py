"""Box: the numbers for one time-boxed sweep window (sweep_steady.sh): output tok/s, requests, preemptions, queue and
KV from vLLM's /metrics + telemetry.csv; row errors (client timeouts) of the window's runs; per-node generation latency
p50/p99 and retrieve-span p95 (an upper bound on the embedder's latency) from the runs' traces. Plain python3.
  python3 scripts/m7/ops/sweep_report.py TAG       env: M7_ROOT
It also saves the numbers to out/sweep_TAG.json, from which the verdicts of the manual steps are printed (plan 23):
  sweep_report.py pick TAG...         steps 10 + 11: embedder p95 <= 150 ms; the smallest C within 10% of the best
                                      output tok/s with zero client timeouts and preemptions <= 1% -> C, timeouts
  sweep_report.py prefix OFF ON       step 13: prefix caching on only at >= 5% more output tok/s and zero errors
Exit 0 = PASS, 1 = FAIL (the reason is printed; the operator decides).
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

R = Path(__import__("os").environ.get("M7_ROOT", "/workspace/pokesage"))
TIMEOUT = re.compile(r"timeout|timed out", re.I)   # client timeouts (the C rule wants zero), not server errors


def load(tag):
    f = R / f"out/sweep_{tag}.json"
    if not f.exists():
        sys.exit(f"FAIL: no {f.name}: run `sweep_report.py {tag}` after its window first")
    return json.loads(f.read_text())


def timeouts(node_p99):   # roadmap 1b: node = p99 x 1.5, wall clock = max(180 s, 4 x node)
    if node_p99 != node_p99:   # NaN: no generation spans were traced
        return "unmeasured (no generation spans traced)"
    node = round(node_p99 * 1.5)
    return f"node {node} s, wall {max(180, 4 * node)} s"


if sys.argv[1] == "pick":
    ws = [load(t) for t in sys.argv[2:]]
    for w in ws:
        print(f"  {w['tag']:<12} C={w['C']}: {w['tok_s']:.0f} tok/s, {w['requests']} requests, timeouts {w['timeouts']}, "
              f"preemptions {w['preempt_share']:.1%}, retrieve p95 {w['ret_p95_ms']:.0f} ms")
    slow = [w["tag"] for w in ws if not w["ret_p95_ms"] <= 150]   # NaN (no retrieve spans) counts as a fail
    print("step 10 embedder:", f"FAIL p95 > 150 ms or unmeasured in {slow}: settings.env EMBEDDER=embedder-gpu, "
          "GPU_UTIL=0.86, SWEEP_TAG=gpu, then rerun the sweep (runbook 1b-embedder-latency)" if slow else "PASS (CPU stays)")
    ok = [w for w in ws if w["requests"] > 0 and w["timeouts"] == 0 and w["preempt_share"] <= 0.01]
    if not ok:
        sys.exit("step 11 concurrency: FAIL: no window had requests, zero client timeouts and preemptions <= 1%")
    best = max(w["tok_s"] for w in ok)
    pick = min((w for w in ok if w["tok_s"] >= 0.9 * best), key=lambda w: w["C"])
    print(f"step 11 concurrency: PASS C={pick['C']} ({pick['tok_s']:.0f} tok/s, best {best:.0f}); settings.env: C={pick['C']}")
    print(f"  agents.yaml thinking_on: {timeouts(pick['p99_s'])} (p99 {pick['p99_s']:.1f} s at C={pick['C']})")
    sys.exit(1 if slow else 0)
if sys.argv[1] == "prefix":
    off, on = load(sys.argv[2]), load(sys.argv[3])
    if not (off["requests"] and on["requests"]):
        sys.exit("step 13 prefix cache: FAIL: a window had no requests (dead sweep?)")
    gain = on["tok_s"] / off["tok_s"] - 1 if off["tok_s"] else float("nan")
    keep = gain >= 0.05 and on["errors"] == 0
    print(f"step 13 prefix cache: PASS {gain:+.1%} output tok/s with it on, errors {on['errors']}; "
          f"settings.env: PREFIX_CACHE={1 if keep else 0}")
    sys.exit(0)
tag = sys.argv[1]


def metrics(which):
    lines = (R / f"out/sweep_{tag}.{which}").read_text().splitlines()
    out = defaultdict(float)
    for line in lines[:-1]:
        m = re.match(r"^(vllm:[a-z_]+)(?:\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if m:
            out[m[1]] += float(m[2])
    return out, int(lines[-1])


(a, t0), (b, t1) = metrics("start"), metrics("end")
dt = t1 - t0
d = lambda k: b[k] - a[k]
reqs = d("vllm:request_success_total")
pre = d("vllm:num_preemptions_total")
# the stamps are UTC: parse them as UTC (a naive parse read them as local time, right only on a UTC box)
iso = lambda s: datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
tel = [r for r in csv.DictReader(open(R / "out/telemetry.csv")) if t0 <= iso(r["utc"]) + 0 <= t1]
avg = lambda k: sum(float(r[k] or 0) for r in tel) / max(len(tel), 1)
print(f"== sweep {tag}: window {dt} s")
print(f"output {d('vllm:generation_tokens_total') / dt:.0f} tok/s, prompt {d('vllm:prompt_tokens_total') / dt:.0f} tok/s, "
      f"requests {reqs:.0f}, preemptions {pre:.0f} ({pre / max(reqs, 1):.1%} of requests)")
print(f"in flight avg {avg('running'):.1f}, waiting avg {avg('waiting'):.1f}, KV max "
      f"{max((float(r['kv_usage'] or 0) for r in tel), default=0) * 100:.0f}%, power avg {avg('power_w'):.0f} W")

ids = [l.split("\t") for l in (R / "out/runs.map").read_text().splitlines() if l.startswith(f"sweep-steady/{tag}|")]
gen, ret, errs = defaultdict(list), [], Counter()
for key, rid in ids:
    res = R / f"runs/{rid}/results.jsonl"
    rows = [json.loads(x) for x in res.read_text().splitlines() if x.strip()] if res.exists() else []
    errs.update((r["error"] or "")[:60] for r in rows if r["error"])
    print(f"  {key.split('|')[1]:<24} rows {len(rows)}, errors {sum(bool(r['error']) for r in rows)}")
    tr = R / f"runs/{rid}/trace.jsonl"
    for line in (tr.read_text().splitlines() if tr.exists() else []):
        s = json.loads(line)
        if not t0 <= iso(s["start"]) <= t1:
            continue
        at = s.get("attrs", {})
        if at.get("langfuse.observation.type") == "generation":
            gen[at.get("node") or "?"].append(s["duration_ms"] / 1000)
        elif s["name"] == "retrieve" or at.get("langfuse.observation.type") == "retriever":
            ret.append(s["duration_ms"])
if errs:
    print("errors:", dict(errs.most_common(5)))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(len(v) * p))] if v else float("nan")
for node, v in sorted(gen.items()):
    print(f"  node {node:<16} calls {len(v):4d}  p50 {q(v, .5):6.1f} s  p99 {q(v, .99):6.1f} s")
allg = [x for v in gen.values() for x in v]
print(f"all generation calls {len(allg)}: p99 {q(allg, .99):.1f} s -> node timeout = p99 x 1.5 = {q(allg, .99) * 1.5:.0f} s; "
      f"retrieve spans {len(ret)}: p95 {q(ret, .95):.0f} ms (embedder rule: <= 150)")
json.dump({"tag": tag, "C": int(re.match(r"c(\d+)", tag)[1]), "window_s": dt, "tok_s": d("vllm:generation_tokens_total") / dt,
           "requests": int(reqs), "preempt_share": pre / max(reqs, 1), "errors": sum(errs.values()),
           "timeouts": sum(n for e, n in errs.items() if TIMEOUT.search(e)), "p99_s": q(allg, .99),
           "ret_p95_ms": q(ret, .95)}, open(R / f"out/sweep_{tag}.json", "w"))

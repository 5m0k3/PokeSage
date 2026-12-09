#!/bin/bash
# Token-free progress lines every $INTERVAL s for a Dataset C teacher run (pokesage.synth.teacher.run writes DIR/{jobs,results,ledger,
# retries}.jsonl) and its GLM think screen (pokesage.synth.screen writes DIR/judge/{screen_total.txt,screen.jsonl,ledger.jsonl}).
# Also supports C5 eval runs (runs/<id>/ with manifest.json, results.jsonl, ledger.jsonl, trace.jsonl).
# Quality alerts (`!! ...` lines: code-check failures, instruction talk, GLM fails, 429s, window spend) come from
# pokesage.synth.alerts.
# Usage: scripts/monitor_teacher.sh LABEL DIR PID [INTERVAL=300] [MAX_SECS=1790]. Ends by itself when PID is gone or MAX_SECS pass. No model is called.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LABEL=$1; DIR=$2; PID=$3; INT=${4:-300}; MAX=${5:-1790}; T0=$(date +%s)
while kill -0 $PID 2>/dev/null && [ $(( $(date +%s) - T0 )) -lt $MAX ]; do
  "${PY:-$ROOT/.venv/bin/python}" - "$LABEL" "$DIR" "$T0" <<'P'
import json, sys, time, os
from datetime import datetime
label, d, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3])
def rows(f):
    try: return [json.loads(l) for l in open(f"{d}/{f}") if l.strip()]
    except FileNotFoundError: return []
jobs, res, led, ret = rows("jobs.jsonl"), rows("results.jsonl"), rows("ledger.jsonl"), rows("retries.jsonl")
man_path = f"{d}/manifest.json"
is_eval = (not jobs) and os.path.exists(man_path)
last = {r["id"]: r for r in res}
ok = sum(r.get("ok", not r.get("error")) for r in last.values()); bad = len(last) - ok   # eval runs (C5) have no "ok"
total = len(jobs) or int(os.environ.get("MONITOR_TOTAL", 1))   # an eval run dir has no jobs.jsonl: r4_run.sh passes its size
tled = [r for r in led if not is_eval or "glm" not in (r.get("model") or "").lower()]
jled = [r for r in led if is_eval and "glm" in (r.get("model") or "").lower()]
spend = sum(r["cost_usd"] for r in tled)
if is_eval and tled and 0 < ok + bad < total:
    # rows per second at the call rate since the last 10-minute pause: a resumed run's start time says nothing
    t = sorted(datetime.fromisoformat(r["ts"]).timestamp() for r in tled)
    first = max([i for i in range(1, len(t)) if t[i] - t[i - 1] > 600], default=0)
    rate = (len(t) - first) / max(time.time() - t[first], 1) / (len(t) / (ok + bad))
elif is_eval:
    rate = 0
else:
    t = [time.mktime(time.strptime(r["ts"][:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone for r in tled]
    rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 5 and t[-1] > t[0] else 0   # calls per second over the whole run
eta = f"{(total - ok - bad) / rate / 60:.0f} min (~{time.strftime('%H:%M', time.localtime(time.time() + (total - ok - bad) / rate))})" if rate else ("done" if ok + bad >= total else "?")
seen = [os.path.getmtime(p) for p in (f"{d}/ledger.jsonl", f"{d}/judge/ledger.jsonl", f"{d}/batches.jsonl", f"{d}/judge/batches.jsonl")
        if os.path.exists(p)]   # teacher, screen, or a judge batch's once-a-minute polls
# never older than this watch: on a resume the ledger is old until the first new reply
idle = (time.time() - max(*seen, t0)) / 60 if seen else 0
if ret or not is_eval:
    n429 = len(ret)
else:
    tr = rows("trace.jsonl")
    n429 = sum((s.get("attrs") or {}).get("retries", 0) for s in tr if (s.get("name") or "").startswith("llm "))
calls = len(tled) + n429
inp = sum((r.get("input_tokens") or 0) for r in tled)
cached = sum((r.get("cached_tokens") or 0) for r in tled)
hits = sum(1 for r in tled if (r.get("cached_tokens") or 0) > 0)
cache_str = f", cache {100 * cached / max(inp, 1):.1f}% ({hits}/{len(tled)} hits)" if tled else ""
gate = rows("gate.jsonl")[-1] if rows("gate.jsonl") else {}
print(f"{label}: {ok + bad}/{total} done ({100 * (ok + bad) / total:.0f}%), {bad} failed, retries {n429} ({100 * n429 / max(calls, 1):.0f}% of calls), "
      f"${spend:.3f}{cache_str}, in-flight limit {gate.get('limit', '?')}, ETA {eta}, clock {time.strftime('%H:%M')}" + (f"  !! NO CALL FOR {idle:.0f} MIN (Mac asleep or stalled?)" if idle > 10 else ""), flush=True)
if jled:
    ejinp = sum((r.get("input_tokens") or 0) for r in jled)
    ejcached = sum((r.get("cached_tokens") or 0) for r in jled)
    ejhits = sum(1 for r in jled if (r.get("cached_tokens") or 0) > 0)
    print(f"{label} eval-judge (GLM): {len(jled)} calls, ${sum(r['cost_usd'] or 0 for r in jled):.3f}, cache {100 * ejcached / max(ejinp, 1):.1f}% ({ejhits}/{len(jled)} hits), clock {time.strftime('%H:%M')}", flush=True)
by_judge = {}   # GLM, and any other export model (the DeepSeek Smogon audit), each with its own cache share
for r in rows("judge/ledger.jsonl"):
    m = r.get("model") or "glm"
    by_judge.setdefault("GLM" if "glm" in m.lower() else m, []).append(r)
for name, jl in sorted(by_judge.items()):
    jinp = sum((r.get("input_tokens") or 0) for r in jl)
    jcached = sum((r.get("cached_tokens") or 0) for r in jl)
    jhits = sum(1 for r in jl if (r.get("cached_tokens") or 0) > 0)
    print(f"{label} judge ({name}): {len(jl)} calls, ${sum(r['cost_usd'] or 0 for r in jl):.3f}, cache {100 * jcached / max(jinp, 1):.1f}% ({jhits}/{len(jl)} hits), clock {time.strftime('%H:%M')}", flush=True)
latest = {r["id"]: r for f in ("batches.jsonl", "judge/batches.jsonl") for r in rows(f)}   # last poll of each batch
for r in list(latest.values())[-3:]:
    print(f"{label} batch {r['id'][-8:]}: {r['status']} {r['completed']}/{r['total']}, {r['elapsed_s'] // 60} min", flush=True)
sm = rows("judge/smogon_screen.jsonl")
if sm:
    c = {k: sum(r["verdict"] == k for r in sm) for k in ("pass", "fail", "error")}
    print(f"{label} smogon audit: {len(sm)} done, {c['pass']} pass, {c['fail']} fail, {c['error']} errors", flush=True)
sc, tf = rows("judge/screen.jsonl"), f"{d}/judge/screen_total.txt"
if os.path.exists(tf):
    n, total = len(sc), int(open(tf).read())
    c = {k: sum(r["verdict"] == k for r in sc) for k in ("pass", "fail", "error")}
    t0 = os.path.getmtime(tf); rate = n / max(time.time() - t0, 1)
    eta = f"{(total - n) / rate / 60:.0f} min (~{time.strftime('%H:%M', time.localtime(time.time() + (total - n) / rate))})" if n and n < total else ("done" if n >= total else "?")
    print(f"{label} screen: {n}/{total} ({100 * n / max(total, 1):.0f}%), {c['pass']} pass, {c['fail']} fail, {c['error']} errors, ETA {eta}", flush=True)
P
  "${PY:-$ROOT/.venv/bin/python}" -m pokesage.synth.alerts "$DIR" 2>&1 | sed "s/^/$LABEL /"   # quality alerts (plan 38), token-free
  sleep $INT
done
echo "$LABEL monitor ended: process $PID alive=$(kill -0 $PID 2>/dev/null && echo yes || echo no)"
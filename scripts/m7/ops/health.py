"""Box-side health snapshot for watch.sh: one SSH round trip, KEY value lines on stdout, one `ALERT <id> <text>` line
per problem. Plain python3 (the image's), no repo imports, so it runs before any venv exists.
  python3 scripts/m7/ops/health.py PHASE          env: M7_ROOT (/workspace/pokesage), M7_WS (/workspace)
Each alert has a stable id (the watcher dedupes by it, so a count in the text never reads as a new alert). Every id is a
row of docs/m7_failure_modes.md; tests/test_m7_ops.py fires each one from a fabricated box state.
"""
import csv
import gzip
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

R = Path(os.environ.get("M7_ROOT", "/workspace/pokesage"))
WS = Path(os.environ.get("M7_WS", "/workspace"))
os.chdir(R)
(R / "out").mkdir(exist_ok=True)
(R / "out/.operator_seen").touch()   # guard.sh: the Mac watcher (the operator) is still polling
phase = sys.argv[1]
# R7 on (plan 46): every run is graded on the Mac (mac_grade.sh), so no box lane and no backlog to watch
GRADE_LANE = os.environ.get("GRADE_LANE") or ("mac" if int(phase) >= 7 else "box")
# the fuse's box hours per phase, from env.sh (one source; m7.sh reads the same line)
ENV_SH = (R / "scripts/m7/env.sh").read_text()
EST_H = dict(enumerate(re.search(r"^EST_H=\(([^)]*)\)", ENV_SH, re.M)[1].split()))
TPQ = dict(kv.split("=") for kv in re.search(r'^TOKENS_PER_Q=\$\{TOKENS_PER_Q:-"([^"]*)"\}', ENV_SH, re.M)[1].split())
PPQ = dict(kv.split("=") for kv in re.search(r'^PREFILL_PER_Q=\$\{PREFILL_PER_Q:-"([^"]*)"\}', ENV_SH, re.M)[1].split())
now = time.time()


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def up(url):
    try:
        return urllib.request.urlopen(url, timeout=3).status == 200
    except Exception:
        return False


def lines(p):
    try:
        return Path(p).read_text(errors="replace").splitlines()
    except OSError:
        return []


def alive_pid(name):
    try:
        os.kill(int(Path(f"out/pids/{name}.pid").read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


st = R / "state" / phase
names = sorted(p.name for p in st.glob("*")) if st.exists() else []
done = [n for n in names if not n.endswith(".wait")]
wait = [n for n in names if n.endswith(".wait")]
cur = (lines("state/current") or ["none"])[0]
runner = sh("pgrep -f 'm7/(setup|m7)[.]sh' >/dev/null && echo yes || echo no") == "yes"
status = (lines("out/logs/status.log") or [""])[-1]
gpu = [x.strip() for x in sh("nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,clocks.sm,clocks.max.sm,"
                             "clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown "
                             "--format=csv,noheader,nounits").split(",")]
evals = int(sh("pgrep -f 'pokesage[.]eval run' | wc -l") or 0)   # wc: macOS pgrep has no -c
# `eval run`, not `eval grade`: Mac-side or lane grading never means the GPU is busy (Phase 2: a manual step idled ~14 min)
job = sh("pgrep -f 'm7/op[s]/[^gwh]|pokesage[.](llm[.]check|eval run|finetune)|m7/(serve|bench|setup)[.]sh' "
         ">/dev/null && echo 1 || echo 0")
last = max(((st / n).stat().st_mtime, n) for n in done)[1] if done else ""
print(f"CUR {cur}\nDONE {len(done)}\nLAST {last}\nWAIT {' '.join(wait)}\nALIVE {'yes' if runner else 'no'}")
print(f"STATUS {status}\nGPU {gpu[0] if gpu[0] else 0}\nSMCLK {gpu[2] if len(gpu) > 3 else '?'}/{gpu[3] if len(gpu) > 3 else '?'}"
      f"\nJOB {job}\nEVALS {evals}")
if Path("data/synth/POLICY_STOP.md").exists():
    print("POLICY yes")

alerts = []
if evals and not up("http://127.0.0.1:8000/health"):
    alerts.append(("vllm-down", f"vLLM /health down while {evals} eval runs are active"))
if evals and not up("http://127.0.0.1:8089/health"):
    alerts.append(("embedder-down", f"embedder /health down while {evals} eval runs are active"))

# every run of the phase, finished ones too (S2a failed all 40 rows in seconds and finished unseen, 2026-11-22)
done_ids = set(lines("out/runs.done"))
useful = 0   # goodput: rows finished without an error, each at its expected output tokens (TOKENS_PER_Q)
rows403 = rowsref = 0   # a 403 or a refusal fails its row on the box (POLICY_403/POLICY_REFUSAL=error); the error is in results.jsonl, not a log
for row in lines("out/runs.map"):
    parts = row.split("\t")
    if len(parts) < 2:
        continue
    res = [json.loads(x) for x in lines(f"runs/{parts[1]}/results.jsonl") if x.strip()]
    errs = sum(bool(r.get("error")) for r in res)
    rows403 += sum("API 403" in (r.get("error") or "") for r in res)
    rowsref += sum("POLICY_REFUSAL=error" in (r.get("error") or "") for r in res)
    sys_, _, think = (parts[0].split("|")[1].split() + ["", "", ""])[:3]
    think = {"off0": "off"}.get(think.split("-")[0], think.split("-")[0])   # R12's on-cap / on-rp / off0 (bench.sh need())
    # prefill is work too (Phase 2: S2a-heavy matrices read as slow): a prompt token costs ~600/10k of a generated one
    # shortcut: one measured gen/prefill speed ratio for every system, refine if goodput-low misfires on a new mix
    useful += (len(res) - errs) * (int(TPQ.get(f"{sys_}:{think}", 0)) + 0.06 * int(PPQ.get(sys_, 0)))
    if res and errs / len(res) > 0.05 and (len(res) >= 20 or errs == len(res)):   # a smoke run has 2 rows
        alerts.append((f"run-errors:{parts[1]}", f"run {parts[0]}: {errs}/{len(res)} rows errored (> 5%)"))

# R12 (plan 55): every call must carry vLLM's measured per-request times (served with --enable-per-request-metrics);
# the last 3 finished r12 runs, so a poll stays cheap
r12 = [r.split("\t")[1] for r in lines("out/runs.map") if r.startswith("r12-") and "\t" in r and r.split("\t")[1] in done_ids]
for rid in r12[-3:]:
    gen = nul = 0
    for f in (Path(f"runs/{rid}/trace.jsonl.gz"), Path(f"runs/{rid}/trace.jsonl")):
        if f.exists():
            for x in (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)):
                a = json.loads(x).get("attrs", {})
                if a.get("langfuse.observation.type") == "generation":
                    gen += 1
                    nul += not a.get("vllm_metrics")
            break
    if gen and nul / gen > 0.05:
        alerts.append((f"nometrics:{rid}", f"run {rid}: {nul}/{gen} model calls have no per-request metrics (> 5%); "
                                           "was vLLM started without --enable-per-request-metrics?"))

# policy-like lines in the logs (the box keeps running: a 403 fails its row, POLICY_403=error; the operator decides)
logs = [str(p) for p in Path("out/logs").glob("*.log")] + [str(WS / "runner.log")]
hits = sh("grep -hiE 'content_filter|flagged|HTTP 403|status[_ ]?code[=: ]+403|Error code: 403|API 403|usage policy' "
          + " ".join(logs) + " 2>/dev/null | tail -1")
if hits or rows403 or rowsref:
    alerts.append(("policy-line", f"POLICY-LIKE: {rows403} rows failed with HTTP 403, {rowsref} rows with a model refusal; "
                                  f"last log line: {hits[:200]}"))
gfail = sum("eval grade failed" in x for x in lines("out/logs/grade.log"))
if gfail:
    alerts.append(("grade-failures", f"grading lane: {gfail} failed grade passes (judge key? 429?)"))
# only runs the box's lane grades (grade.sh: not sweep/smoke); GRADE_LANE=mac grades at the pauses, so no backlog here
gradable = {r.split("\t")[1] for r in lines("out/runs.map") if "\t" in r and not r.startswith(("sweep", "smoke"))}
backlog = len((done_ids & gradable) - set(lines("out/runs.graded"))) if GRADE_LANE == "box" else 0
if backlog >= 8:
    alerts.append(("grade-backlog", f"grading backlog: {backlog} finished runs not graded"))

# lanes and the status line (only while the runner owns the box)
if runner:
    for lane in ("telemetry", "status") + (("grade",) if GRADE_LANE == "box" else ()):
        if not alive_pid(lane):
            alerts.append((f"lane-dead:{lane}", f"lane '{lane}' is not running"))
    p = Path("out/logs/status.log")
    if p.exists() and now - p.stat().st_mtime > 600:
        alerts.append(("status-stale", f"status.log not updated for {int((now - p.stat().st_mtime) / 60)} min"))

# no tokens for 10 min while evals run (STALL needs 30 min of nothing)
tel = list(csv.DictReader(open("out/telemetry.csv"))) if Path("out/telemetry.csv").exists() else []
def ts(r): return datetime.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
# counted from the newest vLLM start (out/vllm.args): a restart while runs register is not a stall (3 false alerts, 2026-11-24)
vstart = (R / "out/vllm.args").stat().st_mtime if (R / "out/vllm.args").exists() else 0
recent = [r for r in tel[-80:] if now - ts(r) <= 600 and r.get("gen_tokens")]
if evals and now - vstart >= 600 and len(recent) >= 30 and float(recent[-1]["gen_tokens"]) - float(recent[0]["gen_tokens"]) <= 0:
    alerts.append(("no-tokens", f"no tokens generated for 10 min while {evals} eval runs are active"))

# goodput (layer 2, plan 22/23): useful tok/s over the last GOODPUT_WIN_S against the chosen sweep's steady tok/s,
# scaled by how full the server is (in flight / C: the last S2 rows of a step legitimately run few streams). Catches
# slow or wasted work whatever the cause (throttle, errors, a stuck tool). Cost per row is price / this rate, so a
# cost-burn alert would fire at the same moment: F40 is this alert. Quiet for GOODPUT_WARM_S after evals start.
WIN, WARM = int(os.environ.get("GOODPUT_WIN_S", 600)), int(os.environ.get("GOODPUT_WARM_S", 1800))
hf = Path("out/.goodput.json")
hist = [h for h in (json.loads(hf.read_text()) if hf.exists() and evals else []) if now - h[0] <= WARM + WIN]
hist.append([now, useful]) if evals else None
hf.write_text(json.dumps(hist))
if hist and now - hist[0][0] >= WARM:
    t0, u0 = max((h for h in hist if now - h[0] >= WIN), key=lambda h: h[0], default=hist[0])
    rate = (useful - u0) / max(now - t0, 1)
    st_env = dict(l.split("=", 1) for l in lines("state/settings.env") if "=" in l)
    c = int(st_env.get("C", 48))
    sw = Path(f"out/sweep_c{c}{'prefix' if st_env.get('PREFIX_CACHE') == '1' else ''}{st_env.get('SWEEP_TAG', '')}.json")
    base = json.loads(sw.read_text())["tok_s"] if sw.exists() else float(os.environ.get("GOODPUT_BASE_TOK_S", 450))
    run_avg = [float(r["running"]) for r in recent if r.get("running")]
    load = min(1.0, sum(run_avg) / len(run_avg) / c) if run_avg else 1.0
    if rate < 0.5 * base * load:
        alerts.append(("goodput-low", "useful work below half the expected rate (slow, erroring or stuck: see telemetry "
                                      "and the cause alerts)"))

# black-box probe (layer 3): every PROBE_S while vLLM answers, in the background (a busy queue must not block the poll)
pr = Path("out/.probe_started")
if up("http://127.0.0.1:8000/health") and Path(".venv-serve/bin/python").exists() and \
        (not pr.exists() or now - pr.stat().st_mtime >= int(os.environ.get("PROBE_S", 600))):
    pr.touch()
    subprocess.Popen([".venv-serve/bin/python", "scripts/m7/ops/probe.py"], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
last = (lines("out/logs/probe.log") or [""])[-1].split()
if len(last) > 2 and last[2].startswith("fail:"):
    for shape in last[2][5:].split(","):
        alerts.append((f"probe-fail:{shape}", f"probe: vLLM rejected the '{shape}' request shape (out/logs/probe.log)"))

free_gb = int(sh(f"df -Pk {WS} | awk 'NR==2 {{print int($4/1048576)}}'") or 0)
if free_gb < 20:
    alerts.append(("disk-low", f"disk: {free_gb} GB free"))
if len(gpu) > 1 and gpu[1].isdigit() and int(gpu[1]) > 85:
    alerts.append(("gpu-hot", "GPU temperature above 85 C"))
# "Not Active" contains "Active": compare the whole field (the old substring test alerted on every healthy GPU)
if len(gpu) > 5 and "Active" in (gpu[4], gpu[5]):
    alerts.append(("gpu-throttle", "GPU thermal slowdown active (clocks cut: Korea m:149957 ran at ~48% of max, 2026-11-22)"))
try:
    about = json.loads(Path("out/drive_about.json").read_text())
except (OSError, ValueError):   # not synced yet, or an rclone error text
    about = {}
if "free" in about and about["free"] < 5e9:   # written by sync_drive (m7.sh); the 15 GB Drive filled on 2026-11-24
    alerts.append(("drive-low", f"Drive: {about['free'] / 1e9:.1f} GB free"))
# R8's decision files (plan 48 Task 6): a question the Mac hasn't answered in 30 min (plan 51; the guard stops the box at 90), and each decision's own alert
for w in Path("out/decisions").glob("*.want"):
    age = now - w.stat().st_mtime
    if not w.with_suffix(".json").exists() and age > int(os.environ.get("DECISION_WAIT_S", 1800)):
        alerts.append((f"decision-wait:{w.stem}", f"decision {w.stem}: no answer from the Mac for {int(age / 60)} min "
                                                  f"(is mac_grade.sh {phase} running?)"))
for j in Path("out/decisions").glob("*.json"):
    try:
        note = json.loads(j.read_text()).get("alert")
    except (OSError, ValueError):   # being written
        note = None
    if note:
        alerts.append((f"decision:{j.stem}", note))
dfail = sum("Drive sync failed" in x for x in lines(WS / "runner.log"))
if dfail:
    alerts.append(("drive-sync", f"Drive sync failed {dfail} times (runner log)"))
costs = [json.loads(x) for x in lines("out/costs.jsonl") if x.strip()]
used = sum(c["seconds"] for c in costs if str(c["phase"]) == phase)
# + the running step, from when m7.sh wrote "p<phase> <step>" to state/current. Not "since the last cost line": on a
# fresh host that line is an earlier phase's (R12 at start read "67 h of 15 h" from R8's last line, 2026-12-07)
if runner and cur.startswith(f"p{phase} ") and cur.split()[1] not in ("idle", "FAILED", "FUSE"):
    used += now - Path("state/current").stat().st_mtime
fuse = float(EST_H.get(int(phase), 6)) * 1.5 * 3600
if used >= 0.8 * fuse:
    alerts.append(("fuse-80", f"fuse: {used / 3600:.1f} h of {fuse / 3600:.1f} h used ({used / fuse:.0%})"))
if sh("tmux has-session -t m7 2>/dev/null && echo yes") != "yes":
    alerts.append(("tmux-gone", "tmux session m7 is gone (the secrets went with it)"))
print(f"USED_H {used / 3600:.2f}\nDISK {free_gb}")
for aid, text in alerts:
    print(f"ALERT {aid} {text}")

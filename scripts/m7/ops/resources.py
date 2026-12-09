"""Box-side: one markdown table row of resource use over the last WINDOW seconds (default 300), from telemetry.csv
(written every 15 s by scripts/m7/telemetry.sh) plus RAM, disk, load and network counters. Plain python3.
  python3 scripts/m7/ops/resources.py [WINDOW]      env: M7_ROOT, M7_WS, M7_PROC (/proc)
Columns: see HEADER (printed with --header).
"""
import csv
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HEADER = ("| time (IST) | step | GPU util avg/max % | VRAM max GiB | power avg W | temp max C | vLLM run/wait avg "
          "| KV max % | gen tok/s | prompt tok/s | preempt + | CPU% vllm/emb/harness/train | RAM used GiB | load 1m "
          "| disk free GB | net rx/tx MB | SM clock MHz (now/max), thermal slowdown |\n|" + "---|" * 17)
if "--header" in sys.argv:
    print(HEADER)
    sys.exit()
R = Path(os.environ.get("M7_ROOT", "/workspace/pokesage"))
WS = os.environ.get("M7_WS", "/workspace")
PROC = Path(os.environ.get("M7_PROC", "/proc"))
win = int(sys.argv[1]) if len(sys.argv) > 1 else 300
now = time.time()


def ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return None


def stat(rows, k, fn):
    v = [x for x in (f(r, k) for r in rows) if x is not None]
    return fn(v) if v else None


def fmt(x, nd=0):
    return "–" if x is None else f"{x:.{nd}f}"


rows = []
p = R / "out/telemetry.csv"
if p.exists():
    rows = [r for r in list(csv.DictReader(open(p)))[-int(win / 15) - 5:] if now - ts(r["utc"]) <= win]
avg = lambda v: sum(v) / len(v)
span = ts(rows[-1]["utc"]) - ts(rows[0]["utc"]) if len(rows) > 1 else 0
def rate(k):   # None when a counter reset inside the window (vLLM restarted): the delta would be negative
    a, b = (f(rows[0], k), f(rows[-1], k)) if rows else (None, None)
    return (b - a) / span if span and a is not None and b is not None and b >= a else None
cpu = "/".join(fmt(stat(rows, k, avg)) for k in ("cpu_vllm", "cpu_embedder", "cpu_harness", "cpu_train"))

mem = dict(line.split(":", 1) for line in open(PROC / "meminfo"))
kb = lambda k: int(mem[k].split()[0])
ram = (kb("MemTotal") - kb("MemAvailable")) / 1048576
net = [line.split() for line in open(PROC / "net/dev") if ":" in line and not line.strip().startswith("lo")]
rx, tx = sum(int(x[1]) for x in net), sum(int(x[9]) for x in net)
prev = R / "out/.res_net"   # counters at the previous row -> MB since then
prx, ptx = (map(int, prev.read_text().split()) if prev.exists() else (rx, tx))
prev.write_text(f"{rx} {tx}")
step = (R / "state/current").read_text().strip() if (R / "state/current").exists() else "none"
preempt = rate("preemptions")
import subprocess
q = subprocess.run("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.strip().split(",")
clk = f"{q[0].strip()}/{q[1].strip()}, {q[2].strip()}" if len(q) == 3 else "?"
print(f"| {datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime('%H:%M')} | {step} "
      f"| {fmt(stat(rows, 'gpu_util', avg))}/{fmt(stat(rows, 'gpu_util', max))} "
      f"| {fmt(stat(rows, 'mem_used_mib', max) and stat(rows, 'mem_used_mib', max) / 1024, 1)} "
      f"| {fmt(stat(rows, 'power_w', avg))} | {fmt(stat(rows, 'temp_c', max))} "
      f"| {fmt(stat(rows, 'running', avg), 1)}/{fmt(stat(rows, 'waiting', avg), 1)} "
      f"| {fmt(stat(rows, 'kv_usage', max) and stat(rows, 'kv_usage', max) * 100)} "
      f"| {fmt(rate('gen_tokens'))} | {fmt(rate('prompt_tokens'))} | {fmt(preempt and preempt * span)} "
      f"| {cpu} | {ram:.1f} | {os.getloadavg()[0]:.1f} | {shutil.disk_usage(WS).free / 1e9:.0f} "
      f"| {(rx - prx) / 1e6:.0f}/{(tx - ptx) / 1e6:.0f} | {clk} |")

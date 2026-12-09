"""Progress snapshot for the 30-min check-in (plan 48; promoted from R7's temp_files/scripts/m7/r7_progress.sh).
Runs on the box from the repo root, read-only, no LLM:

    python3 scripts/m7/ops/progress.py [--hours 6]

Per run active in the last --hours (or not finished): rows done / total, errored rows, and the share of its prompt tokens
served from vLLM's prefix cache (measured: sum of cached_tokens / sum of input_tokens over its LLM spans; needs serve.sh's
--enable-prompt-tokens-details). Then the same cache share per system; telemetry over the last 30 min (gen tok/s, GPU
busy, running sequences, preemptions); vLLM's own cache counter (cumulative and since the last call); and an ETA from the
questions left x TOKENS_PER_Q / recent tok/s (an estimate). "CACHE NOT REPORTED" = no span carried cached_tokens."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(os.environ.get("M7_ROOT", Path(__file__).resolve().parents[3]))
OUT = Path(os.environ.get("M7_OUT", ROOT / "out"))
SPLIT_N = {"dev3": 300, "test3": 700}


def total(key: str) -> int:
    """Questions a bench.sh run key asks: `sys split think model [extra]` (as bench.sh questions() counts them)."""
    parts = key.split()
    split, extra = parts[1], parts[4:]
    if "--ids" in extra:
        n = sum(1 for x in (ROOT / extra[extra.index("--ids") + 1]).read_text().splitlines() if x.strip())
    elif "/" in split:
        n = sum(1 for x in (ROOT / split).read_text().splitlines() if x.strip())
    else:
        n = SPLIT_N.get(split, 0)
    for cap in ([int(extra[extra.index("--limit") + 1])] if "--limit" in extra else []) + \
               ([int(os.environ["M7_LIMIT"])] if os.environ.get("M7_LIMIT") else []):
        n = min(n, cap)
    return n


def spans(run: Path):
    for f in (run / "trace.jsonl", run / "trace.jsonl.gz"):
        if f.exists():
            with (gzip.open(f, "rt") if f.suffix == ".gz" else f.open()) as fh:
                for line in fh:
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue   # the line being written


def cache_of(run: Path) -> tuple[int, int, bool]:
    """(cached, input, reported) over the run's LLM spans."""
    c = i = 0
    seen = False
    for s in spans(run):
        a = s.get("attrs") or {}
        if a.get("input_tokens") is None or "langfuse.observation.input" not in a:
            continue
        i += int(a["input_tokens"])
        if "cached_tokens" in a:
            seen, c = True, c + int(a["cached_tokens"])
    return c, i, seen


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def tokens_per_q() -> dict[str, int]:
    raw = os.environ.get("TOKENS_PER_Q")
    if not raw:
        line = next(x for x in (ROOT / "scripts/m7/env.sh").read_text().splitlines() if x.startswith("TOKENS_PER_Q="))
        raw = line.split(':-"', 1)[1].split('"', 1)[0]
    return {k: int(v) for k, v in (x.split("=") for x in raw.split())}


def telemetry(now_s: float) -> dict:
    p = OUT / "telemetry.csv"
    rows = list(csv.DictReader(p.open())) if p.exists() else []
    ts = lambda r: datetime.strptime(r["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()  # noqa: E731
    win = [r for r in rows if now_s - ts(r) <= 1800] or rows[-1:]
    if not win:
        return {}
    dt = max(ts(win[-1]) - ts(win[0]), 1)
    num = lambda r, k: float(r.get(k) or 0)  # noqa: E731  blank cells: nvidia-smi or vLLM (down) gave no value
    gpu = [float(r["gpu_util"]) for r in win if r.get("gpu_util")] or [0.0]
    return {"tok_s": (num(win[-1], "gen_tokens") - num(win[0], "gen_tokens")) / dt, "gpu": sum(gpu) / len(gpu),
            "low": sum(x < 80 for x in gpu) / len(gpu), "running": sum(num(r, "running") for r in win) / len(win),
            "preempt": win[-1].get("preemptions"), "temp": win[-1].get("temp_c")}


def vllm_cache() -> str:
    try:
        text = urllib.request.urlopen(os.environ.get("VLLM_URL", "http://127.0.0.1:8000") + "/metrics", timeout=5).read().decode()
    except OSError:
        return "vLLM cache counter: server not up"
    m = defaultdict(float)
    for line in text.splitlines():
        for k in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total"):
            if line.startswith(k):
                m[k] += float(line.split()[-1])
    q, h = m["vllm:prefix_cache_queries_total"], m["vllm:prefix_cache_hits_total"]
    st = OUT / ".progress_cache.json"
    last = json.loads(st.read_text()) if st.exists() else {"q": 0, "h": 0}
    st.write_text(json.dumps({"q": q, "h": h}))
    since = f"; {pct(h - last['h'], q - last['q'])} since the last snapshot" if 0 < q - last["q"] < q else ""
    return f"vLLM cache counter (since the server started): {pct(h, q)}{since}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6)
    a = ap.parse_args(argv)
    now = time.time()
    done = set((OUT / "runs.done").read_text().split()) if (OUT / "runs.done").exists() else set()
    tpq = tokens_per_q()
    cur = ROOT / "state/current"
    print("step:", cur.read_text().strip() if cur.exists() else "?")
    per_sys: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    left = rows_all = rows_done = errs = 0
    reported = False
    for line in (OUT / "runs.map").read_text().splitlines() if (OUT / "runs.map").exists() else []:
        key, _, rid = line.partition("\t")
        run, res = ROOT / "runs" / rid, ROOT / "runs" / rid / "results.jsonl"
        recent = res.exists() and now - res.stat().st_mtime <= a.hours * 3600
        if not run.exists() or (rid in done and not recent):
            continue
        matrix, k = key.split("|", 1)
        rows = [json.loads(x) for x in res.read_text().splitlines() if x.strip()] if res.exists() else []
        n, err = total(k), sum(bool(r.get("error")) for r in rows)
        c, i, seen = cache_of(run)
        reported |= seen
        sysname, think = k.split()[0], k.split()[2]
        per_sys[sysname][0] += c
        per_sys[sysname][1] += i
        rows_all, rows_done, errs = rows_all + n, rows_done + len(rows), errs + err
        if rid not in done:
            left += max(n - len(rows), 0) * tpq.get(f"{sysname}:{think}", 0)
        label = f"{matrix}|{k.split(' --ids')[0]}".replace("data/synth/c/final/probe.jsonl", "probe")
        print(f"  {label:<44} {len(rows):>4}/{n:<4} err {err:<3} cache {pct(c, i):>6} {'DONE' if rid in done else ''}")
    print(f"rows {rows_done}/{rows_all}, errors {errs}")
    print("prefix cache by system (measured): " + ", ".join(f"{s} {pct(c, i)}" for s, (c, i) in sorted(per_sys.items()))
          if reported else "CACHE NOT REPORTED: no span carries cached_tokens (serve.sh --enable-prompt-tokens-details?)")
    t = telemetry(now)
    if t:
        print(f"last 30 min: {t['tok_s']:.0f} gen tok/s, GPU {t['gpu']:.0f}% busy (< 80% on {100 * t['low']:.0f}% of "
              f"samples), {t['running']:.0f} running, preemptions {t['preempt']}, {t['temp']} C")
        if t["tok_s"] > 0 and left:
            eta = datetime.now(timezone.utc) + timedelta(seconds=left / t["tok_s"])
            print(f"ETA {eta:%H:%M}Z ({eta + timedelta(hours=5, minutes=30):%H:%M} IST) for {left / 1e6:.2f}M output "
                  "tokens left (estimate: TOKENS_PER_Q)")
    print(vllm_cache())


if __name__ == "__main__":
    main()

"""E27 (plan 48 §3): which prefix-cache configuration R8 and R9 serve with, decided by a rule written before the run.
Arm A = R7's (GPU_UTIL 0.90, no match unit); arm B = both levers (GPU_UTIL auto: vLLM sizes the KV pool; PREFIX_MATCH_UNIT
64). Each arm: a fresh server (empty cache), then `bench.sh cache-ab` under TAG=a / b (base, thinking on: the 30 S2 and
40 tripwire S2a probe rows). Measured per arm: the hit rate from vLLM's counters (delta hits / delta queries), the same
from the traces (sum of cached / sum of input tokens; must agree within 1 point, else an alert), gen tok/s, errored rows.
Rule: B if its hit rate >= A's + 3 points and gen tok/s >= 0.95 x A's and 0 errored rows; else A. B failing to start or
to finish -> A, with an alert. Writes out/decisions/e27.json ("settings": GPU_UTIL, PREFIX_MATCH_UNIT); plain python3.
  python3 scripts/m7/ops/cache_ab.py        env: M7_ROOT, M7_OUT, VLLM_URL"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from progress import cache_of  # noqa: E402  (the per-request measure the 30-min report uses)

ROOT = Path(os.environ.get("M7_ROOT", Path(__file__).resolve().parents[3]))
OUT = Path(os.environ.get("M7_OUT", ROOT / "out"))
M = ROOT / "scripts/m7"
ARMS = {"a": {"GPU_UTIL": "0.90", "PREFIX_MATCH_UNIT": ""}, "b": {"GPU_UTIL": "auto", "PREFIX_MATCH_UNIT": "64"}}
KEYS = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total", "vllm:generation_tokens_total")


def counters() -> dict[str, float]:
    text = urllib.request.urlopen(os.environ.get("VLLM_URL", "http://127.0.0.1:8000") + "/metrics", timeout=10).read().decode()
    c = dict.fromkeys(KEYS, 0.0)
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in c:
            c[name] += float(line.split()[-1])
    return c


def runs(tag: str) -> list[Path]:
    m = OUT / "runs.map"
    return [ROOT / "runs" / line.split("\t")[1] for line in (m.read_text().splitlines() if m.exists() else [])
            if line.startswith(f"cache-ab/{tag}|")]


def errored(run: Path) -> int:
    p = run / "results.jsonl"
    return sum(bool(json.loads(x).get("error")) for x in p.read_text().splitlines() if x.strip()) if p.exists() else 0


def arm(tag: str) -> dict:
    """Serve the arm fresh, run the load, measure. {"ok": False, "why": ...} when the server or the runs fail."""
    env = {**os.environ, **ARMS[tag]}   # set by the caller: they win over settings.env's lines (env.sh)
    sh = lambda *a, **kw: subprocess.run(["bash", *map(str, a)], cwd=ROOT, env={**env, **kw}).returncode  # noqa: E731
    sh(M / "serve.sh", "stop")   # an empty cache per arm
    if sh(M / "serve.sh", "base"):
        return {"ok": False, "why": "the server did not start (see out/logs/vllm.log)"}
    t0, c0 = time.time(), counters()
    if sh(M / "bench.sh", "cache-ab", TAG=tag):
        return {"ok": False, "why": "bench.sh cache-ab failed"}
    dt, c1 = time.time() - t0, counters()
    d = {k: c1[k] - c0[k] for k in KEYS}
    cached = inp = 0
    seen = False   # no span carried cached_tokens: not reported (the flag is off), not a 0% hit rate
    for r in runs(tag):
        c, i, s = cache_of(r)
        cached, inp, seen = cached + c, inp + i, seen or s
    return {"ok": True, "hit": d[KEYS[0]] / d[KEYS[1]] if d[KEYS[1]] else 0.0,
            "hit_traces": cached / inp if inp and seen else None,
            "gen_tps": d[KEYS[2]] / dt if dt else 0.0, "errors": sum(errored(r) for r in runs(tag)), "seconds": round(dt)}


def rule(a: dict, b: dict) -> str:
    """The arm R8/R9 serve with (§3's rule, written before the run)."""
    if not b.get("ok"):
        return "a"
    return "b" if b["hit"] >= a["hit"] + 0.03 and b["gen_tps"] >= 0.95 * a["gen_tps"] and b["errors"] == 0 else "a"


def main() -> None:
    res = {t: arm(t) for t in ARMS}
    if not res["a"]["ok"]:
        raise SystemExit(f"E27: arm A (R7's config) failed: {res['a']['why']}")
    pick = rule(res["a"], res["b"])
    alerts = [f"E27: arm B failed ({res['b']['why']}): A kept"] if not res["b"]["ok"] else []
    for t, r in res.items():
        if r.get("ok") and (r["hit_traces"] is None or abs(r["hit"] - r["hit_traces"]) > 0.01):
            alerts.append(f"E27 arm {t}: vLLM's hit rate {r['hit']:.3f} vs the traces' {r['hit_traces']} (> 1 point apart: "
                          "is --enable-prompt-tokens-details on?)")
    d = {"arms": res, "pick": pick, "settings": ARMS[pick], **({"alert": "; ".join(alerts)} if alerts else {})}
    (OUT / "decisions").mkdir(parents=True, exist_ok=True)
    (OUT / "decisions/e27.json").write_text(json.dumps(d, indent=1))
    print(f"E27 VERDICT arm {pick} {ARMS[pick]}: " + ", ".join(
        f"{t} hit {r['hit']:.3f} gen {r['gen_tps']:.0f} tok/s errors {r['errors']}" if r.get("ok") else f"{t} failed"
        for t, r in res.items()) + (" ALERT " + d["alert"] if alerts else ""))


if __name__ == "__main__":
    main()

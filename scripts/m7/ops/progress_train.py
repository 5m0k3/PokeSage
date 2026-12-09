"""R8 training + efficiency block of the check-in snapshot (plan 49). Runs on the Mac, read-only: progress.sh tars a few
box files (runs/finetune/*/{status,run_config,train_metrics}, a telemetry tail, state/8 markers, settings.env, costs.jsonl)
over SSH into stdin. s/step is measured between snapshots (status.json's step and time, kept in --state); the box's
train_metrics lines carry no timestamps.

    ... | python3 scripts/m7/ops/progress_train.py --state logs/r8_progress_state.json [--price 0.497]"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import re  # noqa: E402
# env.sh EST_H, the one source (plan 51 moved EST_H[8] 30 -> 26); fuse = 1.5 x (m7.sh)
EST_H = dict(enumerate(int(x) for x in re.search(r"^EST_H=\(([^)]*)\)", (Path(__file__).resolve().parents[1] / "env.sh").read_text(), re.M)[1].split()))
# shortcut: the training-left count knows R8's step names only; other phases get the cost line without it
STOPS = {"06_arms_65": 65, "08_arms_195": 195, "11_winner_390": 390}
ARMS = ("all", "mlp")   # R8 runs only (plan 51 dropped strip): the Drive restore brings other phases' runs
SLOW_TOK_S = 2000                         # Phase 2 measured 2.6-3.0k tok/s on the L40S


def _ts(s: str) -> float:
    return datetime.strptime(s.rstrip("Z"), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def _jsonl(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue   # the line being written
    return out


def _ist(t: float) -> str:
    return f"{datetime.fromtimestamp(t, timezone.utc) + timedelta(hours=5, minutes=30):%H:%M} IST"


def summarise(files: dict[str, tuple[str, float]], now: float, price: float | None,
              prev: dict[str, list[float]], phase: int = 8) -> tuple[list[str], dict[str, list[float]]]:
    """files: box path -> (text, mtime). prev: arm -> [step, status time] from the last snapshot. Returns lines, new state."""
    text = lambda p: files.get(p, ("", 0))[0]  # noqa: E731
    arms = {p.split("/")[2]: json.loads(t) for p, (t, _) in files.items()
            if p.split("/")[:2] == ["runs", "finetune"] and p.endswith("/status.json") and p.split("/")[2] in ARMS and t.strip()}
    state = {a: [s.get("step") or 0, _ts(s["time"])] for a, s in arms.items() if s.get("time")}
    lines, s_step = [], None
    if not arms:
        lines.append("train: -")
    else:
        arm = max(arms, key=lambda a: files[f"runs/finetune/{a}/status.json"][1])   # the newest status = the active run
        st = arms[arm]
        step, mx = st.get("step") or 0, st.get("max_steps") or 390
        cfg = json.loads(text(f"runs/finetune/{arm}/run_config.json") or "{}")
        stop = cfg.get("stop_at") or mx
        if arm in prev and arm in state and state[arm][0] > prev[arm][0]:
            s_step = (state[arm][1] - prev[arm][1]) / (state[arm][0] - prev[arm][0])
        m = _jsonl(text(f"runs/finetune/{arm}/train_metrics.jsonl"))
        loss = [x for x in m if "loss" in x]
        tps = [x["tokens_per_s"] for x in loss[-3:] if x.get("tokens_per_s")]   # last 3 log lines = 30 steps
        tok_s = sum(tps) / len(tps) if tps else None
        first = [x["loss"] for x in loss if x["step"] <= 50]
        f50 = sum(first) / len(first) if first else None
        val = [x for x in m if "eval_all_loss" in x]
        parts = [f"train: {arm} step {step}/{mx} (stop at {stop})",
                 f"{s_step:.1f} s/step" if s_step else "s/step ?",
                 f"{tok_s:.0f} tok/s (last 30 steps)" if tok_s else "tok/s ?"]
        if loss:
            l = loss[-1]
            parts.append(f"loss {l['loss']:.3f}" + (f" (first-50 mean {f50:.3f})" if f50 else "")
                         + f" grad {l.get('grad_norm') or 0:.2f} lr {l.get('lr') or 0:.1e}")
        if val:
            parts.append(f"val {val[-1]['eval_all_loss']:.3f} @{val[-1]['step']}")
        if s_step and stop > step:
            parts.append(f"ETA step {stop} {_ist(now + (stop - step) * s_step)}")
        lines.append(" | ".join(parts))
        flags = []
        if any(not math.isfinite(x["loss"]) for x in loss):
            flags.append("NaN/inf loss")
        if loss and f50 and math.isfinite(loss[-1]["loss"]) and loss[-1]["loss"] > 1.5 * f50:
            flags.append("loss > 1.5x first-50")
        if tok_s and tok_s < SLOW_TOK_S:
            flags.append(f"tok/s < {SLOW_TOK_S} (Phase 2: 2.6-3.0k)")
        if flags:
            lines.append("train flags: " + ", ".join(flags))

    rows = list(csv.DictReader(io.StringIO(text("out/telemetry.csv"))))
    win = [r for r in rows if r.get("utc") and now - _ts(r["utc"]) <= 1800]
    if win:
        mem = [float(r["mem_used_mib"]) for r in win if r.get("mem_used_mib")]
        tot = float(win[-1].get("mem_total_mib") or 0)
        if mem and tot:
            q = max(mem) / tot
            lines.append(f"gpu: mem peak {max(mem) / 1024:.1f}/{tot / 1024:.1f} GiB ({100 * q:.0f}%) last 30 min, "
                         f"power {win[-1].get('power_w')} W, temp {win[-1].get('temp_c')} C" + ("  !! mem > 90%" if q > 0.9 else ""))
        dt = _ts(win[-1]["utc"]) - _ts(win[0]["utc"])
        num = lambda r, k: float(r.get(k) or 0)  # noqa: E731
        dp, dg = num(win[-1], "prompt_tokens") - num(win[0], "prompt_tokens"), num(win[-1], "gen_tokens") - num(win[0], "gen_tokens")
        if dt > 0 and (dp > 0 or dg > 0):   # negative = vLLM restarted inside the window: skip
            kv = num(win[-1], "kv_usage")
            lines.append(f"serving: prompt {dp / dt:.0f} tok/s, gen {dg / dt:.0f} tok/s, KV {100 * kv if kv <= 1 else kv:.0f}%, "
                         f"running {win[-1].get('running')}, waiting {win[-1].get('waiting')} (last 30 min)")

    # this phase's lines only: a fresh host restores earlier phases' costs.jsonl (R12 read R8's 7 h, 2026-12-07)
    costs = [x for x in _jsonl(text("out/costs.jsonl")) if x.get("phase") == phase]
    used = sum(x.get("seconds", 0) for x in costs) / 3600
    usd = sum(x.get("usd", 0) for x in costs)
    settings = dict(l.split("=", 1) for l in text("state/settings.env").splitlines() if "=" in l and not l.startswith("#"))
    keep = settings.get("ARMS", "all mlp").split()
    at = lambda a: (arms.get(a) or {}).get("step") or 0  # noqa: E731
    left = 0
    if "state/8/06_arms_65" not in files:
        left += sum(max(65 - at(a), 0) for a in ("all", "mlp"))
    if "state/8/08_arms_195" not in files:
        left += sum(195 - max(at(a), 65) for a in keep if at(a) < 195)
    if "state/8/11_winner_390" not in files:
        left += 390 - 195   # shortcut: assumes the winner resumes from 195, right until step 11 starts (then use its status)
    eta = f" ≈ {left * s_step / 3600:.1f} h at {s_step:.1f} s/step" if s_step else ""
    est = EST_H.get(phase, 6)   # as health.py: an unknown phase still prints a line
    lines.append(f"phase {phase}: {used:.1f} h used of EST {est} / fuse {round(1.5 * est)} (finished steps), ${usd:.2f} spent"
                 + (f" (+ running step at ${price}/h)" if price else "")
                 + (f"; training left {left} steps{eta}" if phase == 8 else ""))
    return lines, state


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--price", type=float)
    ap.add_argument("--phase", type=int, default=8)
    a = ap.parse_args(argv)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()), mode="r:*") as tar:
        for m in tar.getmembers():
            if m.isfile():
                files[m.name.lstrip("./")] = (tar.extractfile(m).read().decode(errors="replace"), float(m.mtime))
    prev = json.loads(a.state.read_text()) if a.state.exists() else {}
    lines, state = summarise(files, datetime.now(timezone.utc).timestamp(), a.price, prev, a.phase)
    a.state.write_text(json.dumps({**prev, **state}))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

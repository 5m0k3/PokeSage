"""`eval r12` (plan 55): every metric of the R12 rental from the saved runs, measured times first.

Inputs (after the rental; docs/gpu_runbook.md R12): the graded r12 runs (runs/<id>/results.jsonl), their box traces
(runs/<id>/box/trace.jsonl.gz: scripts/r10/fetch_traces.sh '^r12-' ...), the runs map (logs/mac_grade/12.runs.map) and
the box's out/ files in data/eval/v3/r12/box/ (speed/*.json, telemetry.csv, r12_skipped.txt, parity.json, logs/vllm.log).
R7's base and R8's 325a16 rows (logs/mac_grade/{7,8}.runs.map) are the references, paired by question.

Measured, not estimated:
- a call's service time = vLLM's time_to_first_token + generation_time (queue excluded); a question's = the call graph
  of R11 (r10.waves): sequential calls add, parallel branches take the slowest;
- one user's wall time = results.jsonl latency_ms of the C=1 runs (one question in flight: the clock is the wait);
- first answer token = service time minus the answer tokens' decode (answer tokens x the call's measured mean ITL);
  S2's Critic gates the answer, so there it is the whole time;
- speeds (D by context, P by prompt, the 48-in-flight burst) from speedbench.py; MTP acceptance from the spec-decode
  counters in telemetry; model weights per configuration from vLLM's own "Model loading took … GiB" log line.
Estimated (R11's model, now with measured constants): predicted C=1 time, checked against the measured one.
Arms in out/r12_skipped.txt are left out and listed.
R13 (plan 57, `eval r12 --phase 13`): the same tables from logs/mac_grade/13.runs.map and data/eval/v3/r13/box/, plus
the best13 report (rules.best13: pooled FP8 vs pooled BF16), S3-rpc vs S3-on at one user, and accuracy per second
(within a system only: a RAG answer is always faster than an S3 one).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from pokesage.eval import r10, rules
from pokesage.eval.stats import mcnemar

NULL_FLAG = 0.05   # a run with more model calls than this lacking vllm_metrics is flagged, not averaged silently
REF_MAPS = (Path("logs/mac_grade/7.runs.map"), Path("logs/mac_grade/8.runs.map"))
R8 = "ft-all325a16"
SKIP_BY_MODEL = {"ft-fp8": "fp8", "ft-awq": "awq"}   # soft-skip names (m7.sh) of arms keyed by model, not matrix
C1 = ("r12-c1", "r13-c1")   # one user at a time: the wall clock is the wait


def parse_map(path: Path) -> list[dict]:
    """The r12 runs of a runs map: matrix (TAG dropped), tag, system, think, model, extra, run id."""
    out = []
    for line in path.read_text().splitlines():
        key, _, rid = line.partition("\t")
        if not key.startswith(("r12-", "r13-")) or key.startswith("r12-smoke"):
            continue
        m, _, k = key.partition("|")
        s, sp, t, model, *extra = k.split()
        out.append({"matrix": m.split("/")[0], "tag": m.partition("/")[2], "system": s, "split": sp, "think": t,
                    "model": model, "extra": " ".join(extra), "run": rid.strip()})
    return out


def skipped(path: Path) -> set[str]:
    return {l.split()[1] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()


def is_skipped(run: dict, skips: set[str]) -> bool:
    return run["matrix"] in skips or SKIP_BY_MODEL.get(run["model"]) in skips


def spans_of(trace: Path) -> dict[str, list[dict]]:
    by = defaultdict(list)
    with gzip.open(trace, "rt") as fh:
        for line in fh:
            s = json.loads(line)
            if s["name"] != "question" and s["attrs"].get("question_id"):
                by[s["attrs"]["question_id"]].append(s)
    return by


def measured_call_s(span: dict) -> float | None:
    """vLLM's measured prefill + decode of one call (queue excluded); a tool span keeps its recorded time."""
    if span["name"].startswith("tool "):
        return span.get("duration_ms", 0) / 1000
    m = span["attrs"].get("vllm_metrics") or {}
    if m.get("time_to_first_token_ms") is None or m.get("generation_time_ms") is None:
        return None
    return (m["time_to_first_token_ms"] + m["generation_time_ms"]) / 1000


def question_meas(spans: list[dict], system: str) -> dict | None:
    """Measured service seconds of one question over its call graph, and its first-answer-token time. None when a
    model call lacks metrics (the question is counted in null_metrics_share instead)."""
    total, last = 0.0, None
    for wave in r10.waves(spans):
        slowest = 0.0
        for branch in wave:
            t = 0.0
            for s in branch:
                x = measured_call_s(s)
                if x is None:
                    return None
                t += x
                if s["name"].startswith("llm "):
                    last = s
            slowest = max(slowest, t)
        total += slowest
    a = last["attrs"] if last else {}
    itl = ((a.get("vllm_metrics") or {}).get("mean_itl_ms") or 0) / 1000
    answer = (a.get("output_tokens") or 0) - (a.get("reasoning_tokens") or 0)
    return {"service_s": total, "ttfat_s": total if system == "s2" else total - answer * itl}


def null_share(by_q: dict[str, list[dict]]) -> float:
    calls = [s for sp in by_q.values() for s in sp if s["name"].startswith("llm ")]
    return sum(not s["attrs"].get("vllm_metrics") for s in calls) / len(calls) if calls else 0.0


def calibrate(speed: dict) -> tuple[float, float]:
    """(D, P) of one server from speedbench.py: decode at 8k context, prefill of a 10k-token prompt (the agents'
    typical sizes; the 1k/32k points are reported to show the slope)."""
    return speed["decode"]["8k"], speed["prefill"]["10k"]


def validate(pairs: list[tuple[float, float]]) -> dict:
    """pairs of (predicted, measured) seconds -> median |error| / measured, and the share within 15% (plan 54's bar)."""
    err = [abs(p - m) / m for p, m in pairs if m > 0]
    return {"n": len(err), "median_rel_err": st.median(err) if err else None,
            "within_15pct": sum(e <= 0.15 for e in err) / len(err) if err else None}


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    return st.quantiles(xs, n=100)[int(q) - 1] if len(xs) > 1 else xs[0]


def acceptance(telemetry: Path) -> dict | None:
    """MTP from the spec-decode counters: per server boot (a counter that drops = a restart), accepted / drafted
    tokens and the mean accepted length per step (1 + accepted / drafts)."""
    if not telemetry.exists():
        return None
    segs, cur, prev = [], None, None
    for r in csv.DictReader(telemetry.open()):
        try:
            v = tuple(float(r[k]) for k in ("spec_drafts", "spec_draft_tokens", "spec_accepted"))
        except (KeyError, TypeError, ValueError):
            continue
        if prev is None or v[0] < prev[0]:
            cur = [v, v]
            segs.append(cur)
        cur[1], prev = v, v
    out = []
    for a, b in segs:
        d, dt, acc = (b[i] - a[i] for i in range(3))
        if dt > 0:
            out.append({"drafts": d, "draft_tokens": dt, "accepted": acc, "rate": acc / dt, "mean_len": 1 + acc / d})
    return {"boots": out} if out else None


def weights_gib(vllm_log: Path) -> dict[str, float]:
    """serve.sh's `== <utc> <command>` line -> the following 'Model loading took X GiB' (vLLM's own number)."""
    if not vllm_log.exists():
        return {}
    out, cmd = {}, None
    for line in vllm_log.read_text(errors="replace").splitlines():
        if line.startswith("== "):
            cmd = line.split(" ", 2)[2]
        elif cmd and (m := re.search(r"Model loading took ([\d.]+) GiB", line)):
            out[cmd] = float(m[1])
    return out


def server_memory(vllm_log: Path) -> dict[str, dict[str, float]]:
    """serve.sh's `== <utc> <command>` line -> that start's weights GiB, KV cache GiB and KV cache tokens (vLLM's own
    log lines). A command started twice keeps its last start."""
    out, cur = {}, None
    for line in vllm_log.read_text(errors="replace").splitlines():
        if line.startswith("== "):
            out[line.split(" ", 2)[2]] = cur = {}
        elif cur is not None and (m := re.search(r"Model loading took ([\d.]+) GiB|Available KV cache memory: "
                                                 r"([\d.]+) GiB|GPU KV cache size: ([\d,]+) tokens", line)):
            cur["weights" if m[1] else "kv" if m[2] else "tokens"] = float((m[1] or m[2] or m[3]).replace(",", ""))
    return out


R13_SERVERS = {   # which `vllm serve` command is which server in the R12/R13 box logs
    "base": lambda c: "serve Qwen/Qwen3.5-9B" in c and not re.search("lora|speculative|quantization", c),
    "lora": lambda c: "--max-loras 1 --lora-modules ft-all325a16=" in c,
    "bf16mtp": lambda c: "--served-model-name ft-merged" in c and "speculative" in c,
    "fp8mtp": lambda c: "--served-model-name ft-fp8mtp" in c}


def r13_memory(logs=(Path("data/eval/v3/r12/box/logs/vllm.log"), Path("data/eval/v3/r13/box/logs/vllm.log"))) -> dict:
    """{base, lora, bf16mtp, fp8mtp} -> {weights, kv, tokens} of each server's last start (later logs win). Fails
    loudly if a server or one of its three lines is missing, so a chart never plots a partial row."""
    got = {}
    for log in logs:
        for cmd, mem in server_memory(log).items():
            for k, f in R13_SERVERS.items():
                if f(cmd):
                    got[k] = mem
    assert len(got) == 4 and all(len(v) == 3 for v in got.values()), f"memory lines missing: {got}"
    return got


def ref_rows(system: str, think: str, model: str, runs_dir: Path) -> list[dict] | None:
    cs = r10.cells([p for p in REF_MAPS if p.exists()])
    rid = cs.get((system, think, model))
    return rules.load(runs_dir / rid) if rid and (runs_dir / rid / "results.jsonl").exists() else None


def compare(rows: list[dict], ref: list[dict] | None) -> dict | None:
    if not ref:
        return None
    ids = {r["id"] for r in rows}
    b, f = rules.paired([r for r in ref if r["id"] in ids], rows)
    fixed, broken, p = mcnemar(rules.correct(b), rules.correct(f))
    mb, mf = r10.row_metrics(b), r10.row_metrics(f)
    return {"n": len(b), "acc_ref": mb["acc"], "acc": mf["acc"], "delta": mf["acc"] - mb["acc"], "fixed": fixed,
            "broken": broken, "p": p, "halluc_delta": mf["halluc"] - mb["halluc"],
            "first_try_json_delta": mf["first_try_json"] - mb["first_try_json"]}


def build(runs_map: Path, box: Path, runs_dir: Path = Path("runs")) -> dict:
    skips = skipped(box / "r12_skipped.txt")
    speed = {p.stem: json.loads(p.read_text()) for p in sorted((box / "speed").glob("*.json"))}
    res: dict = {"skipped": sorted(skips), "speed": speed, "cells": {}, "validation": {}, "concurrency": {},
                 "mtp": acceptance(box / "telemetry.csv"), "weights_gib": weights_gib(box / "logs/vllm.log"),
                 "parity": json.loads((box / "parity.json").read_text()) if (box / "parity.json").exists() else None}
    if "base" in speed and "base-nometrics" in speed and speed["base-nometrics"]["burst48_gen_tok_s"]:
        res["metrics_overhead"] = 1 - speed["base"]["burst48_gen_tok_s"] / speed["base-nometrics"]["burst48_gen_tok_s"]
    # shortcut: ft-bf16mtp (R13's BF16 branch) has no speedbench on its box (R12's merged-mtp measured it), so its C=1
    # cells are not validated; copy R12's speed/merged-mtp.json into the R13 box folder to validate them
    server = {"base": "base", R8: "lora", "ft-merged": "merged", "ft-fp8": "fp8", "ft-awq": "awq",
              "ft-fp8mtp": "fp8mtp", "ft-fp8only": "fp8only", "ft-bf16mtp": "merged-mtp"}
    for run in parse_map(runs_map):
        if is_skipped(run, skips):
            continue
        rd = runs_dir / run["run"]
        rows = rules.load(rd)
        trace = rd / "box/trace.jsonl.gz"
        by_q = spans_of(trace) if trace.exists() else {}
        meas = [x for q, sp in by_q.items() if (x := question_meas(sp, run["system"])) is not None]
        svc = [x["service_s"] for x in meas]
        key = "|".join(x for x in (run["matrix"] + (f"/{run['tag']}" if run["tag"] else ""), run["system"], run["think"],
                                   run["model"]) if x)
        c = {"run": run["run"], "n": len(rows), "null_metrics_share": null_share(by_q) if by_q else None,
             "missing_trace": not trace.exists(),
             "meas_service_p50": st.median(svc) if svc else None, "meas_service_mean": st.mean(svc) if svc else None,
             "meas_service_p95": pct(svc, 95), "meas_ttfat_p50": st.median(x["ttfat_s"] for x in meas) if meas else None,
             "wall_p50": st.median(r["latency_ms"] / 1000 for r in rows if r.get("latency_ms")) if rows else None}
        c["null_flag"] = c["null_metrics_share"] is not None and c["null_metrics_share"] > NULL_FLAG
        c |= {k: v for k, v in r10.row_metrics(rows).items() if k in (
            "acc", "halluc", "abstain", "first_try_json", "out_median", "reasoning_median", "budget_hit", "calls_per_q")}
        ref_model = "base" if run["model"] == "base" else R8
        if run["matrix"] not in (*C1, "r12-conc", "r12-parity", "r12-cap-pre"):
            c["vs_ref"] = compare(rows, ref_rows(run["system"], "on" if run["think"].startswith("on") else "off", ref_model,
                                                 runs_dir))
        if run["matrix"] in C1 and (srv := server.get(run["model"])) in speed and by_q:
            D, P = calibrate(speed[srv])   # the server's own measured speeds: a LoRA server's D already carries its cost
            lora = speed["lora"]["decode"]["8k"] / speed["merged"]["decode"]["8k"] \
                if srv == "lora" and "merged" in speed else None   # reported: LoRA vs merged decode, one request
            wall = {r["id"]: r["latency_ms"] / 1000 for r in rows if r.get("latency_ms")}
            pairs = [(r10.single_user_s(r10.waves(sp), run["system"], D, P, 1.0)["total"], wall[q])
                     for q, sp in by_q.items() if q in wall]
            res["validation"][key] = validate(pairs) | {"D": D, "P": P, "lora_factor": lora}
        if run["matrix"] == "r12-conc":
            res["concurrency"][f"{run['model']}|{run['tag']}"] = {"wall_p50": c["wall_p50"], "service_p50": c["meas_service_p50"]}
        res["cells"][key] = c
    if any(k.startswith("r13-on3|") for k in res["cells"]):
        res |= r13_extras(res["cells"], runs_map, runs_dir)
    return res


def r13_extras(cells: dict, runs_map: Path, runs_dir: Path) -> dict:
    """R13: the user's FP8-vs-BF16 report (the rule the Mac answered best13 with), S3-rpc / S3-on at one user, and
    accuracy per second = a 300-question cell's accuracy / its C=1 median wall time, per system and server."""
    model = next(k.split("|")[3] for k in cells if k.startswith("r13-on3|"))
    want = {"rule": "best13", "matrices": ["r13-on3"], "models": {"stack": model}, "split": "dev3"}
    try:
        best = rules.decide(want, runs_map, runs_dir, rules.ROOT / "data/eval/v3/baseline.json")
    except (ValueError, FileNotFoundError, KeyError) as e:   # a reference run not on this Mac (a fresh checkout)
        best = {"error": f"{type(e).__name__}: {e}"}
    wall = {tuple(k.split("|")[1:]): c["wall_p50"] for k, c in cells.items() if k.startswith(C1)}
    full = {tuple(k.split("|")[1:]): c["acc"] for k, c in cells.items()
            if k.split("|")[0] in ("r13-on3", "r13-rpc", "r13-rest")}
    s3 = {m: wall[("s2", "on-rpc", m)] / wall[("s2", "on", m)] for (s_, t, m) in wall
          if (s_, t) == ("s2", "on") and wall[s_, t, m] and wall.get(("s2", "on-rpc", m))}
    aps = {"|".join(k): {"acc": a, "c1_wall_p50": wall[k], "acc_per_s": a / wall[k]} for k, a in full.items() if wall.get(k)}
    return {"best13": best, "s3_rpc_over_on": s3, "acc_per_s": aps}


def _f(x, pct_=False) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{100 * x:.1f}%" if pct_ else f"{x:,.2f}"
    return str(x)


def tables(res: dict) -> str:
    out = ["# R12 metrics (plan 55): measured times, quantization, MTP, S2 node thinking, base thinking cap, merge", "",
           "_Generated by `python -m pokesage.eval r12`. Measured = vLLM per-request times or C=1 wall clocks; "
           "predicted = R11's model with this rental's measured constants._", ""]
    if res["skipped"]:
        out += [f"**Skipped arms (soft failures, left out):** {', '.join(res['skipped'])}", ""]
    out += ["## Measured speeds (speedbench, one request; burst = 48 in flight)", "",
            "| server | decode 1k / 8k / 32k tok/s | prefill 2k / 10k / 30k tok/s | burst gen tok/s |", "|---|---|---|---|"]
    for k, s in res["speed"].items():
        d, p = s.get("decode", {}), s.get("prefill", {})
        out.append(f"| {k} | {' / '.join(_f(d.get(x)) for x in ('1k', '8k', '32k'))} | "
                   f"{' / '.join(_f(p.get(x)) for x in ('2k', '10k', '30k'))} | {_f(s.get('burst48_gen_tok_s'))} |")
    if "metrics_overhead" in res:
        out += ["", f"Per-request metrics cost {_f(res['metrics_overhead'], True)} of the 48-in-flight throughput."]
    out += ["", "## One user, measured (C=1) vs predicted", "", "| cell | n | median error | within 15% | D | P |",
            "|---|---|---|---|---|---|"]
    for k, v in res["validation"].items():
        out.append(f"| {k} | {v['n']} | {_f(v['median_rel_err'], True)} | {_f(v['within_15pct'], True)} | {_f(v['D'])} | {_f(v['P'])} |")
    out += ["", "## Every arm", "", "| cell | n | acc | Δ vs ref | p | halluc Δ | JSON Δ | service p50 s | first answer p50 s | "
            "C=1 wall p50 s | null metrics |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        v = c.get("vs_ref") or {}
        out.append(f"| {k} | {c['n']} | {_f(c.get('acc'), True)} | {_f(v.get('delta'), True)} | {_f(v.get('p'))} | "
                   f"{_f(v.get('halluc_delta'), True)} | {_f(v.get('first_try_json_delta'), True)} | "
                   f"{_f(c['meas_service_p50'])} | {_f(c['meas_ttfat_p50'])} | "
                   f"{_f(c['wall_p50']) if k.startswith(C1) else '–'} | "
                   f"{_f(c['null_metrics_share'], True)}{' FLAG' if c['null_flag'] else ''} |")
    if res["concurrency"]:
        out += ["", "## Concurrency curve (60 S2a questions)", "", "| model / in flight | wall p50 s | service p50 s |",
                "|---|---|---|"]
        out += [f"| {k} | {_f(v['wall_p50'])} | {_f(v['service_p50'])} |" for k, v in res["concurrency"].items()]
    if res["mtp"]:
        out += ["", "## MTP acceptance (per server boot with speculation)", "",
                "| boot | accepted / drafted | mean accepted length |", "|---|---|---|"]
        out += [f"| {i + 1} | {_f(b['rate'], True)} | {_f(b['mean_len'])} |" for i, b in enumerate(res["mtp"]["boots"])]
    if res["weights_gib"]:
        out += ["", "## Model weights per configuration (vLLM's load line)", "", "| server command | GiB |", "|---|---|"]
        out += [f"| `{k[:120]}` | {v} |" for k, v in res["weights_gib"].items()]
    if res["parity"]:
        p = res["parity"]
        out += ["", f"**Parity (LoRA vs merged, greedy):** shared prefix median {p['median']} chars, "
                    f"{_f(p['share_ge_60'], True)} of rows ≥ 60 chars → {'PASS' if p['pass'] else 'FAIL'}"]
    if "best13" in res:
        out += r13_tables(res)
    return "\n".join(out) + "\n"


def r13_tables(res: dict) -> list[str]:
    b, out = res["best13"], ["", "## R13: FP8 vs BF16 (best13, the user's decision)", ""]
    if "error" in b:
        return out + [f"Not computed: {b['error']}"]
    failed = [s_ for s_, r in b["best13"].items() if not r["holds"]]
    why = "FP8 holds on every system's bar" if b["fp8_holds"] else f"FP8 fails the bar on {', '.join(failed)}"
    out += [f"**Recommendation:** {b['recommend']} ({why})", "",
            "| system | R12 FP8 → R13 (bar a) | p | pooled | FP8 runs | acc d (95% CI) | halluc d (95% CI) | holds |",
            "|---|---|---|---|---|---|---|---|"]
    for s_, r in b["best13"].items():
        a, d, h = r["bar_a"], r["acc_d"], r["halluc_d"]
        out.append(f"| {s_} | {_f(a['r12_fp8'], True)} → {_f(a['r13'], True)} | {_f(a['p'])} | {a['pooled']} | "
                   f"{r['fp8_runs']} | {_f(d['d'], True)} ({_f(d['ci'][0], True)}, {_f(d['ci'][1], True)}) | "
                   f"{_f(h['d'], True)} ({_f(h['ci'][0], True)}, {_f(h['ci'][1], True)}) | {r['holds']} |")
    out += ["", "**S3 at one user, Router/Planner/Critic thinking off ÷ all on (C=1 medians):** "
            + ("; ".join(f"{m} {_f(v)}×" for m, v in res["s3_rpc_over_on"].items()) or "–"), "",
            "## R13: accuracy per second (compare within a system only)", "",
            "| system · thinking · server | accuracy | C=1 median s | accuracy %/s |", "|---|---|---|---|"]
    out += [f"| {k.replace('|', ' · ')} | {_f(v['acc'], True)} | {_f(v['c1_wall_p50'])} | {100 * v['acc_per_s']:.2f} |"
            for k, v in sorted(res["acc_per_s"].items())]
    return out


def write(out_dir: Path = Path("data/eval/v3/r12"), runs_map: Path = Path("logs/mac_grade/12.runs.map"),
          runs_dir: Path = Path("runs"), phase: int = 12) -> Path:
    if phase != 12:   # R13: its own map and box folder
        out_dir, runs_map = Path(f"data/eval/v3/r{phase}"), Path(f"logs/mac_grade/{phase}.runs.map")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = build(runs_map, out_dir / "box", runs_dir)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir / "tables.md").write_text(tables(res))
    return out_dir / "tables.md"

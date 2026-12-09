"""`eval r10` (plan 53, R10 write-up): base vs fine-tuned Qwen on eval v3 dev, every metric the saved data supports.

Reads the graded rows (runs/<id>/results.jsonl), the box's model traces (runs/<id>/box/trace.jsonl.gz, fetched by
scripts/r10/fetch_traces.sh) and the box telemetry (data/eval/v3/r10/telemetry.csv). No model calls. One run's trace
is in memory at a time (8 GB Mac). Writes metrics.json (everything) and tables.md (the write-up's tables).
Absorbs temp_files/scripts/r8_hallucination.py (second use, CLAUDE.md promotion rule).
R13 (plan 57, `eval r10 --serve fp8mtp|fp8only|bf16mtp`): a third model, the serving setup the user picked, from
logs/mac_grade/13.runs.map (bf16mtp also takes R12's merged runs for the cells R13 did not rerun: same weights, and
MTP leaves outputs unchanged; marked reused). R10's own Holm family is left as published; base vs the served model is
its own family, and served vs R8 is a no-harm check with raw p. Time to answer gains each server's measured constants
(R12/R13 speedbench) beside the plan-54 bands.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from pokesage.eval import rules
from pokesage.eval.stats import bootstrap_ci, mcnemar

SYSTEMS = ("s0", "naive_rag", "s2a", "s2")
MODELS = ("base", "ft-all195", "ft-all195a16", "ft-all325a16", "ft-all390a16")
BEST = "ft-all325a16"
STATES = ("correct", "partially_correct", "incorrect", "abstained")
USD_PER_H = 0.634     # R8's L40S (Japan m:39312)
MARKERS = re.compile(r"\b(wait|hmm|actually|let me (?:re-?check|double[- ]check|verify|reconsider))\b", re.I)
PAGE = re.compile(r"\(page: ([^)\s]+)\)")


def cells(maps: list[Path]) -> dict[tuple[str, str, str], str]:
    """(system, think, model) -> run id, from the Mac grader's runs maps: R7's base-v3 and R8's dev waves, dev3 only."""
    out = {}
    for m in maps:
        for line in m.read_text().splitlines():
            key, _, rid = line.partition("\t")
            matrix, _, cmd = key.partition("|")
            parts = cmd.split()
            if matrix in ("base-v3", "v3-dev-w1", "v3-dev-w2") and len(parts) == 4 and parts[1] == "dev3":
                out[parts[0], parts[2], parts[3]] = rid.strip()
    return out


def state(r: dict) -> str:
    return "abstained" if r.get("abstained") else r["verdict"]


def _per(total: float, n: int) -> float | None:
    return total / n if n else None


def row_metrics(rows: list[dict], false_premise: frozenset = frozenset()) -> dict:
    n = len(rows)
    ok = rules.correct(rows)              # raises on ungraded rows: grade before reporting
    meta = [r.get("meta") or {} for r in rows]
    g = lambda k: [m.get(k) or 0 for m in meta]  # noqa: E731
    ans = [r for r in rows if not r.get("abstained")]
    high = [r for r in ans if (r.get("answer") or {}).get("confidence") == "high"]
    cited = [r for r in ans if (r.get("answer") or {}).get("citations")]
    fp = [r for r in rows if r["id"] in false_premise]
    nc, calls = sum(ok), sum(g("tool_calls"))
    half = lambda grader: [o for o, r in zip(ok, rows) if r["grader"] == grader]  # noqa: E731
    return {
        "n": n, "acc": nc / n, "ci": bootstrap_ci(ok),
        "code_acc": _per(sum(half("code")), len(half("code"))), "judge_acc": _per(sum(half("judge")), len(half("judge"))),
        "partial": sum(r["verdict"] == "partially_correct" for r in rows) / n,
        # hallucination = a committed (not abstained) answer graded fully incorrect, share of all rows
        "halluc": sum(r["verdict"] == "incorrect" for r in ans) / n,
        "abstain": 1 - len(ans) / n, "coverage": len(ans) / n,
        "selective_acc": _per(sum(r["verdict"] == "correct" for r in ans), len(ans)),
        "high_conf_share": _per(len(high), len(ans)),
        "high_conf_wrong": _per(sum(r["verdict"] == "incorrect" for r in high), len(high)),
        "cite_rate": _per(len(cited), len(ans)),
        "cite_valid": _per(sum(bool((r.get("meta") or {}).get("citations_valid")) for r in cited), len(cited)),
        "false_premise_fixed": [sum(bool(r.get("false_premise_corrected")) for r in fp), len(fp)],
        "cutoff_rows": sum(bool(m.get("length_cutoffs")) for m in meta),
        "out_median": st.median(g("tokens_out")), "out_mean": st.mean(g("tokens_out")),
        "reasoning_median": st.median(g("reasoning_tokens")), "in_median": st.median(g("tokens_in")),
        "in_mean": st.mean(g("tokens_in")),
        "out_per_correct": _per(sum(g("tokens_out")), nc), "in_per_correct": _per(sum(g("tokens_in")), nc),
        "budget_hit": sum(bool(m.get("budget")) for m in meta) / n,
        "first_try_json": sum(bool(m.get("schema_first_try")) for m in meta) / n,
        "calls_per_q": calls / n, "correct_per_call": _per(nc, calls),
        "malformed_per_q": sum(g("malformed_calls")) / n,
        "zero_call_share": sum(m.get("tool_calls", 0) == 0 for m in meta) / n,
        # OckBench (arXiv 2511.05722 §3.4): Acc(0-100) - 10 log(T / 10,000), T = mean output tokens. The paper names no
        # log base and its Table 1 reproduces under neither: log10 here, reported as secondary to the Pareto chart
        "ockscore": 100 * nc / n - 10 * math.log10(max(st.mean(g("tokens_out")), 1) / 10_000),
        "answer_chars_median": st.median(len((r.get("answer") or {}).get("answer") or "") for r in rows),
        # A4: does long reasoning go with wrong answers?
        "reasoning_median_correct": st.median([x for x, o in zip(g("reasoning_tokens"), ok) if o] or [0]),
        "reasoning_median_wrong": st.median([x for x, o in zip(g("reasoning_tokens"), ok) if not o] or [0]),
    }


def transition(base: list[dict], ft: list[dict]) -> dict[str, dict[str, int]]:
    """4x4 counts: base state (row) -> fine-tuned state (column), joined by id (raises if the question sets differ)."""
    b, f = rules.paired(base, ft)
    t = {s: dict.fromkeys(STATES, 0) for s in STATES}
    for x, y in zip(b, f):
        t[state(x)][state(y)] += 1
    return t


def flips(base: list[dict], ft: list[dict], by: str, meta: dict[str, dict]) -> dict[str, dict]:
    """Per slice value of `by` (a result field, else a dev-row field such as difficulty): rows fixed, broken, McNemar p."""
    b, f = rules.paired(base, ft)
    groups = defaultdict(lambda: ([], []))
    for x, y in zip(b, f):
        k = str(x.get(by) or meta.get(x["id"], {}).get(by))
        groups[k][0].append(x)
        groups[k][1].append(y)
    out = {}
    for k, (xs, ys) in sorted(groups.items()):
        fixed, broken, p = mcnemar(rules.correct(xs), rules.correct(ys))
        out[k] = {"n": len(xs), "fixed": fixed, "broken": broken, "p": p}
    return out


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (family-wise error over every comparison made on dev)."""
    m, out, run = len(pvals), {}, 0.0
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 12)
    return out


def _hits(msg: dict) -> list[str] | None:
    try:
        data = json.loads(msg.get("content") or "").get("data")
    except (ValueError, AttributeError):
        return None
    if isinstance(data, dict) and isinstance(data.get("hits"), list):
        return [h.get("doc") or h.get("parent_id") for h in data["hits"]]
    return None


# Single-user time to answer (plan 54, R11): (D decode tok/s, P prefill tok/s, LoRA decode factor).
# shortcut: D from one base single-stream measurement (40 tok/s, finetuning_learnings.md), P from loaded prefill rates,
# LoRA from an outside single-stream estimate (0.75–1.0); replace with Phase B's C=1 measurements.
LAT_BANDS = {"central": (40.0, 10_000.0, 0.93), "low": (44.0, 15_000.0, 1.0), "high": (36.0, 5_000.0, 0.75),
             "lora_best": (40.0, 10_000.0, 1.0), "lora_worst": (40.0, 10_000.0, 0.75)}
# R13 (plan 57): measured one-request speeds per server (decode at 8k, prefill at 10k, as r12.calibrate); a LoRA
# server's D already carries the adapter's cost
R12_BOX, R13_BOX = Path("data/eval/v3/r12/box"), Path("data/eval/v3/r13/box")
SPEED = {"base": R12_BOX / "speed/base.json", BEST: R12_BOX / "speed/lora.json"}
SERVE_SPEED = {"fp8mtp": R13_BOX / "speed/fp8mtp.json", "fp8only": R13_BOX / "speed/fp8only.json",
               "bf16mtp": R12_BOX / "speed/merged-mtp.json"}
SERVE_THINK = ("on", "off", "on-rpc")   # R12's r12-nodes also ran on-rp / on-c: not part of the comparison


def measured(path: Path) -> tuple[float, float] | None:
    if not path.exists():
        return None
    s_ = json.loads(path.read_text())
    return s_["decode"]["8k"], s_["prefill"]["10k"]


def serve_cells(serve: str, map13: Path, map12: Path) -> tuple[dict, set]:
    """(system, think, ft-<serve>) -> run id from R13's runs; for bf16mtp, R12's merged runs fill the cells R13 did not
    rerun (returned in `reused`). R13's own run wins where both exist."""
    model, out, reused = f"ft-{serve}", {}, set()
    srcs = [(map13, ["r13-on3", "r13-rpc", "r13-rest"], model)] + ([(map12, ["r12-q", "r12-nodes"], "ft-merged")]
                                                                     if serve == "bf16mtp" else [])
    for path, mx, src in srcs:
        for k, rid in rules.keyed(path, mx).items():
            sy, sp, t, m = k.split()[:4]
            if m == src and sp == "dev3" and t in SERVE_THINK and (sy, t, model) not in out:
                out[sy, t, model] = rid
                if src != model:
                    reused.add((sy, t, model))
    return out, reused


def _ts(s: dict) -> float:
    return datetime.fromisoformat(s["start"]).timestamp()


def waves(spans: list[dict]) -> list[list[list[dict]]]:
    """A question's llm/tool spans as waves → parallel branches → sequential calls. A branch is the children of one
    `node *` span (an S3 specialist, the composer…); a call with no node parent is its own branch. Branches whose time
    windows overlap ran in parallel (one wave); waves run one after another. Recorded times only order the calls."""
    ids = {s["span_id"]: s for s in spans if s.get("span_id")}
    branches: dict = defaultdict(list)
    for s in sorted(spans, key=_ts):
        if s["name"].startswith(("llm ", "tool ")):
            p = ids.get(s.get("parent_id"))
            branches[p["span_id"] if p and p["name"].startswith("node ") else id(s)].append(s)
    out, end = [], -math.inf
    for b in sorted(branches.values(), key=lambda b: _ts(b[0])):
        b_end = max(_ts(x) + x.get("duration_ms", 0) / 1000 for x in b)
        if out and _ts(b[0]) < end:
            out[-1].append(b)
            end = max(end, b_end)
        else:
            out.append([b])
            end = b_end
    return out


def call_s(span: dict, prev_in: int, D: float, P: float, lora: float) -> float:
    """Idle-GPU seconds for one span: a model call prefills only what its conversation hadn't sent before (prefix
    cache, never below 0) and decodes every output token (vLLM's output_tokens include reasoning); a tool span keeps
    its recorded time (CPU work, barely touched by the GPU queue)."""
    if span["name"].startswith("tool "):
        return span.get("duration_ms", 0) / 1000
    a = span["attrs"]
    return max(0, (a.get("input_tokens") or 0) - prev_in) / P + (a.get("output_tokens") or 0) / (D * lora)


def single_user_s(ws: list[list[list[dict]]], system: str, D: float, P: float, lora: float = 1.0) -> dict:
    """Total seconds = Σ waves of the slowest branch's Σ calls. TTFAT (first answer token) = total minus the last
    call's answer tokens, which stream; S3's Critic gates the answer, so there TTFAT = total."""
    prev: dict = {}
    total, last = 0.0, None
    for wave in ws:
        slowest = 0.0
        for branch in wave:
            t = 0.0
            for s in branch:
                key = (s.get("parent_id"), s["attrs"].get("node"))    # one conversation
                t += call_s(s, prev.get(key, 0), D, P, lora)
                if s["name"].startswith("llm "):
                    prev[key], last = s["attrs"].get("input_tokens") or 0, s
            slowest = max(slowest, t)
        total += slowest
    a = last["attrs"] if last else {}
    stream = ((a.get("output_tokens") or 0) - (a.get("reasoning_tokens") or 0)) / (D * lora)
    return {"total": total, "ttfat": total if system == "s2" else total - stream}


def trace_rows(box_trace: Path, keep_text: bool = False, system: str = "", lora: bool = False,
               meas: tuple[float, float] | None = None) -> dict[str, dict]:
    """Per question, from the box's spans: tokens per node, tool use (duplicates = exact repeats, failed calls and
    whether the next call changed), the pages each search returned, reasoning-loop stats, single-user time to answer
    under each LAT_BANDS setting (lora: the model is an adapter). keep_text keeps each model call's input and output
    for the judge audits."""
    by_q = defaultdict(list)
    with gzip.open(box_trace, "rt") as fh:
        for line in fh:
            s = json.loads(line)
            if s["name"] != "question" and s["attrs"].get("question_id"):
                by_q[s["attrs"]["question_id"]].append(s)
    out = {}
    for q, spans in by_q.items():
        spans.sort(key=lambda s: s["start"])
        nodes = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "reasoning": 0, "cached": 0})
        tools, seen, searches, seen_msgs, reasoning, llm = [], set(), [], set(), [], []
        for s in spans:
            a = s["attrs"]
            if s["name"].startswith("llm "):
                n = nodes[a.get("node") or s["name"][4:]]
                n["calls"] += 1
                for k, src in (("in", "input_tokens"), ("out", "output_tokens"), ("reasoning", "reasoning_tokens"),
                               ("cached", "cached_tokens")):
                    n[k] += a.get(src) or 0
                outp = a.get("langfuse.observation.output") or {}
                reasoning.append(outp.get("reasoning") or "")
                msgs = a.get("langfuse.observation.input") or []
                for m in msgs:
                    if m.get("role") == "tool":
                        key = (m.get("tool_call_id"), m.get("content"))
                        if key not in seen_msgs:
                            seen_msgs.add(key)
                            if (h := _hits(m)) is not None:
                                searches.append(h)
                    elif not searches and (pages := PAGE.findall(str(m.get("content")))):   # NaiveRAG: one retrieval
                        searches.append(pages)
                if keep_text:
                    llm.append({"node": a.get("node"), "input": msgs, "output": outp})
            elif s["name"].startswith("tool "):
                call = (s["name"], json.dumps(a.get("langfuse.observation.input"), sort_keys=True))
                tools.append({"call": call, "ok": bool(a.get("ok")), "dup": call in seen})
                seen.add(call)
        failed = [i for i, t in enumerate(tools) if not t["ok"]]
        words = " ".join(reasoning).lower().split()
        grams = list(zip(words, words[1:], words[2:], words[3:]))
        out[q] = {"nodes": dict(nodes), "tools": len(tools), "duplicates": sum(t["dup"] for t in tools),
                  "failed": len(failed),
                  "recovered": sum(i + 1 < len(tools) and tools[i + 1]["call"] != tools[i]["call"] for i in failed),
                  "searches": searches, "markers": sum(len(MARKERS.findall(r)) for r in reasoning),
                  "rep4": 1 - len(set(grams)) / len(grams) if grams else 0.0,
                  "lat1": {k: single_user_s(ws, system, D, P, lf if lora else 1.0)
                           for ws in [waves(spans)] for k, (D, P, lf) in LAT_BANDS.items()}}
        if meas:   # the server's own measured (D, P): no LoRA factor, D was measured on that server
            out[q]["lat1"]["measured"] = single_user_s(waves(spans), system, *meas)
        if keep_text:
            out[q]["llm"] = llm
    return out


def gold_hit(trace_row: dict, gold_docs: list[str]) -> dict | None:
    """Did the first search, or any search, return a gold page? None for rows without a gold page (code rows)."""
    gold = {d for d in gold_docs if d.endswith(".md")}
    if not gold:
        return None
    s = trace_row.get("searches") or []
    return {"first": bool(s and gold & set(s[0])), "any": any(gold & set(x) for x in s)}


def fit_cost(rows: list[dict], min_running: int = 40) -> tuple[float, float]:
    """GPU seconds per prompt token and per generated token on a saturated server, least squares over the telemetry's
    15-s windows: dt = a * prompt_tokens + b * gen_tokens (vLLM's cumulative counters, diffed)."""
    import numpy as np
    X, y, prev = [], [], None
    for r in rows:
        if not (r.get("prompt_tokens") and r.get("gen_tokens") and r.get("running")):
            prev = None
            continue
        cur = (datetime.fromisoformat(r["utc"].replace("Z", "+00:00")), float(r["prompt_tokens"]), float(r["gen_tokens"]))
        if prev and float(r["running"]) >= min_running:
            dt, dp, dg = (cur[0] - prev[0]).total_seconds(), cur[1] - prev[1], cur[2] - prev[2]
            if 0 < dt <= 30 and dp >= 0 and dg > 0:     # a counter reset (server restart) gives dp < 0: skipped
                X.append([dp, dg])
                y.append(dt)
        prev = cur
    if len(y) < 10:
        raise ValueError(f"only {len(y)} saturated telemetry windows: no cost fit")
    a, b = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    return float(a), float(b)


def _trace_summary(tr: dict, rows: list[dict], gold: dict[str, list[str]]) -> dict:
    nodes = defaultdict(lambda: defaultdict(float))
    for t in tr.values():
        for k, v in t["nodes"].items():
            for f, x in v.items():
                nodes[k][f] += x / len(rows)
    hits = [h for r in rows if (h := gold_hit(tr.get(r["id"], {}), gold.get(r["id"], []))) is not None]
    tools = sum(t["tools"] for t in tr.values())
    failed = sum(t["failed"] for t in tr.values())
    cached = sum(v["cached"] for t in tr.values() for v in t["nodes"].values())
    tin = sum(v["in"] for t in tr.values() for v in t["nodes"].values())
    return {"nodes_per_q": {k: dict(v) for k, v in nodes.items()},
            "duplicate_rate": _per(sum(t["duplicates"] for t in tr.values()), tools),
            "failed_rate": _per(failed, tools), "recovered_share": _per(sum(t["recovered"] for t in tr.values()), failed),
            "searches_per_q": sum(len(t["searches"]) for t in tr.values()) / len(rows),
            **({"gold_hit_first": _per(sum(h["first"] for h in hits), len(hits)),
                "gold_hit_any": _per(sum(h["any"] for h in hits), len(hits)), "gold_n": len(hits)}
               if any(t["searches"] for t in tr.values()) else {}),       # S0 never searches
            "cached_share": _per(cached, tin) if cached else None,          # R7's spans carry no cached_tokens
            "rep4_median": st.median([t["rep4"] for t in tr.values()] or [0]),
            "markers_mean": st.mean([t["markers"] for t in tr.values()] or [0]),
            "missing_traces": sum(r["id"] not in tr for r in rows),
            **_lat_summary([t["lat1"] for t in tr.values() if "lat1" in t])}


def _lat_summary(lats: list[dict]) -> dict:
    """Single-user seconds per question (plan 54): central p50/mean/p95, TTFAT p50, the p50 band over every constant
    (low/high) and over the LoRA factor alone (best/worst)."""
    if not lats:
        return {}
    p50 = lambda k, f="total": st.median(x[k][f] for x in lats)
    c = [x["central"]["total"] for x in lats]
    return {"lat1_p50": p50("central"), "lat1_mean": st.mean(c),
            "lat1_p95": st.quantiles(c, n=20)[-1] if len(c) > 1 else c[0], "ttfat1_p50": p50("central", "ttfat"),
            "lat1_band": [p50("low"), p50("high")], "lat1_lora_p50": [p50("lora_best"), p50("lora_worst")],
            **({"lat1_meas_p50": p50("measured"), "ttfat1_meas_p50": p50("measured", "ttfat"),
                "lat1_meas_p95": st.quantiles([x["measured"]["total"] for x in lats], n=20)[-1] if len(lats) > 1
                else lats[0]["measured"]["total"]} if "measured" in lats[0] else {})}


def lat_ratio(base: dict, ft: dict) -> dict | None:
    """How many times sooner the fine-tuned model answers (p50). D and P cancel on decode-bound cells, so the band
    comes from the LoRA factor alone."""
    if "lat1_p50" not in base or "lat1_p50" not in ft:
        return None
    b = base["lat1_p50"]
    return {"central": b / ft["lat1_p50"], "lora_worst": b / ft["lat1_lora_p50"][1],
            "lora_best": b / ft["lat1_lora_p50"][0]}


def build(runs_dir: Path, maps: list[Path], dev: Path, telemetry: Path | None, serve: str | None = None,
          serve_maps: tuple[Path, Path] = (Path("logs/mac_grade/13.runs.map"), Path("logs/mac_grade/12.runs.map"))) -> dict:
    devrows = {(x := json.loads(line))["id"]: x for line in dev.read_text().splitlines() if line.strip()}
    false_premise = frozenset(k for k, v in devrows.items() if v.get("premise") == "false")
    gold = {k: v.get("docs") or [v.get("doc") or ""] for k, v in devrows.items()}
    cost = None
    if telemetry and telemetry.exists():
        with telemetry.open() as fh:
            a, b = fit_cost(list(csv.DictReader(fh)))
        cost = {"s_per_prompt_tok": a, "s_per_gen_tok": b, "usd_per_h": USD_PER_H,
                "note": "estimate: least squares on saturated 15-s telemetry windows, all phases on Drive"}
    cs = cells(maps)
    res: dict = {"cost_model": cost, "cells": {}, "vs_base": {}, "extra": {}}
    pvals, pv_serve, reused, sm = {}, {}, set(), f"ft-{serve}" if serve else None
    meas = {k: measured(p) for k, p in SPEED.items()}
    if serve:
        sc, reused = serve_cells(serve, *serve_maps)
        cs |= sc
        meas[sm] = measured(SERVE_SPEED[serve])
        res["serve"] = {"model": sm, "reused_from_r12": sorted("|".join(k) for k in reused), "cost_model": None}
        if (R13_BOX / "telemetry.csv").exists():
            # shortcut: the fit spans every R13 step (both servers if the user picked bf16mtp); fine while one server
            # dominates the saturated windows, split by server start times if a phase serves two for long
            with (R13_BOX / "telemetry.csv").open() as fh:
                try:
                    a_, b_ = fit_cost(list(csv.DictReader(fh)))
                    res["serve"]["cost_model"] = {"s_per_prompt_tok": a_, "s_per_gen_tok": b_}
                except ValueError as e:   # too few saturated windows
                    res["serve"]["cost_model"] = {"error": str(e)}
    for (sysn, think, model), rid in sorted(cs.items()):
        rows = rules.load(runs_dir / rid)
        m = row_metrics(rows, false_premise) | {"run": rid, "reused_from_r12": (sysn, think, model) in reused}
        box = runs_dir / rid / "box/trace.jsonl.gz"
        if box.exists():
            m |= _trace_summary(trace_rows(box, system=sysn, lora=model != "base", meas=meas.get(model)), rows, gold)
        cm = (res["serve"]["cost_model"] or {}) if model == sm else cost
        if cm and "s_per_gen_tok" in cm:
            gpu_s = cm["s_per_prompt_tok"] * m["in_mean"] + cm["s_per_gen_tok"] * m["out_mean"]
            m |= {"est_gpu_s_per_q": gpu_s, "est_usd_per_1k": gpu_s * 1000 / 3600 * USD_PER_H}
        res["cells"][f"{sysn}|{think}|{model}"] = m
        if model != "base" and (sysn, think, "base") in cs:
            base = rules.load(runs_dir / cs[sysn, think, "base"])
            b, f = rules.paired(base, rows)
            fixed, broken, p = mcnemar(rules.correct(b), rules.correct(f))
            key = f"{sysn}|{think}|{model}"
            (pv_serve if model == sm else pvals)[key] = p   # R10's published family stays as it was
            d = [int(y) - int(x) for x, y in zip(rules.correct(b), rules.correct(f))]
            res["vs_base"][key] = {"delta": sum(d) / len(d), "delta_ci": bootstrap_ci(d), "fixed": fixed,
                                   "broken": broken, "p": p,
                                   "lat1_ratio": lat_ratio(res["cells"].get(f"{sysn}|{think}|base", {}), m)}
            if model in (BEST, sm):
                res["vs_base"][key] |= {"transition": transition(base, rows),
                                        "flips": {by: flips(base, rows, by, devrows)
                                                  for by in ("grader", "stratum", "bucket", "difficulty")}}
    for k, h in holm(pvals).items():
        res["vs_base"][k]["p_holm"] = h
    for k, h in holm(pv_serve).items():   # base vs the served model: its own family
        res["vs_base"][k]["p_holm"] = h
    res["extra"]["n_comparisons"] = len(pvals)
    if serve:   # no-harm: the served model vs R8's LoRA, raw exact p + paired CI (a correction would hide a regression)
        res["serve"]["vs_r8"] = {}
        for (sysn, think, model) in sorted(k for k in cs if k[2] == sm):
            ref = (sysn, "on" if think == "on-rpc" else think, BEST)   # S3-rpc is compared with R8's S3 all-on
            if ref in cs:
                b, f = rules.paired(rules.load(runs_dir / cs[ref]), rules.load(runs_dir / cs[sysn, think, model]))
                fixed, broken, p = mcnemar(rules.correct(b), rules.correct(f))
                d = [int(y) - int(x) for x, y in zip(rules.correct(b), rules.correct(f))]
                res["serve"]["vs_r8"][f"{sysn}|{think}"] = {"delta": sum(d) / len(d), "delta_ci": bootstrap_ci(d),
                                                            "fixed": fixed, "broken": broken, "p": p}
        res["serve"]["speed"] = {m_: json.loads(p.read_text()) for m_, p in
                                 ({"base": SPEED["base"], BEST: SPEED[BEST], sm: SERVE_SPEED[serve]}).items() if p.exists()}
        res["serve"]["c1_wall_p50"] = {}
        for path in (Path("data/eval/v3/r12/metrics.json"), Path("data/eval/v3/r13/metrics.json")):
            if path.exists():
                for k, c in json.loads(path.read_text())["cells"].items():
                    mx, sy, t, m_ = k.split("|")
                    if mx in ("r12-c1", "r13-c1") and m_ in ("base", BEST, sm):
                        res["serve"]["c1_wall_p50"][f"{sy}|{t}|{m_}"] = c["wall_p50"]

    def paired_test(x, y):
        b, f = rules.paired(rules.load(runs_dir / cs[x]), rules.load(runs_dir / cs[y]))
        fixed, broken, p = mcnemar(rules.correct(b), rules.correct(f))
        return {"a": "|".join(x), "b": "|".join(y), "acc_a": rules.acc(b), "acc_b": rules.acc(f), "b_wins": fixed,
                "a_wins": broken, "p": p}
    res["extra"]["s2a_ft_on_vs_s2_base_on"] = paired_test(("s2", "on", "base"), ("s2a", "on", BEST))
    res["extra"]["s2a_ft_on_vs_s2a_base_off"] = paired_test(("s2a", "off", "base"), ("s2a", "on", BEST))
    res["extra"]["naive_rag_ft_off_vs_base_on"] = paired_test(("naive_rag", "on", "base"), ("naive_rag", "off", BEST))
    return res


def _f(x, pct=False):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{100 * x:.1f}%" if pct else (f"{x:,.0f}" if abs(x) >= 100 else f"{x:.2f}")
    return str(x)


def tables(res: dict) -> str:
    c, v = res["cells"], res["vs_base"]
    out = ["# R10 metrics: base vs fine-tuned (eval v3 dev, 300 rows per cell)", "",
           f"_Generated by `python -m pokesage.eval r10`. Comparisons on dev: {res['extra']['n_comparisons']} "
           "(Holm-adjusted p below). GPU time and $ are estimates from the telemetry fit, not measured per row._", ""]
    pct = ("acc", "judge_acc", "code_acc", "halluc", "abstain", "selective_acc", "coverage", "budget_hit",
           "first_try_json", "zero_call_share", "gold_hit_first", "gold_hit_any", "cached_share", "high_conf_wrong")
    sections = {
        "Accuracy and reliability": ["acc", "code_acc", "judge_acc", "halluc", "abstain", "coverage", "selective_acc",
                                     "high_conf_wrong", "cutoff_rows"],
        "Efficiency": ["out_median", "reasoning_median", "in_median", "out_per_correct", "in_per_correct",
                       "est_gpu_s_per_q", "est_usd_per_1k", "ockscore", "answer_chars_median"],
        "Agent hygiene": ["calls_per_q", "correct_per_call", "budget_hit", "first_try_json", "zero_call_share",
                          "duplicate_rate", "failed_rate", "recovered_share", "searches_per_q", "gold_hit_first",
                          "gold_hit_any", "cached_share"],
        "Reasoning": ["reasoning_median_correct", "reasoning_median_wrong", "rep4_median", "markers_mean"],
        "Time to answer, one user on an idle L40S (seconds, estimated from tokens; plan 54)":
            ["lat1_p50", "ttfat1_p50", "lat1_mean", "lat1_p95"],
    }
    sm = (res.get("serve") or {}).get("model")
    if sm:
        sections["Time to answer with each server's measured speeds (R12/R13 speedbench; plan 57)"] = \
            ["lat1_meas_p50", "ttfat1_meas_p50", "lat1_meas_p95"]
    shown = ("base", BEST, sm)
    for title, cols in sections.items():
        out += [f"## {title}", "", "| system | think | model | " + " | ".join(cols) + " |",
                "|---|---|---|" + "---|" * len(cols)]
        for k, m in c.items():
            if k.split("|")[2] in shown:
                out.append("| " + " | ".join(k.split("|")) + ("*" if m.get("reused_from_r12") else "") + " | " +
                           " | ".join(_f(m.get(col), col in pct) for col in cols) + " |")
        out.append("")
    out += [f"## {BEST} answers N× sooner than base (p50; band = LoRA factor 0.75–1.0)", "",
            "| cell | central | LoRA worst | LoRA best | band (all constants), base → ft |", "|---|---|---|---|---|"]
    for k, d in v.items():
        if k.endswith((BEST, sm or BEST)) and (r := d.get("lat1_ratio")):
            b, f = c[k.rsplit("|", 1)[0] + "|base"]["lat1_band"], c[k]["lat1_band"]
            out.append(f"| {k} | {r['central']:.1f}× | {r['lora_worst']:.1f}× | {r['lora_best']:.1f}× | "
                       f"{b[0]:.0f}–{b[1]:.0f} s → {f[0]:.0f}–{f[1]:.0f} s |")
    out += ["", "## Every candidate vs base (Δ accuracy, McNemar)", "",
            "| cell | Δ | 95% CI | fixed | broken | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for k, d in v.items():
        out.append(f"| {k} | {100 * d['delta']:+.1f} | {100 * d['delta_ci'][0]:+.1f} … {100 * d['delta_ci'][1]:+.1f} | "
                   f"{d['fixed']} | {d['broken']} | {d['p']:.3g} | {d['p_holm']:.3g} |")
    out += ["", f"## Transitions, base → {BEST} (rows: base state; columns: fine-tuned state)", ""]
    for k, d in v.items():
        if "transition" in d:
            out += [f"**{k}**", "", "| base \\ ft | " + " | ".join(STATES) + " |", "|---|" + "---|" * 4]
            out += [f"| {s} | " + " | ".join(str(d["transition"][s][t]) for t in STATES) + " |" for s in STATES]
            out.append("")
    out += [f"## Where {BEST}'s changes come from (fixed / broken rows, p)", ""]
    for k, d in v.items():
        if "flips" in d:
            out.append(f"**{k}**: " + "; ".join(f"{by} " + ", ".join(f"{s} +{x['fixed']}/−{x['broken']}"
                                                                     for s, x in g.items())
                                               for by, g in d["flips"].items()))
            out.append("")
    if sm:
        out += serve_tables(res)
    out += ["## Paired cross-system checks", "", "| a | b | acc a | acc b | b wins | a wins | p |", "|---|---|---|---|---|---|---|"]
    for k, d in res["extra"].items():
        if isinstance(d, dict):
            out.append(f"| {d['a']} | {d['b']} | {_f(d['acc_a'], True)} | {_f(d['acc_b'], True)} | {d['b_wins']} | "
                       f"{d['a_wins']} | {d['p']:.3g} |")
    return "\n".join(out) + "\n"


def serve_tables(res: dict) -> list[str]:
    sv, sm = res["serve"], res["serve"]["model"]
    out = [f"## {sm} (the user's pick, plan 57) vs {BEST}: no-harm check (raw exact McNemar p, not Holm-adjusted)", "",
           (f"\\* = R12's merged run (same weights; MTP leaves outputs unchanged): {', '.join(sv['reused_from_r12'])}"
            if sv["reused_from_r12"] else "All cells are R13's own runs."), "",
           f"Base vs {sm} p-values above are Holm-adjusted within their own family; R10's {res['extra']['n_comparisons']} "
           "comparisons keep their published values.", "",
           "| cell | Δ vs R8 | 95% CI | fixed | broken | p |", "|---|---|---|---|---|---|"]
    for k, d in sv["vs_r8"].items():
        out.append(f"| {k} | {100 * d['delta']:+.1f} | {100 * d['delta_ci'][0]:+.1f} … {100 * d['delta_ci'][1]:+.1f} | "
                   f"{d['fixed']} | {d['broken']} | {d['p']:.3g} |")
    out += ["", "## Serving (one request; burst = 48 in flight)", "",
            "| model | decode 1k / 8k / 32k tok/s | prefill 10k tok/s | burst gen tok/s |", "|---|---|---|---|"]
    for m_, s_ in sv["speed"].items():
        d = s_.get("decode", {})
        out.append(f"| {m_} | {' / '.join(_f(d.get(x)) for x in ('1k', '8k', '32k'))} | "
                   f"{_f(s_.get('prefill', {}).get('10k'))} | {_f(s_.get('burst48_gen_tok_s'))} |")
    out += ["", "## Measured one-user wall time (C=1 medians, seconds; 10 questions per cell)", "",
            f"| cell | base | {BEST} | {sm} |", "|---|---|---|---|"]
    w = sv["c1_wall_p50"]
    for cell in sorted({k.rsplit("|", 1)[0] for k in w}):
        out.append(f"| {cell} | " + " | ".join(_f(w.get(f"{cell}|{m_}")) for m_ in ("base", BEST, sm)) + " |")
    return out + [""]


def write(out_dir: Path, runs_dir: Path = Path("runs"), maps: tuple[Path, ...] = (
        Path("logs/mac_grade/7.runs.map"), Path("logs/mac_grade/8.runs.map")),
        dev: Path = Path("data/eval/v3/dev.jsonl"), serve: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = build(runs_dir, list(maps), dev, out_dir / "telemetry.csv", serve=serve)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir / "tables.md").write_text(tables(res))
    return out_dir / "tables.md"

"""`eval report` (roadmap 6.3): everything is read from runs/<run_id>/ (results.jsonl, manifest.json), so a report
can be re-made at any time without re-running a system.

Writes runs/<run_id>/report.json and report.md:
- accuracy, strict and lenient, per G2 group, stratum, tier and bucket, with 95% bootstrap CIs (graded rows only);
- the low-copy slice, false-premise correction, held_out abstention, the abstention slice;
- latency p50/p95, tokens, cost, tool calls; error, budget-hit and degraded rates;
- answer JSON valid first try / after repair, citation validity (M3);
- with --vs: paired McNemar per group, and the ids fixed and broken.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pokesage import settings
from pokesage.eval import data
from pokesage.eval.stats import bootstrap_ci, mcnemar
from pokesage.retrieval.bench import LOW_COPY

# Gate G2's skill group (roadmap 1): the tool-dependent strata, judged together
SKILL = {"skill_damage", "skill_stat", "skill_turn_order", "skill_catch", "skill_legality", "skill_multi_hop",
         "skill_damage_ko", "skill_multi_hop3", "skill_team"}


def load(run_dir: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").open(encoding="utf-8")]
    return rows, json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def groups(r: dict, low: set[str]) -> list[str]:
    g = [f"stratum:{r['stratum']}", f"tier:{r['tier']}", f"bucket:{r['bucket']}", r["grader"] or "none"]
    if r["stratum"] in SKILL:
        g.append("skill")
    if r["grader"] == "judge":
        g.append("knowledge")
    if r["id"] in low:
        g.append("low_copy")
    return g


def slice_metric(rs: list[dict], manifest: dict, slice_ids: set[str]) -> dict | None:
    """Abstention on the slice, only for the run that is the abstention run (held-out games kept out of retrieval);
    any other run merely contains those ids, and its number would mislead."""
    if not manifest.get("abstention_slice"):
        return None
    hit = [r for r in rs if r["id"] in slice_ids]
    return {"n": len(hit), "abstained": sum(r["abstained"] for r in hit)}


def acc(rs: list[dict], n_boot: int) -> dict:
    graded = [r for r in rs if r["verdict"] != "ungraded"]
    out = {"n": len(graded), "ungraded": len(rs) - len(graded)}
    for kind, ok in (("strict", lambda r: r["verdict"] == "correct"), ("lenient", lambda r: bool(r["lenient"]))):
        xs = [ok(r) for r in graded]
        out[kind] = {"acc": sum(xs) / len(xs), "ci": bootstrap_ci(xs, n_boot)} if xs else {"acc": None, "ci": None}
    return out


def ledger_costs(run_dir: Path) -> dict:
    """Every priced call of the run (the system's and the judge's), per model, from runs/<id>/ledger.jsonl."""
    out: dict[str, dict] = {}
    path = run_dir / "ledger.jsonl"
    for line in (path.open(encoding="utf-8") if path.exists() else []):
        x = json.loads(line)
        m = out.setdefault(x["model"], {"calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0})
        m["calls"] += 1
        m["cost_usd"] = round(m["cost_usd"] + x.get("cost_usd", 0.0), 6)
        m["input_tokens"] += x.get("input_tokens", 0)
        m["output_tokens"] += x.get("output_tokens", 0)
    return out


def agent_metrics(rs: list[dict]) -> dict:
    """Tool-using systems (S2a on): share of tool calls that ran without error, model turns per question, results
    cut for size, and calls per tool. None/empty for systems without tools."""
    ms = [r.get("meta") or {} for r in rs]
    ag = [m for m in ms if "turns" in m]
    calls = sum(m.get("tool_calls", 0) for m in ag)
    use: dict[str, int] = {}
    for m in ag:
        for e in m.get("evidence", []):
            use[e["tool"]] = use.get(e["tool"], 0) + 1
    return {"tool_valid_rate": sum(m.get("tool_calls_ok", 0) for m in ag) / calls if calls else None,
            "turns_mean": sum(m["turns"] for m in ag) / len(ag) if ag else None,
            "truncated_results": sum(m.get("truncated_results", 0) for m in ag),
            "tool_use": dict(sorted(use.items(), key=lambda x: (-x[1], x[0])))}


def call_quality(rs: list[dict]) -> dict:
    """Answer-contract health (roadmap 7): JSON valid on the first try, valid after the one repair call, and every
    cited evidence id real. Rows that never reached a valid answer for another reason (a timeout) are left out of
    the schema shares; None when no row has these meta keys (oracle, null)."""
    # an S2 composer_fallback row was never valid: its answer is code-built, like S2a's ValueError row
    ok = [r["meta"] for r in rs if "schema_first_try" in (r.get("meta") or {}) and not r["meta"].get("composer_fallback")]
    bad = sum(str(r.get("error") or "").startswith("ValueError: schema invalid") or
              bool((r.get("meta") or {}).get("composer_fallback")) for r in rs)
    n = len(ok) + bad
    return {"schema_valid_first_try": sum(m["schema_first_try"] for m in ok) / n if n else None,
            "schema_valid_after_repair": len(ok) / n if n else None,
            "citation_valid_rate": sum(m["citations_valid"] for m in ok) / len(ok) if ok else None}


def flag_rate(rs: list[dict], test) -> float:
    """Share of rows with at least one flag (answer or meta) passing `test`: a row with several counts once."""
    def flags(r):
        return [*((r.get("meta") or {}).get("flags") or []), *((r.get("answer") or {}).get("flags") or [])]
    return sum(any(test(f) for f in flags(r)) for r in rs) / len(rs) if rs else 0


def summarise(rs: list[dict], split: str, manifest: dict | None = None) -> dict:
    n_boot = settings.load("eval").bootstrap_samples
    rows = {r["id"]: r for r in data.rows(split)}
    low = {i for i, r in rows.items() if r.get("evidence") and data.copy_share(r) <= LOW_COPY}
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rs:
        for g in groups(r, low):
            by[g].append(r)
    premise = [r for r in rs if r["premise"] and r["false_premise_corrected"] is not None]
    held = [r for r in rs if r["stratum"] == "held_out"]
    lat = [r["latency_ms"] for r in rs]
    meta = [r.get("meta") or {} for r in rs]
    return {
        "rows": len(rs), "ungraded": sum(r["verdict"] == "ungraded" for r in rs),
        "groups": {g: acc(v, n_boot) for g, v in sorted(by.items())},
        "false_premise_corrected": (sum(r["false_premise_corrected"] for r in premise) / len(premise)) if premise else None,
        "held_out_abstained": (sum(r["abstained"] for r in held) / len(held)) if held else None,
        "abstention_slice": slice_metric(rs, manifest or {}, set(data.abstention_slice())),
        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))} if lat else None,
        "tokens_in": sum(m.get("tokens_in", 0) for m in meta), "tokens_out": sum(m.get("tokens_out", 0) for m in meta),
        "cost_usd": round(sum(m.get("cost_usd", 0.0) for m in meta), 4),
        "tool_calls_mean": (sum(m.get("tool_calls", 0) for m in meta) / len(rs)) if rs else 0,
        # the system's failures only; a judge that failed leaves the row ungraded, which is not the system's fault
        "error_rate": sum(bool(r["error"]) and not r["error"].startswith("judge:") for r in rs) / len(rs) if rs else 0,
        "judge_error_rate": sum(str(r["error"] or "").startswith("judge:") for r in rs) / len(rs) if rs else 0,
        # more than one entry = the run's knowledge rows were graded by different judges (or judge settings)
        "judge_graders": sorted({r["grader_id"] for r in rs if r.get("grader") == "judge" and r.get("grader_id")}),
        "budget_hit_rate": flag_rate(rs, lambda f: "budget_hit" in f),
        "degraded_rate": flag_rate(rs, lambda f: f.startswith("degraded")),
        **call_quality(rs),
        **agent_metrics(rs),
    }


def compare(rs: list[dict], ms: dict, other: list[dict], mo: dict) -> dict:
    """This run against another on the same questions: McNemar per group on strict correctness."""
    if (ms.get("split"), ms.get("mode")) != (mo.get("split"), mo.get("mode")):
        raise ValueError(f"different splits or modes: {ms.get('split')}/{ms.get('mode')} vs "
                         f"{mo.get('split')}/{mo.get('mode')}")
    a, b = {r["id"]: r for r in other}, {r["id"]: r for r in rs}
    if set(a) != set(b):
        raise ValueError(f"different rows: {len(set(a) - set(b))} only in the other run, {len(set(b) - set(a))} only here")
    by: dict[str, list[str]] = defaultdict(list)
    for r in rs:
        if r["verdict"] != "ungraded" and a[r["id"]]["verdict"] != "ungraded":
            for g in {"skill", "knowledge", "code"} & set(groups(r, set())):
                by[g].append(r["id"])
    out = {}
    for g, ids in by.items():
        x = [a[i]["verdict"] == "correct" for i in ids]
        y = [b[i]["verdict"] == "correct" for i in ids]
        fixed, broken, p = mcnemar(x, y)
        out[g] = {"n": len(ids), "fixed_n": fixed, "broken_n": broken, "p": p,
                  "fixed": [i for i, u, v in zip(ids, x, y) if not u and v],
                  "broken": [i for i, u, v in zip(ids, x, y) if u and not v]}
    return {"other": mo["run_id"], "groups": out}


def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def markdown(rep: dict, run_id: str) -> str:
    lines = [f"# Report: {run_id}", "", f"Rows {rep['rows']}, ungraded {rep['ungraded']}.", "",
             "| Group | n | strict | 95% CI | lenient |", "|---|---|---|---|---|"]
    for g, v in rep["groups"].items():
        s, l = v["strict"], v["lenient"]
        ci = "—" if not s["ci"] else f"{_pct(s['ci'][0])}–{_pct(s['ci'][1])}"
        lines.append(f"| {g} | {v['n']} | {_pct(s['acc'])} | {ci} | {_pct(l['acc'])} |")
    lines += ["", f"- False premise corrected: {_pct(rep['false_premise_corrected'])}",
              f"- held_out abstained: {_pct(rep['held_out_abstained'])}",
              f"- Abstention slice: {rep['abstention_slice']}",
              f"- Latency: {rep['latency_ms']}; tokens in/out {rep['tokens_in']}/{rep['tokens_out']}; "
              f"cost ${rep['cost_usd']}; tool calls/question {rep['tool_calls_mean']:.2f}",
              f"- Error {_pct(rep['error_rate'])}, budget hit {_pct(rep['budget_hit_rate'])}, "
              f"degraded {_pct(rep['degraded_rate'])}",
              f"- Errors: judge {_pct(rep.get('judge_error_rate'))}; judges used: {rep.get('judge_graders')}"
              + (" **(more than one: re-grade with `eval grade --all`)**" if len(rep.get("judge_graders") or []) > 1 else ""),
              f"- All priced calls by model (system + judge, from ledger.jsonl): {rep.get('ledger_costs')}",
              f"- Tools: calls ran without error {_pct(rep.get('tool_valid_rate'))}; model turns/question "
              f"{rep.get('turns_mean') if rep.get('turns_mean') is None else round(rep['turns_mean'], 2)}; results cut "
              f"{rep.get('truncated_results')}; calls per tool {rep.get('tool_use')}",
              f"- Answer JSON valid first try {_pct(rep.get('schema_valid_first_try'))}, after repair "
              f"{_pct(rep.get('schema_valid_after_repair'))}; citations valid {_pct(rep.get('citation_valid_rate'))}"]
    if rep.get("vs"):
        lines += ["", f"## Against {rep['vs']['other']}", "", "| Group | n | fixed | broken | McNemar p |",
                  "|---|---|---|---|---|"]
        for g, v in rep["vs"]["groups"].items():
            lines.append(f"| {g} | {v['n']} | {v['fixed_n']} | {v['broken_n']} | {v['p']:.4g} |")
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, vs: Path | None = None) -> Path:
    rs, m = load(run_dir)
    rep = summarise(rs, m["split"], m)
    rep["ledger_costs"] = ledger_costs(run_dir)
    if vs:
        rep["vs"] = compare(rs, m, *load(vs))
    (run_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    out = run_dir / "report.md"
    out.write_text(markdown(rep, m["run_id"]), encoding="utf-8")
    return out

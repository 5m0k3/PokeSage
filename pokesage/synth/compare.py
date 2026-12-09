"""The model-comparison report for a named pilot (data/synth/pilot_models): per-model first-attempt pass
rates by tier with confidence intervals, failure causes, cost per passed sample, the judge's rubric scores,
a paired comparison against the baseline on the slots both finished, and the primary judge's agreement with
the shadow judge. Written to reviews/model-compare-<date>.md; the decision input for `models.default`/`strong`.

The primary metric is the FIRST-attempt judge pass rate (retries would blur the comparison); the yield after
the one allowed retry is reported next to it, because that is what the full run actually pays for.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from pokesage.merge.novelty import content

from . import context, validate


def _ci(p: float, n: int, z: float = 1.96) -> str:
    """Wilson 95% interval: so a 13/15 and a 15/15 are not read as the same, nor 14/16 and 15/16 as different."""
    if not n:
        return "-"
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return f"{max(0.0, (c - s) / d):.0%}-{min(1.0, (c + s) / d):.0%}"


def _pn(pair: list[int]) -> tuple[float, int]:
    return (pair[0] / pair[1], pair[1]) if pair and pair[1] else (0.0, 0)


def report(root: Path, judge: str | None = None) -> Path:
    cfg = context.config()
    pm = next((v for k, v in cfg.items() if k.startswith("pilot_") and isinstance(v, dict)
               and v.get("dir") == root.name), {})
    judge = judge or pm.get("judge")
    gens = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (root / "batches").glob("*.json")}
    models = sorted({b["model"] for b in gens.values() if b["kind"] == "generate"},
                    key=lambda m: (m != pm.get("baseline"), m))
    # attempt-1 rows per model; verdicts per sample id per judge; final states under the primary judge
    rows1: dict[str, list[dict]] = defaultdict(list)
    verdicts: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in (root / "checked").glob("*.jsonl"):
        for row in map(json.loads, f.open(encoding="utf-8")):
            if row.get("attempt", 1) == 1:
                rows1[row["model"]].append(row)
    for f in (root / "judged").glob("*.jsonl"):
        for v in map(json.loads, f.open(encoding="utf-8")):
            verdicts[v["id"]][v.get("judge", "haiku")] = v
    states = validate.slot_states(root, judge)
    ledger = [json.loads(line) for line in (root / "ledger.jsonl").open(encoding="utf-8")] \
        if (root / "ledger.jsonl").exists() else []

    def model_stats(m: str) -> dict:
        rows = rows1.get(m, [])
        clean = [r for r in rows if not r.get("missing") and not r.get("skip") and not r["problems"]]
        judged = [r for r in clean if judge in verdicts.get(r["id"], {})]
        passed = [r for r in judged if verdicts[r["id"]][judge]["verdict"] == "pass"]
        by_tier: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # tier -> [passed, judged]
        for r in judged:
            t = r["complexity"][:2]
            by_tier[t][1] += 1
            by_tier[t][0] += verdicts[r["id"]][judge]["verdict"] == "pass"
        qs = [content(r["question"]) for r in clean if r.get("question")]
        return {"rows": rows, "clean": clean, "judged": judged, "passed": passed, "by_tier": by_tier,
                # the FIRST-attempt plan only: retry batches re-ask slots that are already counted here
                "requested": sum(2 if s["twin"] else 1 for b in gens.values() if b["model"] == m
                                  and b["kind"] == "generate" and b["attempt"] == 1
                                  for j in b["jobs"] for s in j["slots"]),
                "skipped": sum(1 for r in rows if r.get("skip")),
                "missing": sum(1 for r in rows if r.get("missing")),
                "check_fails": [p for r in rows for p in r["problems"] if not r.get("missing")],
                "final_pass": sum(1 for st in states.values() if st["state"] == "pass"
                                  and st["rows"] and st["rows"][0]["model"] == m),
                "refused": sum(1 for r in rows if "safety" in r.get("skip_reason", "")),
                "calls": [c for c in ledger if c["kind"] == "generate" and c["model"] == m],
                # near-duplicate questions inside this model: the diversity a pass rate cannot see
                "dups": sum(1 for i, a in enumerate(qs) for b in qs[i + 1:]
                            if a and b and len(a & b) / len(a | b) >= 0.75)}

    st = {m: model_stats(m) for m in models}
    baseline = pm.get("baseline")
    out = [f"# Model comparison: {root.name} ({datetime.now():%Y-%m-%d %H:%M})\n",
           f"Judge: **{judge}**" + (f", shadow judge: {pm.get('shadow_judge')}" if pm.get("shadow_judge") else "")
           + ". Every model got the same planned samples (a paired comparison). Pass rates are FIRST attempt;"
             " 'after retry' is the yield the full run would keep.\n"]
    out.append("\n## Headline\n")
    out.append("`judge pass` is out of the samples that were written and passed the code checks (what the judge "
               "saw). `yield` is first-attempt passes out of ALL planned samples, so a model whose batches "
               "failed to produce valid output (truncated JSON) is not flattered by the smaller denominator.\n")
    out.append("| model | planned | written | skip | check-fail | judge pass | 95% CI | yield | after retry |"
               " $ gen | s/call | $/100 kept |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        s = st[m]
        p, n = _pn([len(s["passed"]), len(s["judged"])])
        cost = sum(c["cost_usd"] for c in s["calls"])
        secs = [c["secs"] for c in s["calls"]]
        kept100 = f"${cost / s['final_pass'] * 100:.2f}" if s["final_pass"] else "-"
        yld = f"{len(s['passed']) / s['requested']:.0%}" if s["requested"] else "-"
        out.append(f"| {m} | {s['requested']} | {len(s['clean'])} | {s['skipped']} "
                   f"| {len(s['check_fails'])} | {p:.0%} of {n} | {_ci(p, n)} | {yld} | {s['final_pass']} "
                   f"| ${cost:.2f} | {sum(secs) / len(secs) if secs else 0:.0f} | {kept100} |")

    out.append("\n## Judge pass by tier (first attempt)\n")
    out.append("| model | L1 | L2 | L3 | L4 |\n|---|---|---|---|---|")
    mix: Counter = Counter()
    for m in models:
        s = st[m]
        out.append(f"| {m} | " + " | ".join(
            (lambda pn: f"{pn[0]:.0%} of {pn[1]}" if pn[1] else "-")(_pn(s["by_tier"][f"L{i}"]))
            for i in range(1, 5)) + " |")
        for t, (k, n) in s["by_tier"].items():
            mix[t] += k
    if sum(mix.values()):
        out.append("\nPilot tier mix: " + ", ".join(f"{t} {k / sum(mix.values()):.0%}" for t, k in sorted(mix.items()))
                    + " (targets: " + ", ".join(f"{k} {v}" for k, v in (pm.get("targets") or {}).items()) + ").")

    out.append("\n## Why samples failed (first attempt)\n")
    out.append("| model | top code-check rules | top judge reasons |\n|---|---|---|")
    for m in models:
        s = st[m]
        rules = Counter(p.split(":")[0] for p in s["check_fails"])
        reasons = Counter(verdicts[r["id"]][judge]["reason"] for r in s["judged"]
                          if verdicts[r["id"]][judge]["verdict"] == "fail")
        out.append(f"| {m} | " + ", ".join(f"{k} ({v})" for k, v in rules.most_common(3))
                   + " | " + ", ".join(f"{k} ({v})" for k, v in reasons.most_common(3)) + " |")

    out.append("\n## Judge rubric scores (mean over judged samples; the /synth-review criteria)\n")
    crit = ("grounded", "correct_gen", "self_contained", "persona", "tier", "trap", "clean", "useful")
    out.append("| model | " + " | ".join(crit) + " | n |\n|---|" + "---|" * (len(crit) + 1))
    for m in models:
        sc = [verdicts[r["id"]][judge].get("scores") for r in st[m]["judged"]
              if verdicts[r["id"]][judge].get("scores")]
        means = [f"{sum(s[c] for s in sc) / len(sc):.0%}" if sc else "-" for c in crit]
        out.append(f"| {m} | " + " | ".join(means) + f" | {len(sc)} |")

    if baseline in models:
        out.append("\n## Paired against the baseline (slots both had judged on the first attempt)\n")
        out.append("| model | both pass | baseline only | model only | neither | verdict |\n|---|---|---|---|---|---|")
        bj = {r["slot_key"]: verdicts[r["id"]][judge]["verdict"] == "pass" for r in st[baseline]["judged"]}
        for m in models:
            if m == baseline:
                continue
            c: Counter = Counter()
            for r in st[m]["judged"]:
                if r["slot_key"] not in bj:
                    continue
                c[(bj[r["slot_key"]], verdicts[r["id"]][judge]["verdict"] == "pass")] += 1
            note = "even" if c[(True, False)] == c[(False, True)] \
                else f"baseline wins {c[(True, False)]}-{c[(False, True)]}"
            out.append(f"| {m} | {c[(True, True)]} | {c[(True, False)]} | {c[(False, True)]} | {c[(False, False)]} "
                       f"| {note} |")

    shadow = pm.get("shadow_judge")
    if shadow:
        both = [(v[judge], v[shadow]) for v in verdicts.values() if judge in v and shadow in v]
        if both:
            agree = sum(a["verdict"] == b["verdict"] for a, b in both)
            false_pass = sum(a["verdict"] == "fail" and b["verdict"] == "pass" for a, b in both)
            out.append(f"\n## Judge agreement: {judge} vs {shadow}\n\n{agree}/{len(both)} ({agree / len(both):.0%}) "
                       f"agree. {shadow} passed {false_pass} samples {judge} failed "
                       f"({false_pass / len(both):.0%} of the shared samples): the false-pass rate the full run "
                       f"would accept by keeping the cheap judge.")

    out.append("\n## Question diversity\n\n| model | near-duplicate pairs (of written) |\n|---|---|")
    for m in models:
        out.append(f"| {m} | {st[m]['dups']} (of {len(st[m]['clean'])}) |")

    path = root / "reviews" / f"model-compare-{datetime.now():%Y%m%d-%H%M}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
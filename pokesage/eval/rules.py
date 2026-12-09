"""The box plan's decision rules (plan 46 §6), applied by code, never by hand math (memory strict-fakes-before-paid-runs).

    python -m pokesage.eval.rules probe-ids [PROBE_JSONL]                      # the probe's per-system id files
    python -m pokesage.eval.rules baseline RUNS_MAP RUNS_DIR --out FILE.json   # R7: base on dev3 + probe, F27 read

Runs are read from `results.jsonl` (verdict correct / incorrect / ungraded, error). A decision never reads ungraded
rows: it raises instead. An errored row counts as wrong (a job whose output is mostly errors has failed, CLAUDE.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pokesage.eval.stats import bootstrap_ci, mcnemar

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "data/synth/c/final/probe.jsonl"
F27_BAND = 0.80   # base S2 thinking on, Qwen index (R3: <= 77% on pplx, ~80% on Qwen; roadmap F27)


def _order(rows: list[dict]) -> list[dict]:
    """A fixed pseudo-random order by id hash: subsets don't lean on whatever sorts first alphabetically."""
    return sorted(rows, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())


def probe_ids(rows: list[dict]) -> dict[str, list[str]]:
    """Probe subsets per system (plan 46 §6, R7 step 06): S2a all 200; NaiveRAG without the calculation rows (no tools,
    0% for base and FT alike); S0 100 knowledge rows; S2 30 rows (the sanity check); the tripwire's 40 S2a rows."""
    o = _order(rows)
    return {"s2a": [r["id"] for r in o],
            "naive_rag": [r["id"] for r in o if not r.get("calc")],
            "s0": [r["id"] for r in o if r["grader"] == "judge"][:100],
            "s2": [r["id"] for r in o][:30],
            "tripwire": [r["id"] for r in o][:40]}


def load(run_dir: Path) -> list[dict]:
    return [json.loads(x) for x in (run_dir / "results.jsonl").read_text().splitlines() if x.strip()]


def correct(rows: list[dict]) -> list[bool]:
    bad = [r["id"] for r in rows if r.get("verdict") == "ungraded" and not r.get("error")]
    if bad:
        raise ValueError(f"{len(bad)} ungraded rows (first {bad[0]}): grade before deciding")
    return [r.get("verdict") == "correct" and not r.get("error") for r in rows]


def summary(rows: list[dict]) -> dict:
    ok = correct(rows)
    acc = lambda xs: round(sum(xs) / len(xs), 4) if xs else None   # noqa: E731
    out = {"n": len(ok), "acc": acc(ok), "ci": [round(x, 4) for x in bootstrap_ci(ok)],
           "errors": sum(bool(r.get("error")) for r in rows)}
    for g in ("code", "judge"):
        part = [o for o, r in zip(ok, rows) if r.get("grader") == g]
        out[g] = {"n": len(part), "acc": acc(part)}
    return out


def matrix_runs(runs_map: Path, matrix: str) -> dict[str, str]:
    """`sys split think model [extra]` -> run id, for one matrix of a bench.sh runs.map."""
    out = {}
    for line in runs_map.read_text().splitlines():
        key, _, rid = line.partition("\t")
        if key.startswith(matrix + "|"):
            out[key.split("|", 1)[1]] = rid
    return out


def baseline(runs_map: Path, runs_dir: Path, matrix: str = "base-v3") -> dict:
    """R7's report: every base run's accuracy (95% CI, code/judge halves) and the F27 headroom read; plus base S2a's tool
    calls per question on the tripwire's 40 probe rows, which R8's box-side tripwire compares against (plan 48)."""
    runs = matrix_runs(runs_map, matrix)
    res = {k: summary(load(runs_dir / rid)) | {"run": rid} for k, rid in runs.items()}
    s2 = res.get("s2 dev3 on base", {}).get("acc")
    out = {"runs": res, "f27": {"s2_on": s2, "band": F27_BAND, "above_band": s2 is not None and s2 > F27_BAND}}
    s2a = runs.get(f"s2a {_rel(PROBE)} on base")
    ids_file = PROBE.parent / "probe_ids/tripwire.txt"
    if s2a and ids_file.exists():
        ids = set(ids_file.read_text().splitlines()) - {""}
        out["tripwire"] = {"calls_per_q": calls_per_q([r for r in load(runs_dir / s2a) if r["id"] in ids]), "n": len(ids)}
    return out


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


# ---------------------------------------------------------------- R8 rules (plan 46 §6; roadmap §4). Runs are lists of
# result rows; a pair (base, ft) is matched by question id, so both sides are scored on the same questions.
PARAMS = {"mlp": 0, "strip": 1, "all": 2}   # fewer trained parameters first (the E-fork tie-break)


def paired(base: list[dict], ft: list[dict]) -> tuple[list[dict], list[dict]]:
    b = {r["id"]: r for r in base}
    f = {r["id"]: r for r in ft}
    ids = sorted(b.keys() & f.keys())
    if len(ids) < max(len(b), len(f)):
        raise ValueError(f"runs cover different questions ({len(b)} base, {len(f)} ft, {len(ids)} shared)")
    return [b[i] for i in ids], [f[i] for i in ids]


def acc(rows: list[dict]) -> float:
    ok = correct(rows)
    return sum(ok) / len(ok) if ok else 0.0


def calls_per_q(rows: list[dict]) -> float:
    return sum((r.get("meta") or {}).get("tool_calls", 0) for r in rows) / max(len(rows), 1)


def no_search(rows: list[dict]) -> float:
    """Share of questions answered without one search_knowledge call (S2a's habit Phase 2 lost)."""
    hit = lambda r: any(e.get("tool") == "search_knowledge" for e in (r.get("meta") or {}).get("evidence") or [])  # noqa: E731
    return sum(not hit(r) for r in rows) / max(len(rows), 1)


def tolerances(base: dict, arm: dict) -> list[str]:
    """E-fork / E15 tolerances on the probe; base and arm map system -> rows. Empty list = within tolerance."""
    bad = []
    b0, a0 = paired(base["s0"], arm["s0"])
    if round(acc(a0) - acc(b0), 9) < -0.02:   # exactly -2 points is within tolerance (float noise: F83)
        bad.append(f"S0 {100 * (acc(a0) - acc(b0)):+.1f} pts < -2")
    b2, a2 = paired(base["s2a"], arm["s2a"])
    if calls_per_q(a2) < 0.7 * calls_per_q(b2):
        bad.append(f"S2a tool calls/q {calls_per_q(a2):.2f} < 0.7 x base {calls_per_q(b2):.2f}")
    if no_search(a2) > no_search(b2) + 0.05:
        bad.append(f"S2a no-search {100 * no_search(a2):.1f}% > base {100 * no_search(b2):.1f}% + 5")
    return bad


def pooled(base: dict, arm: dict) -> tuple[list[bool], list[bool]]:
    b, a = [], []
    for s in ("naive_rag", "s2a"):
        x, y = paired(base[s], arm[s])
        b, a = b + correct(x), a + correct(y)
    return b, a


TRIP = 0.7   # I4: an arm below 0.7 x base's S2a tool calls per question has stopped searching


def tripwire(base: list[dict], arm: list[dict]) -> bool:
    """Step 65 (I4): True = the arm keeps searching (tool calls/q >= 0.7 x base on the same S2a probe rows)."""
    ids = {r["id"] for r in arm}
    return calls_per_q(arm) >= TRIP * calls_per_q([r for r in base if r["id"] in ids])


def efork(base: dict, arms: dict[str, dict]) -> dict:
    """E-fork: tolerances filter every arm; MLP-only keeps the default only if it passes them, and another passing arm
    displaces it only by winning pooled NaiveRAG + S2a at paired McNemar p < 0.1. Without MLP-only, the passing arm with
    the higher pooled accuracy. Tie-break within 1 point: fewer trained parameters. None passing -> wait (exit 10,
    a manual stop). R8 runs two arms, all and mlp (plan 51 dropped strip); the rule takes any arm names."""
    report = {name: {"failed": tolerances(base, arm), "pooled": acc_of(pooled(base, arm)[1])} for name, arm in arms.items()}
    ok = [n for n in arms if not report[n]["failed"]]
    if not ok:
        return {"winner": None, "wait": True, "arms": report}
    if "mlp" in ok:
        m = pooled(base, arms["mlp"])[1]
        beat = []
        for n in ok:
            if n == "mlp":
                continue
            x = pooled(base, arms[n])[1]
            _, _, p = mcnemar(m, x)
            report[n]["p_vs_mlp"] = p
            if p < 0.1 and sum(x) > sum(m):
                beat.append(n)
        pool = beat or ["mlp"]
    else:
        pool = ok
    winner = pick(pool, {n: report[n]["pooled"] for n in pool})
    return {"winner": winner, "wait": False, "strip": winner == "strip", "arms": report}


def acc_of(ok: list[bool]) -> float:
    return sum(ok) / len(ok) if ok else 0.0


def pick(names: list[str], score: dict[str, float]) -> str:
    """Highest score; within 1 point of it, the fewest trained parameters."""
    top = max(score[n] for n in names)
    return min((n for n in names if score[n] >= top - 0.01), key=lambda n: PARAMS.get(n, 9))


def scan(base: dict, snaps: dict[str, dict]) -> dict:
    """E15: net_gain = mean of the S0, NaiveRAG and S2a deltas (points); passing = every delta >= -2 points plus the
    S2a tolerances; up to 2 by net_gain. None passing -> the top 1 with alert=True (the probe filters, dev decides)."""
    rows = {}
    for name, snap in snaps.items():
        d = {}
        for s in ("s0", "naive_rag", "s2a"):
            b, a = paired(base[s], snap[s])
            d[s] = round(100 * (acc(a) - acc(b)), 9)   # exactly -2 points passes "below -2" (F83)
        bad = tolerances(base, snap) + [f"{s} {v:+.1f} pts" for s, v in d.items() if v < -2]
        rows[name] = {"delta": d, "net_gain": sum(d.values()) / 3, "failed": sorted(set(bad))}
    ranked = sorted(rows, key=lambda n: -rows[n]["net_gain"])
    ok = [n for n in ranked if not rows[n]["failed"]]
    return {"candidates": ok[:2] or ranked[:1], "alert": not ok, "snapshots": rows}


def s2_sanity(base: list[dict], ft: list[dict]) -> dict:
    """S2 thinking on, 30 rows: drop the candidate if it gets more than 5 more rows wrong than base, or if its median
    reasoning is under half base's (a collapse of S2's thinking, F17)."""
    b, f = paired(base, ft)
    med = lambda rows: sorted((r.get("meta") or {}).get("reasoning_tokens", 0) for r in rows)[len(rows) // 2]  # noqa: E731
    drop = sum(correct(b)) - sum(correct(f))
    ok = drop <= 5 and med(f) >= 0.5 * med(b)
    return {"ok": ok, "rows_lost": drop, "median_reasoning": [med(b), med(f)]}


SYSTEMS = ("s0", "naive_rag", "s2a", "s2")


def _slice(rows, grader):
    return [r for r in rows if r.get("grader") == grader]


def pass_rule(base: dict, ft: dict) -> dict:
    """Roadmap §4 on dev (thinking on is the main mode). base / ft: (system, think) -> rows, think in {on, off}. A key
    missing on the ft side (S2 on skipped by futility) is reported as not run. Returns every check with its p-value."""
    checks = []
    def add(name, ok, **kw):
        checks.append({"check": name, "ok": None if ok is None else bool(ok), **kw})   # None = not run (futility)
    have = lambda s, t: (s, t) in ft and (s, t) in base   # noqa: E731
    # 1. S0: a gain on the judge half at p < 0.05
    if have("s0", "on"):
        b, f = paired(_slice(base["s0", "on"], "judge"), _slice(ft["s0", "on"], "judge"))
        fixed, broken, p = mcnemar(correct(b), correct(f))
        add("1 S0 judge gain", fixed > broken and p < 0.05, p=p, delta=100 * (acc(f) - acc(b)))
    # 2. NaiveRAG, S2a, S2: delta >= 0 each; a gain at p < 0.05 on at least two
    gains = 0
    for s in ("naive_rag", "s2a", "s2"):
        if not have(s, "on"):
            add(f"2 {s} delta >= 0", None, note="not run")
            continue
        b, f = paired(base[s, "on"], ft[s, "on"])
        fixed, broken, p = mcnemar(correct(b), correct(f))
        gains += fixed > broken and p < 0.05
        add(f"2 {s} delta >= 0", acc(f) >= acc(b), p=p, delta=100 * (acc(f) - acc(b)))
    add("2 gains at p < 0.05 on >= 2 of 3", gains >= 2, gains=gains)
    # 3. no harm
    for s in SYSTEMS:
        if have(s, "on"):
            b, f = paired(base[s, "on"], ft[s, "on"])
            add(f"3 {s} overall delta >= -2 pts", acc(f) - acc(b) >= -0.02, delta=100 * (acc(f) - acc(b)))
            wrong = lambda rows: [not o and not r.get("abstained") for o, r in zip(correct(rows), rows)]  # noqa: E731
            fixed, broken, p = mcnemar(wrong(b), wrong(f))   # "fixed" here = rows newly answered-and-wrong in ft
            add(f"3 {s} answered-and-wrong not up at p < 0.01", not (fixed > broken and p < 0.01), p=p)
        for t in ("on", "off"):
            for g in ("judge", "code"):
                if not have(s, t):
                    continue
                b, f = paired(_slice(base[s, t], g), _slice(ft[s, t], g))
                if not b:
                    continue
                fixed, broken, p = mcnemar(correct(b), correct(f))
                add(f"3 {s} {g} {t} no loss at p < 0.01", not (broken > fixed and p < 0.01), p=p)
    return {"pass": all(c["ok"] for c in checks if c["ok"] is not None) and all(c["ok"] is not None for c in checks),
            "checks": checks}


def futility(base: dict, ft: dict) -> dict:
    """Wave 1 (S2 thinking on not run yet): fail when the run-so-far already fails rule 1, 2 or 3 of §4. Rule 2's
    'two gains of three' fails only when neither NaiveRAG nor S2a gained (S2 on could still be the second)."""
    r = pass_rule(base, ft)
    known = [c for c in r["checks"] if c["ok"] is not None and not c["check"].startswith("2 gains")]
    gains = next(c["gains"] for c in r["checks"] if c["check"].startswith("2 gains"))
    failed = [c["check"] for c in known if not c["ok"]] + (["2 no gain on NaiveRAG or S2a"] if gains == 0 else [])
    return {"futile": bool(failed), "failed": failed}


# ---------------------------------------------------------------- decisions by file (plan 48 Task 6)
# The box writes out/decisions/NAME.want ({"rule", "matrices", "models": {label: served name}, "split"?}); this applies
# the rule to the runs those matrices hold and writes NAME.json: the rule's report, "settings" (KEY: value lines the box
# appends to settings.env), "wait" (the box stops like a manual step) and "alert" (health.py raises it). Tripwire runs on
# the box (traces only); the others need judge grades, so the Mac answers them (mac_grade.sh).
NOT_READY = 4   # exit code: a run the rule needs isn't copied or graded yet; mac_grade.sh retries at the next poll


GATE5 = 0.04   # R12 #5's bar (plan 55): Phase 2's knowledge must add >= 4 points on S0-on before any merge is run

# R13 (plan 57) best13: the bars, written before the run. (a) MTP leaves outputs unchanged, so R13's FP8+MTP runs are a
# second draw of R12's FP8 runs: pooled only if they agree. (b) FP8 vs BF16, 2 runs a side (R8 LoRA = R12 merged by
# parity), per question: FP8 holds if accuracy d >= -3 points with its 95% CI above -5 (the noise floor), and
# hallucination d <= +3. The rule only recommends: the user picks (wait: true holds the box at 10_best).
BEST13_SYSTEMS = ("s0", "naive_rag", "s2a")
BAR_A, BAR_ACC, BAR_ACC_LO, BAR_HALLUC = 0.05, -0.03, -0.05, 0.03


def halluc(r: dict) -> bool:   # as r10.row_metrics: a committed (not abstained) answer graded fully incorrect
    return not r.get("abstained") and r["verdict"] == "incorrect"


def pooled_delta(a: list[list[dict]], b: list[list[dict]], f) -> dict:
    """Per question, mean of f over the runs in a minus mean over the runs in b; the mean and its 95% CI."""
    by = lambda runs: [{r["id"]: f(r) for r in x} for x in runs]  # noqa: E731
    va, vb = by(a), by(b)
    ids = sorted(set.intersection(*(set(x) for x in va + vb)))
    if len(ids) < max(len(x) for x in va + vb):
        raise ValueError(f"runs cover different questions ({[len(x) for x in va + vb]} rows, {len(ids)} shared)")
    d = [sum(x[i] for x in va) / len(va) - sum(x[i] for x in vb) / len(vb) for i in ids]
    return {"n": len(ids), "d": sum(d) / len(d), "ci": list(bootstrap_ci(d))}


def best13(stack: dict, fp8: dict, merged: dict, r8: dict) -> dict:
    """system -> rows (thinking on) for R13's stack and R12's FP8, R12's merged BF16 and R8's LoRA references."""
    rep, holds = {}, True
    for sys_ in BEST13_SYSTEMS:
        ids = {r["id"] for r in stack[sys_]}   # the references cover all 300; a shorter R13 run (rehearsal) pairs on its own
        fp8, merged, r8 = ({**x, sys_: [r for r in x[sys_] if r["id"] in ids]} for x in (fp8, merged, r8))
        a, b = paired(fp8[sys_], stack[sys_])
        fixed, broken, p = mcnemar(correct(a), correct(b))
        da = acc(b) - acc(a)
        pool = abs(da) <= BAR_A and p > 0.05
        fp = [stack[sys_]] + ([fp8[sys_]] if pool else [])
        bf = [r8[sys_], merged[sys_]]
        da_ = pooled_delta(fp, bf, lambda r: float(correct([r])[0]))   # correct() raises on an ungraded row
        dh = pooled_delta(fp, bf, lambda r: float(halluc(r)))
        good = da_["d"] >= BAR_ACC and da_["ci"][0] >= BAR_ACC_LO and dh["d"] <= BAR_HALLUC
        holds &= good
        rep[sys_] = {"bar_a": {"r12_fp8": acc(a), "r13": acc(b), "delta": da, "fixed": fixed, "broken": broken, "p": p,
                               "pooled": pool},
                     "fp8_runs": len(fp), "acc_d": da_, "halluc_d": dh, "holds": good}
    return {"best13": rep, "fp8_holds": holds}


def keyed(runs_map: Path, matrices: list[str]) -> dict[str, str]:
    """`sys split think model [extra]` -> run id for the keys of these matrices (any TAG: `matrix/TAG|...`)."""
    out = {}
    for line in runs_map.read_text().splitlines():
        key, _, rid = line.partition("\t")
        m, _, k = key.partition("|")
        if m.split("/")[0] in matrices:
            out[k] = rid
    return out


def rows_by(keys: dict[str, str], runs_dir: Path, model: str, split: str) -> dict[tuple[str, str], list[dict]]:
    """(system, think) -> rows of one model's runs on one split."""
    out = {}
    for k, rid in keys.items():
        s, sp, t, m = k.split()[:4]
        if m == model and sp == split:
            out[s, t] = load(runs_dir / rid)
    return out


def decide(want: dict, runs_map: Path, runs_dir: Path, base_file: Path) -> dict:
    rule, models = want["rule"], want["models"]
    keys = keyed(runs_map, want["matrices"])
    split = want.get("split", _rel(PROBE))
    base_doc = json.loads(base_file.read_text())
    base_keys = keys if want.get("base") == "matrix" else {k: v["run"] for k, v in base_doc["runs"].items()}
    on = lambda d: {s: r for (s, t), r in d.items() if t == "on"}   # noqa: E731
    ft = {label: rows_by(keys, runs_dir, m, split) for label, m in models.items()}
    if rule == "tripwire":   # box side: base S2a calls/q on the same 40 rows, from baseline.json
        ref = base_doc["tripwire"]["calls_per_q"]
        got = {a: calls_per_q(d["s2a", "on"]) for a, d in ft.items()}
        keep = [a for a in models if got[a] >= TRIP * ref]
        dropped = [a for a in models if a not in keep]
        return {"calls_per_q": got, "base": ref, "keep": keep, "wait": not keep, "settings": {"ARMS": " ".join(keep)},
                **({"alert": f"tripwire dropped {', '.join(dropped)} (< {TRIP} x base {ref:.2f} calls/q: {got})"} if dropped else {})}
    if rule == "gate5":   # R12 #5 (plan 55): Phase 2's MLP half vs R8's 325a16 on eval v3 S0-on, paired by question
        got = ft["p2mlp"]["s0", "on"]
        ids = {r["id"] for r in got}
        ref = [r for r in rows_by(keyed(runs_map, ["v3-dev-w1"]), runs_dir, "ft-all325a16", "dev3")["s0", "on"]
               if r["id"] in ids]   # R8's run covers all 300; a shorter R12 run (rehearsal) pairs on its own ids
        r8, p2 = paired(ref, got)
        d = acc(p2) - acc(r8)
        return {"gate5": {"p2mlp_acc": acc(p2), "r8_acc": acc(r8), "delta": d, "n": len(r8), "bar": GATE5},
                "settings": {"TIES": "on" if d >= GATE5 else "off"}}
    if rule == "best13":   # R13 (plan 57): R12's references sit in the same folder's 12 / 8 runs maps
        ref = lambda name, mx, model: {s: r for (s, t), r in rows_by(keyed(runs_map.parent / name, mx), runs_dir,  # noqa: E731
                                                                      model, split).items() if t == "on"}
        stack = models["stack"]
        r = best13({s: r for (s, t), r in ft["stack"].items() if t == "on"}, ref("12.runs.map", ["r12-q"], "ft-fp8"),
                   ref("12.runs.map", ["r12-q"], "ft-merged"), ref("8.runs.map", ["v3-dev-w1"], "ft-all325a16"))
        return r | {"recommend": stack.removeprefix("ft-") if r["fp8_holds"] else "bf16mtp", "wait": True}
    base = rows_by(base_keys, runs_dir, "base", split)
    if rule == "efork":
        r = efork(on(base), {a: on(d) for a, d in ft.items()})
        return r | {"settings": {"WINNER": r["winner"]}} if r["winner"] else r
    if rule in ("scan1", "scan"):
        r = scan(on(base), {a: on(d) for a, d in ft.items()})
        none_ok = r.pop("alert")   # a bool; the decision file's "alert" is a message string (F83)
        net = {a: r["snapshots"][a]["net_gain"] for a in models}
        if rule == "scan1":   # the better of 325 / 390 gets the alpha copies; 260 is probed only if 195 beat 325
            best = max(("325", "390"), key=lambda a: net[a])
            return r | {"settings": {"SCAN_BEST": models[best], "SCAN_260": int(net["195"] > net["325"])},
                        **({"alert": f"E15 scan1: no snapshot passed the filter; alpha copies of {models[best]}"} if none_ok else {})}
        fin = " ".join(models[a] for a in r["candidates"])
        return r | {"settings": {"FINALISTS": fin},
                    **({"alert": f"E15: no snapshot passed; carrying the top one ({fin})"} if none_ok else {})}
    if rule == "sanity":
        r = {a: s2_sanity(base["s2", "on"], d["s2", "on"]) for a, d in ft.items()}
        keep = [models[a] for a in models if r[a]["ok"]]
        return {"sanity": r, "wait": not keep, "settings": {"CANDIDATES": " ".join(keep)}}
    if rule == "futility":   # all futile -> the best by mean thinking-on delta still runs S2 on (plan 46 §6)
        r = {a: futility(base, d) for a, d in ft.items()}
        keep = [a for a in models if not r[a]["futile"]]
        if not keep:
            delta = {a: sum(acc(paired(base[k], d[k])[1]) - acc(paired(base[k], d[k])[0]) for k in d if k[1] == "on")
                     for a, d in ft.items()}
            keep = [max(delta, key=delta.get)]
        return {"futility": r, "settings": {"SURVIVORS": " ".join(models[a] for a in keep)}}
    if rule == "pass":
        return {"pass": {a: pass_rule(base, d) for a, d in ft.items()}}
    raise SystemExit(f"unknown rule {rule}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe-ids")
    p.add_argument("probe", nargs="?", type=Path, default=PROBE)
    b = sub.add_parser("baseline")
    b.add_argument("runs_map", type=Path)
    b.add_argument("runs_dir", type=Path)
    b.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("decide")
    d.add_argument("want", type=Path)
    d.add_argument("runs_map", type=Path)
    d.add_argument("runs_dir", type=Path)
    d.add_argument("--base", type=Path, default=ROOT / "data/eval/v3/baseline.json")
    d.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        try:
            rep = decide(json.loads(a.want.read_text()), a.runs_map, a.runs_dir, a.base)
        except (ValueError, FileNotFoundError, KeyError) as e:   # ungraded rows, a run not copied yet, a missing run
            raise SystemExit(print(f"not ready: {type(e).__name__}: {e}") or NOT_READY)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rep, indent=1))
        tmp.replace(a.out)   # the box polls for this file: never a half-written one
        print(f"{a.want.stem}: settings {rep.get('settings', {})}{' WAIT' if rep.get('wait') else ''}"
              f"{' ALERT ' + rep['alert'] if rep.get('alert') else ''}")
        return
    if a.cmd == "probe-ids":
        d = a.probe.parent / "probe_ids"
        d.mkdir(exist_ok=True)
        for name, ids in probe_ids([json.loads(x) for x in a.probe.read_text().splitlines() if x.strip()]).items():
            (d / f"{name}.txt").write_text("\n".join(ids) + "\n")
        print(f"wrote {d}")
    else:
        rep = baseline(a.runs_map, a.runs_dir)
        a.out.write_text(json.dumps(rep, indent=1))
        for k, v in rep["runs"].items():
            print(f"{k:28} {v['acc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] n={v['n']} errors={v['errors']}")
        print(f"F27: base S2 on {rep['f27']['s2_on']} vs band {F27_BAND}: {'ABOVE' if rep['f27']['above_band'] else 'in band'}")


if __name__ == "__main__":
    main()

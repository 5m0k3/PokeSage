"""pokesage/eval/rules.py: the box plan's written decision rules (plan 46 §6), on synthetic graded runs."""
import json

import pytest

from pokesage.eval import rules


def probe_rows(n_judge=150, n_code=30, n_calc=20):
    rows = [{"id": f"j{i}", "grader": "judge", "calc": False} for i in range(n_judge)]
    rows += [{"id": f"c{i}", "grader": "code", "calc": False} for i in range(n_code)]
    return rows + [{"id": f"k{i}", "grader": "code", "calc": True} for i in range(n_calc)]


def test_probe_ids_follow_the_box_plan():
    ids = rules.probe_ids(probe_rows())
    assert len(ids["s2a"]) == 200 and len(ids["naive_rag"]) == 180 and len(ids["s0"]) == 100 and len(ids["s2"]) == 30
    assert not any(i.startswith("k") for i in ids["naive_rag"])              # no calculation rows: 0% without tools
    assert all(i.startswith("j") for i in ids["s0"])                          # knowledge (judge) rows only
    assert len(ids["tripwire"]) == 40 and set(ids["tripwire"]) <= set(ids["s2a"])
    assert ids == rules.probe_ids(list(reversed(probe_rows())))               # file order never changes the pick


def write_run(root, rid, verdicts, graders=None):
    d = root / rid
    d.mkdir(parents=True)
    graders = graders or ["judge"] * len(verdicts)
    d.joinpath("results.jsonl").write_text("".join(
        json.dumps({"id": f"q{i}", "verdict": v, "grader": g, "error": "boom" if v == "error" else None}) + "\n"
        for i, (v, g) in enumerate(zip(verdicts, graders))))
    return d


def test_baseline_reports_each_run_and_flags_s2_headroom(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "A", ["correct"] * 85 + ["incorrect"] * 15, ["code"] * 40 + ["judge"] * 60)
    write_run(runs, "B", ["correct"] * 7 + ["incorrect"] * 2 + ["error"])
    m = tmp_path / "runs.map"
    m.write_text("base-v3|s2 dev3 on base\tA\nbase-v3|s0 dev3 off base\tB\nsmoke|s2 dev3 on base --limit 2\tZ\n")
    b = rules.baseline(m, runs)
    s2 = b["runs"]["s2 dev3 on base"]
    assert s2["n"] == 100 and s2["acc"] == 0.85 and s2["code"]["n"] == 40 and s2["judge"]["n"] == 60
    assert s2["ci"][0] < 0.85 < s2["ci"][1] and b["runs"]["s0 dev3 off base"]["acc"] == 0.7   # an errored row is wrong
    assert b["f27"] == {"s2_on": 0.85, "band": 0.80, "above_band": True} and "smoke" not in json.dumps(b)


def test_baseline_refuses_ungraded_rows(tmp_path):
    write_run(tmp_path / "runs", "A", ["correct", "ungraded"])
    (tmp_path / "runs.map").write_text("base-v3|s2 dev3 on base\tA\n")
    with pytest.raises(ValueError, match="ungraded"):
        rules.baseline(tmp_path / "runs.map", tmp_path / "runs")


# ---------------------------------------------------------------- R8 rules (plan 46 §6, roadmap §4)
def rows(correct_flags, calls=2, search=True, grader="judge", reasoning=1000, abstained=False, prefix="q"):
    ev = [{"tool": "search_knowledge"}] if search else [{"tool": "get_pokemon"}]
    return [{"id": f"{prefix}{i}", "verdict": "correct" if c else "incorrect", "grader": grader, "error": None,
             "abstained": abstained, "meta": {"tool_calls": calls, "evidence": ev, "reasoning_tokens": reasoning}}
            for i, c in enumerate(correct_flags)]


def probe(acc_nr=0.6, acc_s2a=0.6, acc_s0=0.3, calls=2, search=True, n=200):
    k = lambda a: [i < a * n for i in range(n)]   # noqa: E731
    return {"naive_rag": rows(k(acc_nr)), "s2a": rows(k(acc_s2a), calls=calls, search=search), "s0": rows(k(acc_s0))}


def test_tripwire_compares_tool_calls_on_the_same_rows():
    base = rows([True] * 40, calls=3)
    assert rules.tripwire(base, rows([True] * 40, calls=2.2)) and not rules.tripwire(base, rows([True] * 40, calls=2.0))


def test_efork_mlp_keeps_the_default_unless_beaten_at_p_01():
    base = probe()
    out = rules.efork(base, {"mlp": probe(0.62, 0.62), "all": probe(0.625, 0.625), "strip": probe(0.62, 0.62)})
    assert out["winner"] == "mlp" and not out["wait"]                     # 2 discordant rows: p 0.5, not significant
    out = rules.efork(base, {"mlp": probe(0.6, 0.6), "all": probe(0.75, 0.75), "strip": probe(0.745, 0.745)})
    assert out["winner"] == "strip" and out["strip"]                      # both beat mlp; within 1 pt -> fewer params


def test_efork_tolerances_filter_mlp_too_and_none_passing_waits():
    base = probe()
    out = rules.efork(base, {"mlp": probe(calls=1.0), "all": probe(0.62, 0.62)})   # mlp stopped searching
    assert out["winner"] == "all" and out["arms"]["mlp"]["failed"]
    out = rules.efork(base, {"mlp": probe(acc_s0=0.2), "all": probe(search=False)})
    assert out["winner"] is None and out["wait"]


def test_scan_ranks_by_net_gain_and_falls_back_to_the_top_one_with_an_alert():
    base = probe()
    out = rules.scan(base, {"195": probe(0.62, 0.62), "325": probe(0.66, 0.66), "390": probe(0.64, 0.64, acc_s0=0.2)})
    assert out["candidates"] == ["325", "195"] and not out["alert"]       # 390 lost 10 points of S0
    out = rules.scan(base, {"325": probe(acc_s0=0.2), "390": probe(0.7, 0.7, acc_s0=0.25)})
    assert out["candidates"] == ["390"] and out["alert"]


def test_scan_exactly_minus_2_points_is_not_below_minus_2():
    """F83: 100 * (0.58 - 0.6) is -2.0000000000000018 in floats; the rule says "below -2"."""
    out = rules.scan(probe(), {"195": probe(acc_s2a=0.58)})
    assert out["snapshots"]["195"]["failed"] == [] and not out["alert"]


def test_s2_sanity_drops_a_collapse():
    base = rows([True] * 20 + [False] * 10, reasoning=4000)
    assert rules.s2_sanity(base, rows([True] * 16 + [False] * 14, reasoning=3000))["ok"]
    assert not rules.s2_sanity(base, rows([True] * 14 + [False] * 16, reasoning=3000))["ok"]   # 6 rows lost
    assert not rules.s2_sanity(base, rows([True] * 20 + [False] * 10, reasoning=1500))["ok"]   # thinking collapsed


def dev(acc=0.6, s0=0.3, n=300, code=120, off=None):
    k = lambda a, m: [i < a * m for i in range(m)]   # noqa: E731
    def one(a):
        return rows(k(a, code), grader="code", prefix="c") + rows(k(a, n - code), grader="judge", prefix="j")
    out = {}
    for t in ("on", "off"):
        a = acc if t == "on" or off is None else off
        out.update({("s0", t): one(s0), ("naive_rag", t): one(a), ("s2a", t): one(a), ("s2", t): one(a)})
    return out


def test_pass_rule_passes_a_clear_winner_and_fails_one_harmed_slice():
    base = dev()
    assert rules.pass_rule(base, dev(acc=0.7, s0=0.42))["pass"]
    hurt = dev(acc=0.7, s0=0.42)
    hurt["s2a", "off"] = dev(acc=0.7, s0=0.42, off=0.3)["s2a", "off"]   # thinking-off S2a loses at p < 0.01
    r = rules.pass_rule(base, hurt)
    assert not r["pass"] and any(not c["ok"] and "s2a" in c["check"] and "off" in c["check"] for c in r["checks"])


def test_pass_rule_s0_counts_only_the_judge_half():
    base, ft = dev(), dev(acc=0.7)
    ft["s0", "on"] = [dict(r, verdict="correct") if r["grader"] == "code" else r for r in base["s0", "on"]]
    r = rules.pass_rule(base, ft)
    assert not next(c for c in r["checks"] if c["check"] == "1 S0 judge gain")["ok"]


def test_futility_keeps_a_candidate_whose_s2_on_could_still_win():
    base, ft = dev(), dev(acc=0.7, s0=0.42)
    del ft["s2", "on"]
    assert not rules.futility(base, ft)["futile"]
    weak = dev(acc=0.6, s0=0.42)
    del weak["s2", "on"]
    assert rules.futility(base, weak)["failed"] == ["2 no gain on NaiveRAG or S2a"]


# ---------------------------------------------------------------- decisions by file (plan 48 Task 6)
P = "data/synth/c/final/probe.jsonl"
I = "data/synth/c/final/probe_ids"


def lay_out(tmp, runs: dict[str, list[dict]], base: dict[str, list[dict]], tripwire=None):
    """runs.map + run dirs for `matrix|key` -> rows, and baseline.json for base key -> rows."""
    lines, n = [], 0
    for key, rs in [*runs.items(), *((f"base-v3|{k}", v) for k, v in base.items())]:
        n += 1
        (tmp / "runs" / f"R{n}").mkdir(parents=True)
        (tmp / "runs" / f"R{n}" / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        lines.append(f"{key}\tR{n}")
    (tmp / "runs.map").write_text("\n".join(lines) + "\n")
    bl = {"runs": {k.split("|", 1)[1]: {"run": rid} for k, rid in (l.split("\t") for l in lines) if k.startswith("base-v3|")}}
    if tripwire is not None:
        bl["tripwire"] = {"calls_per_q": tripwire, "n": 40}
    (tmp / "baseline.json").write_text(json.dumps(bl))


def probe_keys(model, p):
    return {f"probe|s2a {P} on {model}": p["s2a"], f"probe|naive_rag {P} on {model} --ids {I}/naive_rag.txt": p["naive_rag"],
            f"probe|s0 {P} on {model} --ids {I}/s0.txt": p["s0"]}


def decide(tmp, want):
    (tmp / "want.json").write_text(json.dumps(want))
    try:
        rules.main(["decide", str(tmp / "want.json"), str(tmp / "runs.map"), str(tmp / "runs"), "--base",
                    str(tmp / "baseline.json"), "--out", str(tmp / "out.json")])
    except SystemExit as e:
        return e.code
    return json.loads((tmp / "out.json").read_text())


def test_decide_efork_by_file_matches_the_library(tmp_path):
    base, arms = probe(), {"mlp": probe(0.6, 0.6), "all": probe(0.75, 0.75)}
    lay_out(tmp_path, {**probe_keys("ft-mlp195", arms["mlp"]), **probe_keys("ft-all195", arms["all"])},
            {k.split("|", 1)[1].replace("ft-x", "base"): v for k, v in probe_keys("ft-x", base).items()})
    out = decide(tmp_path, {"rule": "efork", "matrices": ["probe"], "models": {"mlp": "ft-mlp195", "all": "ft-all195"}})
    assert out["winner"] == rules.efork(base, arms)["winner"] == "all" and out["settings"] == {"WINNER": "all"}


def test_decide_not_ready_while_a_run_is_ungraded(tmp_path):
    arm = probe()
    arm["s0"][0]["verdict"] = "ungraded"
    base = probe()
    lay_out(tmp_path, probe_keys("ft-mlp195", arm), {k.split("|", 1)[1].replace("ft-x", "base"): v for k, v in probe_keys("ft-x", base).items()})
    assert decide(tmp_path, {"rule": "efork", "matrices": ["probe"], "models": {"mlp": "ft-mlp195"}}) == rules.NOT_READY


def test_decide_tripwire_drops_an_arm_with_an_alert_and_waits_when_both_trip(tmp_path):
    t = lambda m: f"tripwire|s2a {P} on {m} --ids {I}/tripwire.txt"   # noqa: E731
    lay_out(tmp_path, {t("ft-all65"): rows([True] * 40, calls=1.0), t("ft-mlp65"): rows([True] * 40, calls=2.0)}, {}, tripwire=2.45)
    want = {"rule": "tripwire", "matrices": ["tripwire"], "models": {"all": "ft-all65", "mlp": "ft-mlp65"}}
    out = decide(tmp_path, want)
    assert out["keep"] == ["mlp"] and out["settings"] == {"ARMS": "mlp"} and "all" in out["alert"] and not out["wait"]
    lay_out(tmp_path / "b", {t("ft-all65"): rows([True] * 40, calls=1.0), t("ft-mlp65"): rows([True] * 40, calls=1.0)}, {}, tripwire=2.45)
    assert decide(tmp_path / "b", want)["wait"]


def test_decide_futility_keeps_the_best_when_all_are_futile(tmp_path):
    b, weak, weaker = dev(), dev(acc=0.6, s0=0.2), dev(acc=0.55, s0=0.2)
    keys = lambda m, d: {f"v3-dev-w1|{s} dev3 {t} {m}": r for (s, t), r in d.items() if (s, t) != ("s2", "on")}  # noqa: E731
    lay_out(tmp_path, {**keys("ft-a", weak), **keys("ft-b", weaker)}, {f"{s} dev3 {t} base": r for (s, t), r in b.items()})
    out = decide(tmp_path, {"rule": "futility", "matrices": ["v3-dev-w1"], "split": "dev3", "models": {"ft-a": "ft-a", "ft-b": "ft-b"}})
    assert all(f["futile"] for f in out["futility"].values()) and out["settings"] == {"SURVIVORS": "ft-a"}


def test_decide_scan1_with_no_snapshot_passing_writes_a_message_alert(tmp_path):
    """F83: scan1 leaked scan()'s bool "alert" into main()'s print (TypeError) and left the box waiting."""
    snaps = {"195": probe(calls=1.0), "325": probe(0.62, 0.62, calls=1.0), "390": probe(calls=1.0)}   # all stopped searching
    lay_out(tmp_path, {k: v for s, p in snaps.items() for k, v in probe_keys(f"ft-all{s}", p).items()},
            {k.split("|", 1)[1].replace("ft-x", "base"): v for k, v in probe_keys("ft-x", probe()).items()})
    out = decide(tmp_path, {"rule": "scan1", "matrices": ["probe"], "models": {s: f"ft-all{s}" for s in snaps}})
    assert out["settings"] == {"SCAN_BEST": "ft-all325", "SCAN_260": 0} and "ft-all325" in out["alert"]


def test_gate5_pairs_on_the_r12_runs_ids_and_needs_4_points(tmp_path):
    """R12 #5 (plan 55): ft-p2mlp16 vs R8's 325a16 on S0-on; R8's run covers more questions (the rehearsal's R12 run
    is 2 rows), so the rule pairs on the R12 run's ids; >= +4 points turns the TIES arm on."""
    runs = tmp_path / "runs"
    write_run(runs, "R8", ["incorrect"] * 50 + ["correct"] * 50)               # q0..q99
    write_run(runs, "P2", ["correct"] * 5 + ["incorrect"] * 5)                 # q0..q9: 5/10 vs R8's 0/10
    (tmp_path / "map").write_text("v3-dev-w1|s0 dev3 on ft-all325a16\tR8\nr12-gate5|s0 dev3 on ft-p2mlp16\tP2\n")
    (tmp_path / "base.json").write_text('{"runs": {}}')
    want = {"rule": "gate5", "matrices": ["r12-gate5"], "models": {"p2mlp": "ft-p2mlp16"}, "split": "dev3"}
    r = rules.decide(want, tmp_path / "map", runs, tmp_path / "base.json")
    assert r["settings"] == {"TIES": "on"} and r["gate5"]["n"] == 10 and r["gate5"]["delta"] == 0.5
    write_run(runs, "P2b", ["incorrect"] * 10)
    (tmp_path / "map").write_text("v3-dev-w1|s0 dev3 on ft-all325a16\tR8\nr12-gate5|s0 dev3 on ft-p2mlp16\tP2b\n")
    assert rules.decide(want, tmp_path / "map", runs, tmp_path / "base.json")["settings"] == {"TIES": "off"}


def best13_layout(tmp_path, r13, r12fp8, merged, r8):
    """R13's best13 inputs: each arg is a verdict list used for all three systems (S0 / RAG / S2a, thinking on)."""
    runs, sy = tmp_path / "runs", rules.BEST13_SYSTEMS
    for tag, v in (("R13", r13), ("F8", r12fp8), ("MG", merged), ("R8", r8)):
        for s in sy:
            write_run(runs, f"{tag}-{s}", v)
    (tmp_path / "13.runs.map").write_text("".join(f"r13-on3|{s} dev3 on ft-fp8mtp\tR13-{s}\n" for s in sy))
    (tmp_path / "12.runs.map").write_text("".join(f"r12-q|{s} dev3 on ft-fp8\tF8-{s}\nr12-q|{s} dev3 on ft-merged\tMG-{s}\n"
                                                  for s in sy))
    (tmp_path / "8.runs.map").write_text("".join(f"v3-dev-w1|{s} dev3 on ft-all325a16\tR8-{s}\n" for s in sy))
    (tmp_path / "base.json").write_text('{"runs": {}}')
    want = {"rule": "best13", "matrices": ["r13-on3"], "models": {"stack": "ft-fp8mtp"}, "split": "dev3"}
    return lambda: rules.decide(want, tmp_path / "13.runs.map", runs, tmp_path / "base.json")


def test_best13_pools_fp8_runs_vs_pooled_bf16_and_only_recommends(tmp_path):
    """R13 (plan 57): R13 FP8+MTP agrees with R12 FP8 (bar a) -> pooled 2 vs 2 against R8 LoRA + R12 merged; equal
    accuracy -> FP8 holds, the stack is recommended, and no BEST is set: the user picks (wait holds the box)."""
    v = ["correct"] * 80 + ["incorrect"] * 20
    r = best13_layout(tmp_path, v, v, v, v)()
    assert r["recommend"] == "fp8mtp" and r["wait"] is True and "settings" not in r and r["fp8_holds"]
    s0 = r["best13"]["s0"]
    assert s0["bar_a"]["pooled"] and s0["fp8_runs"] == 2 and s0["acc_d"]["d"] == 0 and s0["acc_d"]["n"] == 100


def test_best13_does_not_pool_when_mtp_changed_outputs_and_recommends_bf16(tmp_path):
    """Bar a fails (R13 20 points below R12 FP8: MTP changed outputs, a bug) -> R13 alone vs pooled BF16; -20 -> bf16mtp."""
    good, bad = ["correct"] * 80 + ["incorrect"] * 20, ["correct"] * 60 + ["incorrect"] * 40
    r = best13_layout(tmp_path, bad, good, good, good)()
    s0 = r["best13"]["s0"]
    assert not s0["bar_a"]["pooled"] and s0["fp8_runs"] == 1 and abs(s0["acc_d"]["d"] + 0.2) < 1e-9
    assert r["recommend"] == "bf16mtp" and not r["fp8_holds"]


def test_best13_hallucination_bar_alone_can_fail_fp8(tmp_path):
    """Same accuracy, but FP8's misses are committed answers where BF16 abstained: hallucination +20 > +3 -> bf16mtp."""
    v = ["correct"] * 80 + ["incorrect"] * 20
    lay = best13_layout(tmp_path, v, v, v, v)
    for p in (tmp_path / "runs").glob("[MR][G8]-*/results.jsonl"):   # R12 merged and R8: the misses abstain
        p.write_text("".join(json.dumps({**r, "abstained": r["verdict"] == "incorrect"}) + "\n"
                             for r in map(json.loads, p.read_text().splitlines())))
    r = lay()
    assert r["best13"]["s0"]["acc_d"]["d"] == 0 and abs(r["best13"]["s0"]["halluc_d"]["d"] - 0.2) < 1e-9
    assert r["recommend"] == "bf16mtp"


def test_best13_raises_on_ungraded_rows(tmp_path):
    v = ["correct"] * 9 + ["ungraded"]
    with pytest.raises(ValueError, match="ungraded"):
        best13_layout(tmp_path, v, ["correct"] * 10, ["correct"] * 10, ["correct"] * 10)()

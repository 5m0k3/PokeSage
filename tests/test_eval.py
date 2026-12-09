"""M2 eval harness (roadmap 6): gold for table facts, data loading, graders, judge, run and report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pokesage.kb import duck

ROOT = Path(__file__).resolve().parents[1]
needs_db = pytest.mark.skipif(not duck.DB.exists(), reason="no DuckDB store")
needs_eval = pytest.mark.skipif(not (ROOT / "data/eval/dev.jsonl").exists(), reason="no eval set")


# ---------------------------------------------------------------- Task 1: table-fact gold, data, slice
@needs_db
@needs_eval
def test_table_fact_gold_values():
    sys.path.insert(0, str(ROOT / "scripts"))
    import fill_tool_gold as F
    from pokesage.eval import data
    from pokesage.tools.registry import all_tools
    T = all_tools()
    rows = {r["id"]: r for r in data.rows("dev")}
    want = {"stats/Espurr": [62, 48, 54, 63, 60, 68], "types/Lanturn": ["Water", "Electric"],
            "abilities/Shiftry": ["Chlorophyll", "Early Bird"], "species/Nihilego": [45], "moves/Teatime": [10],
            "evolution/East Shellos": ["East Gastrodon", 30], "abilities/Monferno": ["Blaze"],
            "stats/Necrozma (Dawn-Wings Forme)": [97, 113, 109, 157, 127, 77]}
    for key, values in want.items():
        name, args, gold = F.run(rows[f"skills/skill_table_fact/{key}"], T)
        assert gold["values"] == values, key


@needs_eval
def test_data_loaders_and_copy_share():
    from pokesage.eval import data
    dev = data.rows("dev")
    assert len(dev) == 384 and all("id" in r for r in dev)
    assert "skills/skill_turn_order/Pawmot/Crunch/Sableye/Skill Swap/Sableye is paralyzed" in data.errata()
    row = {"question": "At what level does Abra evolve into Kadabra", "evidence": "Abra evolves at level 16"}
    from pokesage.retrieval.sparse import tokenize
    q, e = set(tokenize(row["question"])), set(tokenize(row["evidence"]))
    assert 0 < data.copy_share(row) == len(q & e) / len(q) < 1
    assert data.copy_share({"question": "", "evidence": "x"}) == 0.0


@needs_eval
def test_abstention_slice_is_fixed_and_refuses_overwrite(tmp_path):
    from pokesage.eval import data
    out = tmp_path / "slice.jsonl"
    ids = data.make_abstention_slice(out)
    assert len(ids) == 30 and len(set(ids)) == 30
    held = {r["id"] for r in data.rows("dev") if r["stratum"] == "held_out"}
    assert set(ids) <= held
    assert data.make_abstention_slice(tmp_path / "again.jsonl") == ids   # seeded: the same 30
    with pytest.raises(FileExistsError):
        data.make_abstention_slice(out)


# ---------------------------------------------------------------- Task 2: graders
def ans(text: str, value=None, kind: str = "answer"):
    from pokesage.agents.contract import Answer
    return Answer(answer_type=kind, answer=text, value=value, confidence="high")


def g(row, a, gold=None, erratum=None, mode="benchmark"):
    from pokesage.eval.graders import grade
    return grade(row, a, gold, erratum, mode)


LEGAL = {"id": "x", "stratum": "skill_legality", "gold": {"legal": True, "methods": ["Level up 36", "Machine"]}}


def test_legality_strict_needs_a_method_lenient_does_not():
    r = g(LEGAL, ans("Yes, it can learn it."))
    assert (r.strict, r.lenient) == (False, True)
    assert g(LEGAL, ans("Yes - by TM.")).strict
    assert g(LEGAL, ans("Yes, at Lv. 36.")).strict
    assert not g(LEGAL, ans("No.", value="no")).lenient
    no = {"id": "y", "stratum": "skill_legality", "gold": {"legal": False}}
    assert g(no, ans("It cannot learn it.", value="no")).strict


def test_abstain_and_clarify_on_code_rows():
    assert not g(LEGAL, ans("I don't know.", kind="abstain")).lenient
    clar = {"id": "c", "stratum": "skill_clarify", "gold": {"runs": [[[2, 3, 4, 5], "Normal"], [[6, 7, 8, 9], "Normal/Fairy"]]}}
    assert not g(clar, ans("Which game?", kind="clarify")).strict
    assert g(clar, ans("Which game?", kind="clarify"), mode="chat").strict


def test_clarify_needs_every_run():
    clar = {"id": "c", "stratum": "skill_clarify", "gold": {"runs": [[[2, 3, 4, 5], "Normal"], [[6, 7, 8, 9], "Normal/Fairy"]]}}
    assert g(clar, ans("Gen 2–5: Normal; Gen 6–9: Normal/Fairy.")).strict
    assert g(clar, ans("It was Normal in Generations II-V and became Normal/Fairy from Gen 6 onward.")).strict
    assert not g(clar, ans("Igglybuff is Normal/Fairy.")).strict           # one run missing
    power = {"id": "p", "stratum": "skill_clarify", "gold": {"runs": [[[5], "50"], [[6, 7, 8, 9], "65"]]}}
    assert g(power, ans("Gen 5: 50 power; Gen 6 onward: 65.")).strict


def test_multi_hop_shapes():
    evo = {"id": "skills/skill_multi_hop/evo-speed/Abra", "stratum": "skill_multi_hop", "gold": {"value": 105, "via": "Kadabra"}}
    assert g(evo, ans("Kadabra, base Speed 105.", value=105)).strict
    assert not g(evo, ans("Kadabra, base Speed 90.", value=90)).strict
    fast = {"id": "skills/skill_multi_hop/faster/Swanna/Delphox", "stratum": "skill_multi_hop", "gold": {"answer": "Delphox"}}
    assert g(fast, ans("Delphox is faster: 104 vs Swanna's 98.")).strict
    assert not g(fast, ans("Swanna is faster than Delphox.")).strict
    mult = {"id": "m", "stratum": "skill_multi_hop", "gold": {"multiplier": 0.0}}
    assert g(mult, ans("It has no effect: Ghost is immune.")).strict
    assert g({**mult, "gold": {"multiplier": 0.5}}, ans("Not very effective (0.5x).")).strict
    # vulgar fractions (S2 v3, 2026-11-20: "½×" in `value` was graded wrong)
    assert g({**mult, "gold": {"multiplier": 0.5}}, ans("Psychic against Psychic is ½× effectiveness.", value="½×")).strict
    assert g({**mult, "gold": {"multiplier": 0.25}}, ans("Only ¼× damage.")).strict
    assert not g({**mult, "gold": {"multiplier": 2.0}}, ans("It is ½× effective.", value="½×")).strict


def test_walkthrough_names():
    w = {"id": "w", "stratum": "skill_walkthrough_next", "gold": {"next": "Celadon City"}}
    assert g(w, ans("Head to celadon city next.")).strict
    assert g(w, ans("Next is Celadon.")).strict                          # "City" may be dropped
    assert not g(w, ans("Next is Saffron City.")).strict
    r10 = {"id": "w2", "stratum": "skill_walkthrough_next", "gold": {"next": "Route 10 (North)"}}
    assert g(r10, ans("Go up Route 10.")).strict


def test_damage_range_and_boundary():
    row = {"id": "d", "stratum": "skill_damage"}
    gold = {"percent": [62.2, 72.5]}
    assert g(row, ans("It deals 62.2 – 72.5% of its HP."), gold).strict
    assert g(row, ans("About 61,5% to 73%."), gold).strict               # decimal comma, within 1 point
    assert g(row, ans("Roughly 61.2%."), gold).strict                    # lo - 1 passes
    assert not g(row, ans("Roughly 61.1%."), gold).strict                # lo - 1.1 fails
    assert g(row, ans("Gholdengo is immune: 0% damage."), {"percent": [0, 0]}).strict


def test_stat_and_catch():
    stat = {"id": "s", "stratum": "skill_stat"}
    assert g(stat, ans("Its Defense is 178.", value=178), {"value": 178}).strict
    assert g(stat, ans("At level 100 with 156 EVs, Defense is 178."), {"value": 178}).strict   # prose only: last number
    assert not g(stat, ans("177", value=177), {"value": 178}).strict
    catch = {"id": "c", "stratum": "skill_catch"}
    assert g(catch, ans("About 25%.", value=0.249), {"percent": 24.92}).strict
    assert not g(catch, ans("About 26%."), {"percent": 24.92}).strict


TURN_GOLD = {"first": "Flapple", "first_move": "Leech Seed", "speeds": {"Infernape": 128, "Flapple": 134},
             "priorities": {"Close Combat": 0, "Leech Seed": 0}}


def test_turn_order_strict_and_lenient():
    row = {"id": "t", "stratum": "skill_turn_order"}
    good = g(row, ans("Flapple moves first: 134 Speed against Infernape's 128.", value="Flapple"), TURN_GOLD)
    assert (good.strict, good.lenient) == (True, True)
    wrong = g(row, ans("Flapple goes first, 150 vs 120.", value="Flapple"), TURN_GOLD)
    assert (wrong.strict, wrong.lenient) == (False, True)
    assert not g(row, ans("Infernape moves first."), TURN_GOLD).lenient
    prio = {"first": "Infernape", "first_move": "Endure", "speeds": {"Infernape": 128, "Flapple": 134},
            "priorities": {"Endure": 4, "Leech Seed": 0}}
    assert g(row, ans("Infernape's Endure goes first: it has +4 priority."), prio).strict
    same_move = {"first": "Flapple", "first_move": "Seed Bomb", "speeds": {"Flapple": 134, "Infernape": 128},
                 "priorities": {"Seed Bomb": 0}}
    assert g(row, ans("Flapple moves first: 134 vs 128."), same_move).strict


def test_turn_order_erratum_alternative():
    row = {"id": "t", "stratum": "skill_turn_order"}
    gold = {"first": "Pawmot", "first_move": "Crunch", "speeds": {"Pawmot": 125, "Sableye": 56},
            "priorities": {"Crunch": 0, "Skill Swap": 0}}
    err = {"accept": [{"first": "Sableye", "must_mention": "Prankster"}]}
    assert g(row, ans("With Prankster, Sableye's Skill Swap goes first."), gold, err).strict
    assert not g(row, ans("Sableye goes first."), gold, err).lenient
    assert g(row, ans("Pawmot first: 125 vs 56."), gold, err).strict


def test_table_fact_values():
    row = {"id": "t", "stratum": "skill_table_fact"}
    gold = {"values": [62, 48, 54, 63, 60, 68]}
    assert g(row, ans("62/48/54/63/60/68"), gold).strict
    assert not g(row, ans("62/48/54/63/60"), gold).strict
    assert g(row, ans("Water and Electric."), {"values": ["Water", "Electric"]}).strict


def test_damage_erratum_accepts_alternative_range():
    # Bellossom -> Arbok (Intimidate): gold is @smogon/calc's no-boost range; the -1 Atk range is also accepted
    row, gold = {"id": "d", "stratum": "skill_damage"}, {"percent": [13.7, 16.1]}
    err = {"accept": [{"percent": [8.9, 10.7]}]}
    assert g(row, ans("8.9–10.7%"), gold, err).strict
    assert g(row, ans("13.7–16.1%"), gold, err).strict
    assert not g(row, ans("8.9–10.7%"), gold).strict
    assert not g(row, ans("19.7–23.3%"), gold, err).strict


def test_programmatic_judge_reads_gold_files():
    from pokesage.judges.programmatic import ProgrammaticJudge
    j = ProgrammaticJudge(gold={"d": {"gold": {"percent": [10.0, 12.0]}}}, errata={})
    v = j.grade({"id": "d", "stratum": "skill_damage"}, ans("11%"))
    assert v.label == "correct" and v.lenient is True and v.grader == "programmatic"
    v = j.grade(LEGAL, ans("dunno", kind="abstain"))
    assert v.label == "incorrect" and v.abstained


# ---------------------------------------------------------------- Task 3: LLM judge, cache, kappa, selection
KROW = {"id": "k1", "stratum": "fresh_seen_doc", "question": "Which is higher?", "answer": "Electrode, Lv 34.",
        "evidence": "Electrode Lv 34", "premise": None}


def judge_reply(label="correct", abstained=False, fp=None):
    from pokesage.llm.fake import reply
    return reply(json.dumps({"label": label, "abstained": abstained, "false_premise_corrected": fp, "reason": "ok"}))


def test_llm_judge_verdict_and_cache(tmp_path):
    from pokesage.cache.base import JsonlCache
    from pokesage.judges.llm import LLMJudge
    from pokesage.llm.fake import FakeLLM
    fake = FakeLLM([judge_reply("partially_correct")])
    j = LLMJudge(fake, JsonlCache(tmp_path / "v.jsonl"))
    v = j.grade(KROW, ans("Electrode."))
    assert v.label == "partially_correct" and v.grader.startswith("judge@1.1.0#") and "fake-model" in v.grader
    prompt = fake.calls[0]["messages"][-1]["content"]
    assert "Electrode, Lv 34." in prompt and "Electrode." in prompt
    # a fresh judge over the same cache file: no call (the script is empty and would raise)
    v2 = LLMJudge(FakeLLM([]), JsonlCache(tmp_path / "v.jsonl"), model_id="fake-model").grade(KROW, ans("Electrode."))
    assert v2.label == "partially_correct" and len(fake.calls) == 1


def test_llm_judge_order_changes_prompt_not_identity(tmp_path):
    from pokesage.cache.base import NullCache
    from pokesage.judges.llm import LLMJudge
    from pokesage.llm.fake import FakeLLM
    a, b = FakeLLM([judge_reply()]), FakeLLM([judge_reply()])
    LLMJudge(a, NullCache()).grade(KROW, ans("Electrode."))
    LLMJudge(b, NullCache(), order="answer_first").grade(KROW, ans("Electrode."))
    pa, pb = (x.calls[0]["messages"][-1]["content"] for x in (a, b))
    assert pa != pb and pa.index("Electrode, Lv 34.") < pa.index("Electrode.\n") and pb.index("Electrode.\n") < pb.index("Electrode, Lv 34.")


def test_cohen_kappa():
    from pokesage.eval.stats import cohen_kappa
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    # hand case: 20 items, agree 15 (a,a)=10 (b,b)=5, (a,b)=3 (b,a)=2; po=.75, pe=.65*.6+.35*.4=.53; k=.22/.47
    x = ["a"] * 10 + ["b"] * 5 + ["a"] * 3 + ["b"] * 2
    y = ["a"] * 10 + ["b"] * 5 + ["b"] * 3 + ["a"] * 2
    assert cohen_kappa(x, y) == pytest.approx(0.22 / 0.47)


def test_judge_select_refuses_agent_family_and_deepseek():
    from pokesage.eval.labels import check_candidate
    for bad in ("deepseek/deepseek-v4.1-flash", "qwen/qwen3.5-9b", "Qwen/Qwen3.8-Flash", "anthropic/claude-x"):
        with pytest.raises(ValueError):
            check_candidate(bad)
    check_candidate("z-ai/glm-5.3-flash")
    check_candidate("gpt-6-luna")   # eval v3 judge (plan 36)


def test_eval_judge_and_training_judge_differ():
    """Rule 4: GLM judges the training data and the probe; the eval judge (Luna after E4) is another model."""
    from pokesage import settings
    a = settings.load("llm").aliases
    assert a["pokesage-train-judge"].model == "z-ai/glm-5.3-flash"
    assert "luna" not in a["pokesage-train-judge"].model


def test_labels_user_wins(tmp_path):
    from pokesage.eval.labels import load_labels
    p = tmp_path / "labels.jsonl"
    p.write_text(json.dumps({"id": "k1", "answer_sha": "s", "label": "correct", "labeller": "opus"}) + "\n" +
                 json.dumps({"id": "k1", "answer_sha": "s", "label": "incorrect", "labeller": "user"}) + "\n")
    assert load_labels(p)[("k1", "s")]["label"] == "incorrect"


def test_select_computes_kappa_and_swap_agreement(tmp_path):
    from pokesage.cache.base import NullCache
    from pokesage.eval.labels import answer_sha, select
    from pokesage.llm.fake import FakeLLM
    labels = {("k1", answer_sha("Electrode.")): {"id": "k1", "answer": "Electrode.", "label": "correct"},
              ("k2", answer_sha("Snorlax.")): {"id": "k2", "answer": "Snorlax.", "label": "incorrect"}}
    rows = {"k1": KROW, "k2": {**KROW, "id": "k2"}}
    # gold-first pass then answer-first pass: agrees with the labels both times
    fake = FakeLLM([judge_reply("correct"), judge_reply("incorrect"), judge_reply("correct"), judge_reply("incorrect")])
    out = select(labels, rows, {"fake-model": fake}, NullCache())
    assert out["fake-model"]["kappa"] == 1.0 and out["fake-model"]["swap_agreement"] == 1.0 and out["fake-model"]["n"] == 2


# ---------------------------------------------------------------- Task 4: systems and run
def results(run_dir):
    return [json.loads(x) for x in (run_dir / "results.jsonl").open()]


@needs_db
@needs_eval
def test_oracle_scores_every_code_row_and_null_none(tmp_path):
    from pokesage import settings
    from pokesage.eval import data
    from pokesage.eval.runner import run
    from pokesage.eval.systems import SYSTEMS
    for name, want in (("oracle", 85), ("null", 0)):
        rdir = run(SYSTEMS[name](), "dev", runs_dir=tmp_path)
        rs = results(rdir)
        code = [r for r in rs if r["grader"] == "code"]
        assert len(rs) == 384 and len(code) == 85
        assert sum(r["verdict"] == "correct" for r in code) == want, [r["id"] for r in code if r["verdict"] != "correct"][:5]
        assert all(r["verdict"] == "ungraded" for r in rs if r["grader"] == "judge")   # no judge configured yet
        m = json.loads((rdir / "manifest.json").read_text())
        gold = [g for g in settings.load("eval").gold_tools if (data.ROOT / g).exists()]
        assert len(m["eval_files"]) == 3 + len(gold) and all(m["eval_files"].values()) and m["totals"]["rows"] == 384


class Boom:
    def __init__(self, exc, name="boom"):
        self.exc, self.seen, self.name = exc, 0, name   # name="null": resumable with the Null system

    def answer(self, row):
        self.seen += 1
        if self.seen == 2:
            raise self.exc
        from pokesage.eval.systems import Null
        return Null().answer(row)


@needs_eval
def test_a_crashing_row_is_recorded_and_the_run_goes_on(tmp_path):
    from pokesage.eval.runner import run
    rs = results(run(Boom(ValueError("bad")), "dev", limit=4, runs_dir=tmp_path))
    assert len(rs) == 4 and rs[1]["error"].startswith("ValueError") and rs[1]["verdict"] == "incorrect"


@needs_eval
def test_policy_stop_stops_the_run(tmp_path):
    from pokesage.eval.runner import run
    from pokesage.llm.guards import PolicyStop
    with pytest.raises(PolicyStop):
        run(Boom(PolicyStop("flagged")), "dev", limit=4, runs_dir=tmp_path)


@needs_eval
def test_resume_skips_finished_rows(tmp_path):
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null
    try:
        run(Boom(KeyboardInterrupt(), "null"), "dev", limit=5, runs_dir=tmp_path, run_id="r1")
    except KeyboardInterrupt:
        pass
    rdir = tmp_path / "r1"
    assert len(results(rdir)) == 1
    run(Null(), "dev", limit=5, runs_dir=tmp_path, run_id="r1")
    ids = [r["id"] for r in results(rdir)]
    assert len(ids) == 5 and len(set(ids)) == 5


# ---------------------------------------------------------------- Task 5: stats and report
def test_bootstrap_ci_contains_mean_and_narrows():
    from pokesage.eval.stats import bootstrap_ci
    small = [1, 0] * 10
    big = [1, 0] * 500
    lo, hi = bootstrap_ci(small, n=2000)
    lo2, hi2 = bootstrap_ci(big, n=2000)
    assert lo <= 0.5 <= hi and lo2 <= 0.5 <= hi2 and (hi2 - lo2) < (hi - lo)
    assert bootstrap_ci([1, 1, 1], n=100) == (1.0, 1.0)


def test_mcnemar_hand_case():
    from pokesage.eval.stats import mcnemar
    a = [False] * 6 + [True] * 4        # first system
    b = [True] * 6 + [True] * 4         # second fixes 6, breaks 0
    assert mcnemar(a, b) == (6, 0, pytest.approx(0.03125))
    assert mcnemar([True], [True])[2] == 1.0


@needs_db
@needs_eval
def test_report_and_vs(tmp_path):
    from pokesage.eval.report import write_report
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null, Oracle
    o = run(Oracle(), "dev", runs_dir=tmp_path, run_id="o")
    n = run(Null(), "dev", runs_dir=tmp_path, run_id="n")
    md = write_report(o, n)
    rep = json.loads((o / "report.json").read_text())
    assert rep["groups"]["skill"]["strict"]["acc"] == 1.0 and rep["groups"]["skill"]["n"] == 55 and rep["groups"]["code"]["n"] == 85
    assert rep["vs"]["groups"]["code"]["p"] < 0.001 and rep["vs"]["groups"]["code"]["broken"] == []
    assert rep["ungraded"] == 299 and "skill_damage" in md.read_text()
    short = run(Null(), "dev", runs_dir=tmp_path, run_id="short", limit=10)
    with pytest.raises(ValueError, match="different rows"):
        write_report(o, short)


# ---------------------------------------------------------------- final review fixes (2026-11-14)
def test_review_cant_is_no():
    no = {"id": "n", "stratum": "skill_legality", "gold": {"legal": False}}
    for t in ("It can't learn Surf.", "Can't, sorry.", "It can not learn it."):
        assert g(no, ans(t)).lenient, t
    assert not g(LEGAL, ans("It can't learn it.")).lenient


def test_review_methods_only_means_yes_and_true_is_not_tr():
    assert g(LEGAL, ans("Level 36, by TM.")).strict
    tm_only = {"id": "x", "stratum": "skill_legality", "gold": {"legal": True, "methods": ["Machine"]}}
    assert not g(tm_only, ans("Yes, that's true.")).strict
    assert g(tm_only, ans("Yes, via TR or TM.")).strict


def test_review_clarify_ties_values_to_gens():
    mag = {"id": "c", "stratum": "skill_clarify", "gold": {"runs": [[[1], "Electric"], [[2, 3, 4, 5, 6, 7, 8, 9], "Electric/Steel"]]}}
    assert not g(mag, ans("Gen 1: Electric/Steel; Gen 2 on: Electric.")).strict
    assert g(mag, ans("Gen 1: Electric; Gens 2-9: Electric/Steel.")).strict


def test_review_multi_hop_uses_value_or_last_number():
    evo = {"id": "skills/skill_multi_hop/evo-speed/Abra", "stratum": "skill_multi_hop", "gold": {"value": 105, "via": "Kadabra"}}
    assert not g(evo, ans("Abra 90 -> Kadabra 105 -> Alakazam 120, so 120.")).strict
    assert g(evo, ans("It evolves into Kadabra; base Speed 105.")).strict
    mult = {"id": "m", "stratum": "skill_multi_hop", "gold": {"multiplier": 1.0}}
    assert not g(mult, ans("It's 2x effective (the Gen 1 chart differs).")).strict
    assert not g(mult, ans("I am not sure, maybe 1 or 2.")).strict
    assert g(mult, ans("Neutral damage: 1x.")).strict


def test_review_damage_range_wins_and_immune_strict():
    row = {"id": "d", "stratum": "skill_damage"}
    assert not g(row, ans("3HKO: 20% - 35%"), {"percent": [34.9, 41.3]}).strict
    assert not g(row, ans("Not immune: deals 40%."), {"percent": [0, 0]}).strict
    assert not g(row, ans("It deals 10.0%."), {"percent": [0, 0]}).strict


def test_review_faster_negation():
    fast = {"id": "skills/skill_multi_hop/faster/Swanna/Delphox", "stratum": "skill_multi_hop", "gold": {"answer": "Delphox"}}
    assert not g(fast, ans("Delphox is not faster; Swanna outspeeds it.")).strict
    assert g(fast, ans("Swanna is slower than Delphox.")).strict


@needs_eval
def test_review_resume_refuses_other_split_and_survives_torn_line(tmp_path):
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null
    rdir = run(Boom(RuntimeError("x"), "null"), "dev", limit=3, runs_dir=tmp_path, run_id="r")
    with pytest.raises(ValueError, match="split"):
        run(Null(), "test", limit=3, runs_dir=tmp_path, run_id="r")
    with (rdir / "results.jsonl").open("a") as f:
        f.write('{"id": "torn')                      # killed mid-write
    run(Null(), "dev", limit=4, runs_dir=tmp_path, run_id="r")
    rs = results(rdir)
    m = json.loads((rdir / "manifest.json").read_text())
    assert len(rs) == 4 and m["totals"]["errors"] == 1 and m["totals"]["finished"] == 4


def test_review_judge_family_enforced_at_run(real_judge_or_none, monkeypatch):
    monkeypatch.setenv("CMD_API_KEY", "test")   # builds a client (never calls it); a clone has no .env
    from pokesage import settings
    from pokesage.eval import runner
    from pokesage.settings import Alias
    cfg = settings.load("llm").model_copy(deep=True)
    cfg.aliases["pokesage-judge"] = Alias(backend="commandcode", model="deepseek/deepseek-v4.1-flash")
    with pytest.raises(ValueError):
        real_judge_or_none(cfg)


def test_review_slice_reported_only_when_flagged():
    from pokesage.eval.report import slice_metric
    rs = [{"id": "a", "abstained": True}]
    assert slice_metric(rs, {"abstention_slice": False}, {"a"}) is None
    assert slice_metric(rs, {"abstention_slice": True}, {"a"}) == {"n": 1, "abstained": 1}


def test_judge_cache_key_includes_thinking(real_judge_or_none, monkeypatch):
    """A judge with another thinking setting must not reuse cached verdicts (the model id is in the cache key)."""
    monkeypatch.setenv("VLLM_API_KEY", "k")   # the vllm backend wants a key (M7)
    from pokesage import settings
    from pokesage.eval import runner
    from pokesage.settings import Alias
    ids = []
    for effort in ("high", "medium"):
        cfg = settings.load("llm").model_copy(deep=True)
        cfg.aliases["pokesage-judge"] = Alias(backend="vllm", model="z-ai/glm-5.3-flash", thinking=True,
                                              thinking_on={"reasoning_effort": effort})
        ids.append(real_judge_or_none(cfg).model)
    assert ids[0] != ids[1] and all("z-ai/glm-5.3-flash" in x for x in ids)


def test_no_live_judge_in_tests():
    from pokesage.eval import runner
    assert runner.judge_or_none() is None


# ---------------------------------------------------------------- M3: pilot ids, judge errors, re-grade
class StubJudge:
    def __init__(self, label="correct", exc=None):
        self.label, self.exc, self.calls = label, exc, 0

    def grade(self, row, ans):
        from pokesage.judges.base import Verdict
        self.calls += 1
        if self.exc:
            raise self.exc
        return Verdict(label=self.label, grader="stub")


@needs_eval
def test_pilot_ids_stratified():
    from pokesage.eval import data
    ids = data.pilot_ids()
    strata = {r["id"]: r["stratum"] for r in data.rows("dev")}
    assert len(ids) == 20 and ids == data.pilot_ids() and len(set(ids)) == 20
    assert len({strata[i] for i in ids}) == min(20, len(set(strata.values())))


@needs_eval
def test_judge_error_row_is_ungraded(tmp_path, monkeypatch):
    from pokesage.eval import runner
    from pokesage.eval.systems import Null
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: StubJudge(exc=TimeoutError("judge slow")))
    rs = results(runner.run(Null(), "dev", limit=6, runs_dir=tmp_path))
    judged = [r for r in rs if r["grader"] == "judge"]
    assert len(rs) == 6 and judged
    assert all(r["verdict"] == "ungraded" and r["error"].startswith("judge:") for r in judged)


@needs_eval
def test_regrade_in_parallel_grades_every_row(tmp_path, monkeypatch):
    """User, 2026-11-23: `eval grade --workers 32` (the M7 leftovers were judged one row at a time, ≈ 15 rows/min)."""
    from pokesage.eval import runner
    from pokesage.eval.systems import Oracle
    rdir = runner.run(Oracle(), "dev", runs_dir=tmp_path)
    n = sum(r["verdict"] == "ungraded" for r in results(rdir))
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: StubJudge("correct"))
    assert runner.regrade(rdir, workers=8) == {"graded": n, "still_ungraded": 0, "code_changed": 0}
    assert all(r["verdict"] == "correct" for r in results(rdir) if r["grader"] == "judge")


@needs_eval
def test_regrade_fills_only_ungraded(tmp_path, monkeypatch):
    from pokesage.eval import runner
    from pokesage.eval.systems import Oracle
    rdir = runner.run(Oracle(), "dev", runs_dir=tmp_path)   # no judge: knowledge rows ungraded
    before = results(rdir)
    assert any(r["verdict"] == "ungraded" for r in before) and any(r["grader"] == "code" for r in before)
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: StubJudge("correct"))
    out = runner.regrade(rdir)
    after = results(rdir)
    assert out == {"graded": sum(r["verdict"] == "ungraded" for r in before), "still_ungraded": 0, "code_changed": 0}
    assert all(r["verdict"] == "correct" and r["error"] is None for r in after if r["grader"] == "judge")
    assert [r for r in after if r["grader"] == "code"] == [r for r in before if r["grader"] == "code"]
    assert runner.regrade(rdir) == {"graded": 0, "still_ungraded": 0, "code_changed": 0}
    m = json.loads((rdir / "manifest.json").read_text())
    assert m["totals"]["ungraded"] == 0


def test_report_schema_and_citation_rates():
    from pokesage.eval.report import call_quality
    rs = [{"meta": {"schema_first_try": True, "citations_valid": True}, "error": None},
          {"meta": {"schema_first_try": False, "citations_valid": True}, "error": None},
          {"meta": {}, "error": "ValueError: schema invalid after repair: bad"},
          {"meta": {"schema_first_try": True, "citations_valid": False}, "error": None},
          {"meta": {}, "error": "RuntimeError: API: APITimeoutError"}]   # not a schema problem: left out
    assert call_quality(rs) == {"schema_valid_first_try": 0.5, "schema_valid_after_repair": 0.75,
                                "citation_valid_rate": 2 / 3}
    assert call_quality([{"meta": {}, "error": None}]) == {"schema_valid_first_try": None,
                                                           "schema_valid_after_repair": None,
                                                           "citation_valid_rate": None}


# ---------------------------------------------------------------- M3 final review fixes
def test_m3_review_judge_errors_not_in_error_rate():
    from pokesage.eval.report import summarise
    rs = [{"id": f"x{i}", "stratum": "s", "tier": "L1", "bucket": "b", "grader": "judge", "premise": False,
           "verdict": "ungraded", "lenient": False, "abstained": False, "false_premise_corrected": None,
           "latency_ms": 1.0, "meta": {}, "answer": {}, "error": e}
          for i, e in enumerate([None, "judge: TimeoutError: slow", "RuntimeError: API down", None])]
    rep = summarise(rs, "dev")
    assert rep["error_rate"] == 0.25 and rep["judge_error_rate"] == 0.25


@needs_eval
def test_m3_review_regrade_all_and_judge_identity(tmp_path, monkeypatch):
    from pokesage.eval import runner
    from pokesage.eval.report import summarise
    from pokesage.eval.systems import Oracle
    from pokesage.judges.base import Verdict

    class Named(StubJudge):
        def __init__(self, label, gid):
            super().__init__(label)
            self.gid = gid

        def grade(self, row, ans):
            super().grade(row, ans)
            return Verdict(label=self.label, grader=self.gid)

    rdir = runner.run(Oracle(), "dev", runs_dir=tmp_path)
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: Named("correct", "interim"))
    runner.regrade(rdir)
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: Named("incorrect", "final"))
    assert runner.regrade(rdir) == {"graded": 0, "still_ungraded": 0, "code_changed": 0}          # default: only ungraded rows
    out = runner.regrade(rdir, all_judge_rows=True)
    rs = results(rdir)
    judged = [r for r in rs if r["grader"] == "judge"]
    assert out["graded"] == len(judged) and all(r["verdict"] == "incorrect" for r in judged)
    m = json.loads((rdir / "manifest.json").read_text())
    assert [x["all"] for x in m["regrades"]] == [False, False, True]
    judged[0]["grader_id"] = "interim"   # a run graded by two judges must be visible in the report
    assert summarise(rs, "dev")["judge_graders"] == ["final", "interim"]


def test_m3_review_ledger_cost_by_model(tmp_path):
    from pokesage.eval.report import ledger_costs
    (tmp_path / "ledger.jsonl").write_text(
        '{"model": "gpt-6-luna", "cost_usd": 0.001, "input_tokens": 10, "output_tokens": 2}\n'
        '{"model": "z-ai/glm-5.3-flash", "cost_usd": 0.002, "input_tokens": 5, "output_tokens": 1}\n'
        '{"model": "z-ai/glm-5.3-flash", "cost_usd": 0.003, "input_tokens": 5, "output_tokens": 1}\n')
    c = ledger_costs(tmp_path)
    assert c["z-ai/glm-5.3-flash"] == {"calls": 2, "cost_usd": 0.005, "input_tokens": 10, "output_tokens": 2}
    assert ledger_costs(tmp_path / "none") == {}


# ---------------------------------------------------------------- parallel workers (user, 2026-11-14)
@needs_db
@needs_eval
def test_workers_give_the_same_results(tmp_path):
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Oracle
    one = results(run(Oracle(), "dev", runs_dir=tmp_path, run_id="w1"))
    many = results(run(Oracle(), "dev", runs_dir=tmp_path, run_id="w8", workers=8))
    key = lambda rs: sorted((r["id"], r["verdict"], r["lenient"]) for r in rs)
    assert len(many) == 384 and key(one) == key(many)


@needs_eval
def test_workers_policy_stop_stops_and_keeps_finished_rows(tmp_path):
    import threading
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null
    from pokesage.llm.guards import PolicyStop

    class StopOnFifth:
        name = "null"

        def __init__(self):
            self.n, self.lock = 0, threading.Lock()

        def answer(self, row):
            with self.lock:
                self.n += 1
                n = self.n
            if n == 5:
                raise PolicyStop("flagged")
            return Null().answer(row)

    with pytest.raises(PolicyStop):
        run(StopOnFifth(), "dev", limit=40, runs_dir=tmp_path, run_id="p", workers=4)
    rs = results(tmp_path / "p")   # every line whole
    assert 0 < len(rs) < 40 and len({r["id"] for r in rs}) == len(rs)


# ---------------------------------------------------------------- M3 dev-run grader false negatives (NaiveRAG run)
def test_m3_clarify_comma_and_between_runs():
    igg = {"id": "c", "stratum": "skill_clarify",
           "gold": {"runs": [[[2, 3, 4, 5], "Normal"], [[6, 7, 8, 9], "Normal/Fairy"]], "or_asks_game": True}}
    assert g(igg, ans("Igglybuff is Normal-type in Generations II–V, and Normal/Fairy-type in Generations VI–IX.")).strict
    hex_ = {"id": "h", "stratum": "skill_clarify", "gold": {"runs": [[[5], "50"], [[6, 7, 8, 9], "65"]]}}
    assert g(hex_, ans("Hex has 50 base power in Generation V and 65 base power in Generations VI–IX.")).strict
    petal = {"id": "p", "stratum": "skill_clarify", "gold": {"runs": [[[1, 2, 3], "70"], [[4], "90"], [[5, 6, 7, 8, 9], "120"]]}}
    assert g(petal, ans("Petal Dance's base power depends on the game: 70 in Generations I–III, 90 in Generation IV, "
                        "and 120 in Generations V–IX (except Legends: Arceus and Legends: Z-A, where its power is 90 "
                        "and 40, respectively).")).strict
    # still wrong: a value tied to the wrong generations, or a run left out
    assert not g(igg, ans("Igglybuff is Normal/Fairy-type in Generations II–V, and Normal-type in Generations VI–IX.")).strict
    mag = {"id": "m", "stratum": "skill_clarify", "gold": {"runs": [[[1], "Electric"], [[2, 3, 4, 5, 6, 7, 8, 9], "Electric/Steel"]]}}
    assert not g(mag, ans("Magneton is Electric/Steel-type.")).strict


def test_clarify_sentence_split_after_roman_numeral():
    mag = {"id": "m", "stratum": "skill_clarify", "or_asks_game": True,
           "gold": {"runs": [[[1], "Electric"], [[2, 3, 4, 5, 6, 7, 8, 9], "Electric/Steel"]], "or_asks_game": True}}
    assert g(mag, ans("Magnemite is pure Electric in Generation I. From Generation II onward, it is Electric/Steel.")).strict


PETAL = {"id": "p", "stratum": "skill_clarify",
         "gold": {"runs": [[[1, 2, 3], "70"], [[4], "90"], [[5, 6, 7, 8, 9], "120"]], "or_asks_game": True}}
PETAL_TXT = ("Petal Dance\u2019s base power depends on the game: it is 70 in Generations I\u2013III, 90 in Generation IV, "
             "and 120 in Generations V\u2013IX. In Pok\u00e9mon Legends: Arceus it is 90, while in Pok\u00e9mon Legends: Z-A it is 40.")


def test_clarify_spinoff_value_not_held_against_core_runs():
    assert g(PETAL, ans(PETAL_TXT)).strict
    # a wrong core value still fails
    assert not g(PETAL, ans(PETAL_TXT.replace("120 in", "100 in"))).strict


CLEF = {"id": "c", "stratum": "skill_clarify", "gold": {"runs": [[[1, 2, 3, 4, 5], "Normal"], [[6, 7, 8, 9], "Fairy"]]}}


def test_test_split_clarify_today_plus_history():
    # S0 test run (2026-11-21): today's typing without gens, plus "before the Fairy type was introduced" history
    assert g(CLEF, ans("Clefable is a Fairy-type Pokémon. In Generations I–V, before the Fairy type was introduced, "
                       "it was a Normal type.")).strict
    gran = {"id": "g", "stratum": "skill_clarify", "gold": {"runs": [[[2, 3, 4, 5], "Normal"], [[6, 7, 9], "Fairy"]]}}
    assert g(gran, ans("Granbull is a Fairy-type Pokémon. In Generation II, before the Fairy type existed, it was Normal-type.")).strict
    # still wrong: history missing, history tied to the wrong gens, or an old run stated without gens
    assert not g(CLEF, ans("Clefable is a Fairy-type Pokémon.")).strict
    assert not g(CLEF, ans("Clefable is a Fairy-type Pokémon. In Generations VI–IX it was Normal.")).strict
    assert not g(CLEF, ans("Clefable is Fairy. Before the Fairy type was introduced, it was Normal.")).strict


def test_test_split_legality_value_leads_with_yes():
    row = {"id": "x", "stratum": "skill_legality", "gold": {"legal": True}}
    assert g(row, ans("No. Its abilities are Electromorphosis and Static (Hidden Ability), so it can have Static.",
                      value="Yes, as its Hidden Ability")).lenient
    assert not g(row, ans("No.", value="No, never")).lenient


def test_test_split_catch_value_repeats_one_number():
    # S2a test run: value "100% (rounded; slightly below 100% exactly)"; the prose's "1-HP" must not be read
    row = {"id": "c", "stratum": "skill_catch"}
    a = ans("The estimated chance is 100% (rounded), since the 1-HP factor depends on max HP.",
            value="100% (rounded; slightly below 100% exactly)")
    assert g(row, a, {"percent": 100.0}).strict
    assert not g(row, ans("It is 47%.", value="47% or 52%"), {"percent": 52.0}).strict   # mixed: falls back to prose


def test_m3_legality_tm_with_number():
    row = {"id": "x", "stratum": "skill_legality", "gold": {"legal": True, "methods": ["Machine"]}}
    assert g(row, ans("Yes. In Pokémon Ruby and Sapphire, Shroomish can learn Return via TM27.", "Yes")).strict


def test_m3_catch_number_inside_value_text():
    row = {"id": "k", "stratum": "skill_catch"}
    gold = {"percent": 23.75}
    a = ans("About 23.7% for a normal capture. This uses Honchkrow's catch rate of 30.", "≈23.7%")
    assert g(row, a, gold).strict
    assert not g(row, ans("About 73.8% per Ultra Ball, catch rate 190.", "about 73.8%"), {"percent": 74.5}).strict


def test_m3_table_fact_form_words():
    row = {"id": "t", "stratum": "skill_table_fact"}
    gold = {"family": "evolution", "values": ["East Gastrodon", 30]}
    assert g(row, ans("East Sea Shellos evolves into East Sea Gastrodon when it reaches level 30.", "Level 30"), gold).strict
    assert not g(row, ans("It evolves into West Sea Gastrodon at level 30."), gold).strict


@needs_db
@needs_eval
def test_m3_grade_redoes_code_rows_with_current_graders(tmp_path):
    from pokesage.eval import runner
    from pokesage.eval.systems import Oracle
    rdir = runner.run(Oracle(), "dev", strata={"skill_stat", "skill_clarify"}, runs_dir=tmp_path)
    rs = results(rdir)
    rs[0].update(verdict="incorrect", lenient=False)   # as if graded by an older, buggy grader
    (rdir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    out = runner.regrade(rdir)
    assert all(r["verdict"] == "correct" for r in results(rdir)) and out["code_changed"] == 1


def test_m3_walkthrough_erratum_alternative():
    row = {"id": "w", "stratum": "skill_walkthrough_next", "gold": {"next": "Anistar City"}}
    err = {"accept": [{"next": "Route 11"}]}   # Geosenge is visited twice; the first visit leads to Route 11
    a = ans("Head east from Geosenge Town to Route 11, then through Reflection Cave to Shalour City.")
    assert not g(row, a).strict and g(row, a, erratum=err).strict
    assert not g(row, ans("Go to Lumiose City."), erratum=err).strict


# ---------------------------------------------------------------- M4: agent numbers in the report
def test_report_agent_metrics():
    from pokesage.eval.report import agent_metrics
    ev = lambda *ts: [{"id": f"E{i}", "tool": t, "args": {}, "ok": True, "error": None} for i, t in enumerate(ts, 1)]
    rs = [{"meta": {"tool_calls": 2, "tool_calls_ok": 2, "turns": 3, "truncated_results": 0, "evidence": ev("get_pokemon", "damage_calc")}},
          {"meta": {"tool_calls": 2, "tool_calls_ok": 1, "turns": 2, "truncated_results": 1, "evidence": ev("damage_calc", "damage_calc")}},
          {"meta": {}}]   # a failed row: no agent meta
    m = agent_metrics(rs)
    assert m == {"tool_valid_rate": 0.75, "turns_mean": 2.5, "truncated_results": 1,
                 "tool_use": {"damage_calc": 3, "get_pokemon": 1}}
    assert agent_metrics([{"meta": {"tokens_in": 1}}]) == {"tool_valid_rate": None, "turns_mean": None,
                                                           "truncated_results": 0, "tool_use": {}}


# ---------------------------------------------------------------- M5 final fix wave
def test_composer_fallback_counts_as_schema_invalid():
    from pokesage.eval.report import call_quality
    rs = [{"meta": {"schema_first_try": True, "citations_valid": True}, "error": None},
          {"meta": {"schema_first_try": False, "repaired": False, "citations_valid": True, "composer_fallback": True}, "error": None}]
    assert call_quality(rs) == {"schema_valid_first_try": 0.5, "schema_valid_after_repair": 0.5, "citation_valid_rate": 1.0}


def test_flag_rates_count_rows_once():
    from pokesage.eval.report import flag_rate
    rs = [{"answer": {"flags": ["degraded:dense", "degraded:data", "budget_hit", "budget:tool_calls"]}, "meta": {}},
          {"answer": {"flags": []}, "meta": {}}, {"answer": None, "meta": {}}]
    assert flag_rate(rs, lambda f: f.startswith("degraded")) == 1 / 3
    assert flag_rate(rs, lambda f: f == "budget_hit") == 1 / 3 and flag_rate([], bool) == 0


# ---------------------------------------------------------------- M7 P0.2: --agent, --retrieval-config, --no-grade
@pytest.fixture
def restore_retriever_config(monkeypatch):
    from pokesage.retrieval import retriever
    monkeypatch.setattr(retriever, "CONFIG", retriever.CONFIG)   # run() sets it; undo after the test


@needs_eval
def test_resume_refuses_other_agent_override(tmp_path):
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null
    run(Null(), "dev", limit=2, runs_dir=tmp_path, run_id="r1", agent_override={"max_tokens": 7})
    with pytest.raises(ValueError, match=r"max_tokens.*7.*max_tokens.*9|7.*9"):
        run(Null(), "dev", limit=2, runs_dir=tmp_path, run_id="r1", agent_override={"max_tokens": 9})
    run(Null(), "dev", limit=2, runs_dir=tmp_path, run_id="r1", agent_override={"max_tokens": 7})


@needs_eval
def test_resume_refuses_other_retrieval_config(tmp_path, restore_retriever_config):
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null
    from pokesage.settings import CONFIGS
    run(Null(), "dev", limit=2, runs_dir=tmp_path, run_id="r1", retrieval_config=CONFIGS / "retrieval_qwen.yaml")
    with pytest.raises(ValueError, match=r"retrieval_qwen.*retrieval\.yaml"):
        run(Null(), "dev", limit=2, runs_dir=tmp_path, run_id="r1", retrieval_config=CONFIGS / "retrieval.yaml")


@needs_eval
def test_retrieval_config_reaches_retriever_and_manifest(tmp_path, restore_retriever_config):
    import hashlib
    from pokesage.eval.runner import run
    from pokesage.eval.systems import Null
    from pokesage.retrieval import retriever
    from pokesage.settings import CONFIGS
    q = CONFIGS / "retrieval_qwen.yaml"
    rdir = run(Null(), "dev", limit=2, runs_dir=tmp_path, retrieval_config=q)
    m = json.loads((rdir / "manifest.json").read_text())
    assert retriever.CONFIG == q and str(retriever.load_config().store.path) == "data/index/lancedb"
    assert m["configs"]["retrieval"]["sha256"] == hashlib.sha256(q.read_bytes()).hexdigest()
    assert m["retrieval_config"] == "configs/retrieval_qwen.yaml" and m["agent_override"] is None


@needs_eval
def test_no_grade_then_grade_fills(tmp_path, monkeypatch):
    from pokesage.eval import runner
    from pokesage.eval.systems import Oracle
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: StubJudge("correct"))
    rdir = runner.run(Oracle(), "dev", runs_dir=tmp_path, grade=False)
    rs = results(rdir)
    assert all(r["verdict"] == "ungraded" for r in rs if r["grader"] == "judge")
    assert any(r["grader"] == "code" and r["verdict"] != "ungraded" for r in rs)
    out = runner.regrade(rdir)
    assert out["still_ungraded"] == 0 and out["graded"] > 0


def test_cli_run_flags_reach_run(monkeypatch, restore_retriever_config):
    """`eval run --agent JSON --retrieval-config PATH --no-grade` parses and wires through (nothing real runs)."""
    from pokesage.eval import __main__ as cli, runner
    from pokesage.llm import client
    from pokesage.retrieval import retriever
    from pokesage.settings import CONFIGS
    monkeypatch.setattr(client, "_AGENT_OVERRIDE", None)   # set_agent_override writes it; undo after the test
    seen = {}
    monkeypatch.setattr(client, "set_agent_override", lambda o: seen.setdefault("override", o))
    monkeypatch.setattr(runner, "run", lambda system, split, **kw: seen.update(kw, system=system.name) or "rdir")
    q = CONFIGS / "retrieval_qwen.yaml"
    agent = {"base": "pokesage-agent-vllm", "thinking": False}
    monkeypatch.setattr(sys, "argv", ["x", "run", "--system", "null", "--agent", json.dumps(agent),
                                      "--retrieval-config", str(q), "--no-grade", "--limit", "2"])
    cli.main()
    assert seen["override"] == agent and seen["agent_override"] == agent and seen["system"] == "null"
    assert retriever.CONFIG == q.resolve() and seen["retrieval_config"] == q.resolve()
    assert seen["grade"] is False and seen["limit"] == 2


def test_cli_run_rejects_bad_agent_json(monkeypatch, capsys):
    from pokesage.eval import __main__ as cli
    monkeypatch.setattr(sys, "argv", ["x", "run", "--system", "null", "--agent", "[1]"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "must be a JSON object" in capsys.readouterr().err


def test_judge_cache_parallel_processes_never_interleave(tmp_path):
    # grade.sh runs several `eval grade` processes at once; each appends verdicts to the one cache file
    import subprocess, sys
    path = tmp_path / "cache.jsonl"
    code = ("import sys; from pokesage.cache.base import JsonlCache; c = JsonlCache(sys.argv[1]); "
            "[c.set(f'{sys.argv[2]}{i}', 'x' * 20000) for i in range(100)]")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(path), p]) for p in "ab"]
    assert all(p.wait() == 0 for p in ps)
    from pokesage.cache.base import JsonlCache
    assert len(JsonlCache(path).data) == 200


# ---------------------------------------------------------------- plan 22, task 4: loud failures, server-error resume
class Fails:
    """Raises `excs[i]` on row i (None = answer like Null)."""
    def __init__(self, *excs, name="null"):
        self.excs, self.seen, self.name = list(excs), 0, name

    def answer(self, row):
        e = self.excs[self.seen] if self.seen < len(self.excs) else None
        self.seen += 1
        if e:
            raise e
        from pokesage.eval.systems import Null
        return Null().answer(row)


def test_is_server_error():
    from pokesage.eval.runner import is_server_error
    assert is_server_error('RuntimeError: API 400: {"error":{"message":"System message must be at the beginning."}}')
    assert is_server_error("RuntimeError: API: APIConnectionError: Connection error.")
    assert not is_server_error("RuntimeError: API: APITimeoutError: Request timed out.")   # a slow thinking-on answer
    assert not is_server_error("ValueError: schema invalid after repair") and not is_server_error(None)


@needs_eval
def test_resume_retries_server_errors_not_timeouts(tmp_path):
    from pokesage.eval.runner import run
    api400, timeout = RuntimeError("API 400: bad"), RuntimeError("API: APITimeoutError: Request timed out.")
    run(Fails(api400, timeout), "dev", limit=3, runs_dir=tmp_path, run_id="r1")
    retry = Fails()
    run(retry, "dev", limit=3, runs_dir=tmp_path, run_id="r1")
    rs = results(tmp_path / "r1")
    assert retry.seen == 1 and len(rs) == 3 and len({r["id"] for r in rs}) == 3   # one line per id, 400 row re-run
    assert [bool(r["error"]) for r in rs].count(True) == 1 and "Timeout" in next(r["error"] for r in rs if r["error"])
    m = json.loads((tmp_path / "r1" / "manifest.json").read_text())
    assert m["totals"]["errors"] == 1 and m["totals"]["finished"] == 3


@needs_eval
def test_run_exits_4_when_errors_exceed_share(tmp_path, monkeypatch, capsys):
    from pokesage.eval import __main__ as cli, runner
    from pokesage.eval import systems
    monkeypatch.setitem(systems.SYSTEMS, "fails", lambda: Fails(*[RuntimeError("API 400: x")] * 3))
    monkeypatch.setattr(runner.tracing, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "run", "--system", "fails", "--limit", "4", "--no-grade", "--max-error-share", "0.1"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 4 and "3/4 rows errored" in capsys.readouterr().err


@needs_eval
def test_timeouts_below_threshold_pass(tmp_path, monkeypatch):
    from pokesage.eval import __main__ as cli, runner
    from pokesage.eval import systems
    monkeypatch.setitem(systems.SYSTEMS, "fails", lambda: Fails(RuntimeError("API: APITimeoutError: slow")))
    monkeypatch.setattr(runner.tracing, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "run", "--system", "fails", "--limit", "20", "--no-grade", "--max-error-share", "0.1"])
    cli.main()   # 1/20 = 5% <= 10%: no exit


def test_clarify_sentence_split_after_citation():
    # base-dev presence p0 S2 on (2026-11-23): every sentence ended in "[E1][E7]." so no sentence split happened and
    # the Gen 4-5 clause also carried Gen 6-9's 100
    row = {"id": "m", "stratum": "skill_clarify", "gold": {"runs": [[[4, 5], "120"], [[6, 7, 8, 9], "100"]]}}
    assert g(row, ans("Magma Storm's base power depends on the game generation. In Generations 4 and 5, the move has "
                      "a base power of 120 [E1][E7]. From Generation 6 through 9 in standard games (including "
                      "Sword/Shield and Scarlet/Violet), the base power is 100 [E1][E4].")).strict
    assert not g(row, ans("In Generations 4 and 5 it has 100 [E1]. From Generation 6 it has 120 [E2].")).strict


def test_shared_slots_cap_questions_across_processes(tmp_path):
    # M7 shared worker pool (plan 26, user 2026-11-23): every eval process of a matrix takes a slot per question, so at
    # most N questions are in flight across all runs and a run that finishes hands its share to the rest
    import os
    import subprocess
    import sys
    log = tmp_path / "log"
    prog = ("import sys, threading, time\nfrom pokesage.eval.runner import slot\n"
            "def q():\n    with slot():\n        open(sys.argv[1], 'a').write(f'+ {time.time()}\\n'); time.sleep(0.3)\n"
            "        open(sys.argv[1], 'a').write(f'- {time.time()}\\n')\n"
            "ts = [threading.Thread(target=q) for _ in range(3)]\n[t.start() for t in ts]; [t.join() for t in ts]\n")
    env = {**os.environ, "EVAL_SLOTS": f"{tmp_path / 'slots'}:2"}
    ps = [subprocess.Popen([sys.executable, "-c", prog, str(log)], env=env) for _ in range(2)]
    assert all(p.wait(timeout=60) == 0 for p in ps)
    ev = sorted((float(t), 1 if s == "+" else -1) for s, t in (l.split() for l in log.read_text().splitlines()))
    level = peak = 0
    for _, d in sorted(ev, key=lambda e: (e[0], e[1])):   # an end before a start at the same instant
        level += d
        peak = max(peak, level)
    assert peak == 2 and sum(d == 1 for _, d in ev) == 6   # all 6 questions ran, never more than 2 at once


def test_no_slots_without_the_env(monkeypatch):
    from pokesage.eval.runner import slot
    monkeypatch.delenv("EVAL_SLOTS", raising=False)
    with slot():
        pass


def test_judge_premise_note_reads_the_flag():
    """1.0.0 printed the bare flag under "False premise in the question": a TRUE-premise row read as false."""
    from pokesage.cache.base import NullCache
    from pokesage.judges.llm import LLMJudge
    from pokesage.llm.fake import FakeLLM, reply
    out = json.dumps({"label": "correct", "abstained": False, "false_premise_corrected": None, "reason": "ok"})
    seen = {}
    for flag in ("true", "false", None):
        fake = FakeLLM([reply(out)])
        LLMJudge(fake, NullCache()).grade({**KROW, "premise": flag}, ans("Electrode."))
        seen[flag] = fake.calls[0]["messages"][-1]["content"]
    assert "TRUE premise" in seen["true"] and "FALSE premise" not in seen["true"]
    assert "FALSE premise" in seen["false"] and "TRUE premise" not in seen["false"]
    assert "Premise note:\n(none)" in seen[None]


def test_eval_run_accepts_dataset_file(tmp_path, monkeypatch):
    """R4 C5 (plan 38): `eval run --dataset FILE` runs a non-eval seed file end to end and records it as the split."""
    from pokesage.eval import __main__ as cli, runner
    from pokesage.eval.systems import SYSTEMS
    f = tmp_path / "seeds.jsonl"
    f.write_text(json.dumps({"id": "c5/x", "question": "What type is Garchomp?", "stratum": "c5_knowledge", "grader": "judge",
                             "answer": "Dragon/Ground", "evidence": "", "premise": None, "doc": "pokemon/garchomp-not-v3.md"}) + "\n")
    seen = {}
    monkeypatch.setattr(runner, "run", lambda system, split, **kw: seen.update(split=split) or "rdir")
    monkeypatch.setattr(sys, "argv", ["x", "run", "--system", "null", "--dataset", str(f), "--no-grade"])
    cli.main()
    assert seen["split"] == str(f)
    monkeypatch.undo()
    rdir = runner.run(SYSTEMS["null"](), str(f), grade=False, runs_dir=tmp_path / "runs")
    res = [json.loads(x) for x in (Path(rdir) / "results.jsonl").open()]
    assert [r["id"] for r in res] == ["c5/x"] and res[0]["split"] == str(f)


@pytest.mark.needs_data("data/eval/v3/dev.jsonl", "data/eval/v3/pages.txt")
def test_dataset_refuses_eval_ids_and_v3_pages(tmp_path):
    from pokesage.eval import data
    dev_id = data.rows("dev3")[0]["id"]
    page = (data.EVAL / "v3" / "pages.txt").read_text().split()[0]
    for row in ({"id": dev_id, "question": "q", "stratum": "x"}, {"id": "c5/new", "question": "q", "stratum": "x", "doc": page}):
        f = tmp_path / "bad.jsonl"
        f.write_text(json.dumps(row) + "\n")
        with pytest.raises(ValueError, match="refusing"):
            data.dataset(f)

"""Eval v3 code rows (R1, plan 34): the train bucket, entity keys, the new strata, their graders and the v3 build."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from pokesage.synth import context, evalset

ROOT = Path(__file__).resolve().parents[1]
needs_tables = pytest.mark.skipif(not (context.TABLES / "pokemon/pokemon_by_gen.csv").exists(), reason="no tables")
needs_eval = pytest.mark.skipif(not (ROOT / "data/eval/dev.jsonl").exists(), reason="no eval set")
needs_v3 = pytest.mark.skipif(not (ROOT / "data/synth/eval_v3").is_dir(), reason="the v3 build reads R1 files kept on the Mac only")
PE = {"dev_per_mille": 273, "train_per_mille": 500}


# ---------------------------------------------------------------- Task 1: train bucket and entity keys
def test_split_of_train_bucket_only_with_train_per_mille():
    ids = [f"skills/x/{i}" for i in range(4000)]
    old = [evalset.split_of(i, PE) for i in ids]
    assert "train" not in old and old == [evalset.split_of(i, PE, 0) for i in ids]
    new = [evalset.split_of(i, PE, 500) for i in ids]
    assert 1700 <= new.count("train") <= 2300
    # salted: an id that is not carved to train keeps the split it had before
    assert all(n == o for n, o in zip(new, old) if n != "train")


@needs_eval
def test_split_of_keeps_v2_assignments():
    from pokesage.synth import skills
    v2 = skills.v2_splits()
    rows = [json.loads(x) for s in ("dev", "test") for x in (ROOT / f"data/eval/{s}.jsonl").open(encoding="utf-8")]
    assert len(v2) == len(rows) > 0
    assert all(skills.v3_split(r["id"], PE, v2) == r["split"] for r in rows)


@needs_tables
def test_entities_reads_inputs_and_gold():
    from pokesage.synth import skills
    leg = {"id": "skills/skill_legality/move/Pikachu/red-blue/Surf", "games": ["red-blue"], "gens": ["all"], "gold": {}}
    assert skills.entities(leg) == {"Pikachu@red-blue"}
    dmg = {"id": "skills/skill_damage/Garchomp/Earthquake/Blissey/None", "games": ["scarlet-violet"], "gens": ["9"],
           "gold": None, "inputs": {"attacker": {"species": "Garchomp"}, "defender": {"species": "Blissey"}}}
    assert skills.entities(dmg) == {"Garchomp@scarlet-violet", "Blissey@scarlet-violet"}
    team = {"id": "skills/skill_team/outspeeds/Garchomp", "games": ["all"], "gens": ["9"],
            "gold": {"answer": "Dragapult", "options": ["Dragapult", "Snorlax", "Blissey"]}}
    assert skills.entities(team) == {f"{p}@gen9" for p in ("Garchomp", "Dragapult", "Snorlax", "Blissey")}
    walk = {"id": "skills/skill_walkthrough_next/walkthroughs/x-part-1.md/Route 1", "stratum": "skill_walkthrough_next",
            "games": ["all"], "gens": ["all"], "gold": {"next": "Route 2", "page": "walkthroughs/x-part-1.md"}}
    assert skills.entities(walk) == {"walkthroughs/x-part-1.md"}


# ---------------------------------------------------------------- Task 2: the four new strata
NEW = ("skill_version_fact", "skill_multi_hop3", "skill_team", "skill_damage_ko")


@pytest.fixture(scope="module")
def new_rows():
    import random
    from pokesage.synth import skills
    return {s: [r for g in skills.STRATA[s](random.Random(f"t:{s}")) for r in g] for s in NEW}


@needs_tables
def test_new_strata_have_gold_or_gold_pending(new_rows):
    from pokesage.synth import skills
    lt, chart = skills.latest(), skills.charts()[9]
    mv = skills.moves_gen9()
    for s, rs in new_rows.items():
        assert len(rs) >= 60, s   # train takes 3x test (≤ 60) on top of dev and test
        for r in rs:
            assert r["stratum"] == s and r["id"].startswith(f"skills/{s}/")
            assert r["gold"] or str(r["gold_pending"]).startswith("tool:"), r["id"]
    for r in new_rows["skill_team"]:
        g, x = r["gold"], r["id"].split("/")[3]
        assert g["answer"] in g["options"] and len(set(g["options"])) == 3
        if "/outspeeds/" in r["id"]:
            ok = [o for o in g["options"] if int(lt[o]["spe"]) > int(lt[x]["spe"])]
        else:
            t = mv[g["move"]]["type"]
            ok = [o for o in g["options"] if 0 < skills.multipliers(chart, [t], lt[o]["types"].split("/"))[t] <= 0.5]
        assert ok == [g["answer"]], r["id"]


@needs_tables
def test_version_fact_never_asks_latest_run(new_rows):
    from pokesage.synth import skills
    for r in new_rows["skill_version_fact"]:
        g = r["gold"]
        assert r["gens"] == [str(g["gen"])] and f"Gen {g['gen']}" in r["question"]
        assert g["latest"] != g["values"] and g["gen"] < max(g["latest_gens"]), r["id"]


@needs_tables
def test_multi_hop3_chain_is_three_lookups(new_rows):
    from pokesage.synth import skills
    lt = skills.latest()
    rs = new_rows["skill_multi_hop3"]
    evo = [r for r in rs if "/evo2-speed/" in r["id"]]
    vs = [r for r in rs if "/evo-move-vs/" in r["id"]]
    assert evo and vs
    for r in evo:
        assert len(r["gold"]["via"]) == 2 and r["gold"]["value"] == int(lt[r["gold"]["via"][-1]]["spe"])
    assert all("multiplier" in r["gold"] and r["gold"]["via"] in lt for r in vs)


def test_stratum_meta_covers_every_stratum():
    from pokesage.synth import skills
    assert set(skills.STRATUM_META) == set(skills.STRATA)
    assert {d for _, d in skills.STRATUM_META.values()} == {"D1", "D2", "D3"}


# ---------------------------------------------------------------- Task 3: graders, oracle, tool gold
def _ans(text, value=None):
    from pokesage.agents.contract import Answer
    return Answer(answer_type="answer", answer=text, value=value, confidence="high")


def test_team_grader_value_beats_prose():
    from pokesage.eval.graders import grade
    row = {"id": "skills/skill_team/outspeeds/X/A/B/C", "stratum": "skill_team",
           "gold": {"answer": "Cinderace", "options": ["Snorlax", "Blissey", "Cinderace"]}}
    assert grade(row, _ans("Snorlax and Blissey are slower; Cinderace wins.", "Cinderace"), None).strict
    assert grade(row, _ans("Only Cinderace is faster."), None).strict
    assert not grade(row, _ans("Snorlax outspeeds it."), None).strict
    # three options: "slower" must not flip the claim to "the other one"
    assert not grade(row, _ans("Blissey is slower than X."), None).strict


def test_damage_ko_and_version_fact_graders():
    from pokesage.eval.graders import grade
    ko = {"id": "skills/skill_damage_ko/a", "stratum": "skill_damage_ko"}
    assert grade(ko, _ans("No, its highest roll is 87%."), {"ko_possible": False, "percent": [74, 87]}).strict
    assert not grade(ko, _ans("Yes, it OHKOs."), {"ko_possible": False, "percent": [74, 87]}).strict
    vf = {"id": "skills/skill_version_fact/type/Clefable/5", "stratum": "skill_version_fact",
          "gold": {"values": ["Normal"], "gen": 5}}
    assert grade(vf, _ans("It was Normal-type in Gen 5."), None).strict
    assert not grade(vf, _ans("Fairy."), None).strict
    # markdown bold must not glue two sentences into one clause (a right C5 Q2 answer was failed, 2026-11-28)
    power = {"id": "skills/skill_version_fact/power/Wake-Up Slap/5", "stratum": "skill_version_fact",
             "gold": {"values": [60], "gen": 5, "latest": [70]}}
    said = "Wake-Up Slap's base power in Generation 5 was **60**. It was later increased to 70 in Generation 6."
    assert grade(power, _ans(said), None).strict
    assert not grade(power, _ans("In Generation 5 it was **70**. In Generation 4 it was **60**."), None).strict


def test_every_stratum_has_grader_and_oracle(monkeypatch):
    from pokesage.eval import graders, labels, nodes, systems
    from pokesage.synth import skills
    tool = {"skill_damage": {"percent": [40.1, 47.3]}, "skill_damage_ko": {"ko_possible": True, "percent": [90, 104]},
            "skill_stat": {"value": 150}, "skill_catch": {"percent": 12.5, "probability": 0.125},
            "skill_turn_order": {"first": "A", "first_move": "Tackle", "speeds": {"A": 100, "B": 90},
                                 "priorities": {"Tackle": 0, "Pound": 0}, "bracket": 0},
            "skill_table_fact": {"values": [45]}}
    gold = {"skill_legality": {"legal": True, "methods": ["Machine"]}, "skill_multi_hop": {"value": 105, "via": "Kadabra"},
            "skill_multi_hop3": {"multiplier": 0.5, "via": "Kadabra"}, "skill_clarify": {"runs": [[[1, 2], "Normal"], [[6], "Fairy"]]},
            "skill_walkthrough_next": {"next": "Route 2", "page": "p"}, "skill_version_fact": {"values": ["Normal"], "gen": 5},
            "skill_team": {"answer": "C", "options": ["A", "B", "C"]}}
    monkeypatch.setattr(systems.data, "gold", lambda: {f"id/{s}": {"gold": g} for s, g in tool.items()})
    for s in skills.STRATA:
        row = {"id": f"id/{s}", "stratum": s, "gold": gold.get(s)}
        a, _ = systems.Oracle().answer(row)
        assert graders.grade(row, a, tool.get(s)).strict, s
        assert labels._STRATUM_INTENTS.get(s), s
    assert nodes.CALC_TOOLS["skill_damage_ko"] == "damage_calc"


@needs_tables
def test_fill_tool_gold_ko_possible():
    import random
    import sys
    from pokesage.kb import duck
    if not duck.DB.exists():
        pytest.skip("no DuckDB store")
    sys.path.insert(0, str(ROOT / "scripts"))
    import fill_tool_gold as F
    from pokesage.synth import skills
    from pokesage.tools.registry import all_tools
    row = skills.damage_ko(random.Random(3))[0][0]
    name, _, gold = F.run(row, all_tools())
    assert name == "damage_calc" and gold["ko_possible"] == (gold["percent"][1] >= 100)


# ---------------------------------------------------------------- Task 4: the v3 build
# roadmap §5, code part per learning type: (dev, test)
V3_TYPES = {"declarative": (14, 33), "temporal": (10, 23), "legality": (29, 68), "procedural": (38, 89),
            "experiential": (10, 23), "compositional": (14, 32), "epistemic": (5, 12)}


def test_sizes_match_v3_quotas():
    from pokesage.synth import skills
    sk = context.config()["eval_v3"]["skills"]
    assert sum(sk["dev"].values()) == 120 and sum(sk["test"].values()) == 280
    for i, split in enumerate(("dev", "test")):
        got = {}
        for s, n in sk[split].items():
            got[skills.STRATUM_META[s][0]] = got.get(skills.STRATUM_META[s][0], 0) + n
        assert got == {t: v[i] for t, v in V3_TYPES.items()}, split
    assert sk["train"] == {s: 3 * n for s, n in sk["test"].items()}


@pytest.fixture(scope="module")
def v3_out():
    """One real v3 build, its writes captured instead of written."""
    from pokesage.synth import skills
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(skills, "write_atomic", lambda path, rows: out.__setitem__(path.name.split("-")[1].split(".")[0], rows))
        stats = skills.build("v3")
    return out, stats


@needs_tables
@needs_eval
@needs_v3
def test_build_v3_disjoint_and_exact(v3_out):
    from pokesage.synth import skills
    out, stats = v3_out
    dev, test, train = out["dev"], out["test"], out["train"]
    assert len(dev) == 120 and len(test) == 280 and stats["train"]["rows"] == len(train) > 0
    v2 = skills.v2_splits()
    assert not any(r["id"] in v2 for r in train)
    assert all(v2.get(r["id"], r["split"]) == r["split"] for r in dev + test)
    assert all(r["qtype"] and r["difficulty"] in ("D1", "D2", "D3") for r in dev + test + train)


FACT = ("skill_table_fact", "skill_version_fact", "skill_clarify")


def _subject(r):
    """The fact's subject from the id alone (not entities()): table_fact/<fam>/<name>, version_fact/<kind>/<name>/<gen>,
    clarify/<kind>/<name>."""
    return r["id"].split("/")[3]


@needs_tables
@needs_eval
@needs_v3
def test_no_fact_subject_shared_train_vs_evalsets(v3_out):
    out, _ = v3_out
    v2 = [json.loads(x) for s in ("dev", "test") for x in (ROOT / f"data/eval/{s}.jsonl").open(encoding="utf-8")]
    held = {_subject(r) for r in out["dev"] + out["test"] + v2 if r["stratum"] in FACT}
    leaked = [r["id"] for r in out["train"] if r["stratum"] in FACT and _subject(r) in held]
    assert not leaked, leaked[:5]
    # independent of ids (review #8): no train fact row's subject is named in a held fact question's text
    # a name inside a longer held subject is another Pokémon or form ("Pikachu" in "Alolan Pikachu"), not the same fact
    held_rows = [r for r in out["dev"] + out["test"] + v2 if r["stratum"] in FACT]
    named = [(r["id"], h["id"]) for r in out["train"] if r["stratum"] in FACT for h in held_rows
             if re.search(rf"\b{re.escape(_subject(r))}\b", h["question"]) and _subject(r) == _subject(h).split(" (")[0]]
    assert not named, named[:5]


def test_version_fact_grader_rejects_todays_value_and_hedge():
    from pokesage.eval.graders import grade
    az = {"id": "skills/skill_version_fact/type/Azumarill/4", "stratum": "skill_version_fact",
          "gold": {"values": ["Water"], "gen": 4, "latest": ["Water", "Fairy"], "latest_gens": [6, 7, 8, 9]}}
    assert not grade(az, _ans("Azumarill is Water/Fairy."), None).strict
    assert not grade(az, _ans("It was Water or maybe Water/Fairy."), None).strict
    assert grade(az, _ans("In Gen 4 it was pure Water; Fairy was added in Gen 6."), None).strict
    dm = {"id": "skills/skill_version_fact/power/Draco Meteor/5", "stratum": "skill_version_fact",
          "gold": {"values": [140], "gen": 5, "latest": [130], "latest_gens": [6, 7, 8, 9]}}
    assert grade(dm, _ans("It was 140 back then; today it is 130."), None).strict   # the asked value, labelled
    assert not grade(dm, _ans("130."), None).strict
    assert grade(dm, _ans("140 in Gen 5 (130 from Gen 6 on)."), None).strict                 # review #3: labelled today
    assert grade(az, _ans("In Gen 4 Azumarill was pure Water (the Fairy typing came later)."), None).strict
    assert grade(az, _ans("Water, not Fairy, in Gen 4."), None).strict
    ice = {"id": "x", "stratum": "skill_version_fact", "gold": {"values": ["Ice"], "gen": 3, "latest": ["Water"],
                                                                "latest_gens": [9]}}
    assert not grade(ice, _ans("With practice, Water."), None).strict   # "Ice" inside "practice" is not Ice


@needs_tables
@needs_v3
def test_damage_ko_balanced_and_prose_fallback(v3_out):
    from pokesage.eval.graders import grade
    out, _ = v3_out
    ko = {"id": "k", "stratum": "skill_damage_ko"}
    yes, no = {"ko_possible": True, "percent": [102, 120]}, {"ko_possible": False, "percent": [80, 97]}
    assert grade(ko, _ans("It does 102-120%, a guaranteed OHKO."), yes).strict
    assert grade(ko, _ans("Garchomp OHKOs it on the top roll."), yes).strict
    assert grade(ko, _ans("It falls short at 97% max."), no).strict
    assert grade(ko, _ans("It deals 80 - 97% of its HP."), no).strict
    assert grade(ko, _ans("It doesn't OHKO."), no).strict                                    # review #2: contractions
    assert grade(ko, _ans("It won't knock it out, topping out at 92%."), no).strict
    assert not grade(ko, _ans("It is not an OHKO."), yes).strict
    for split in ("dev", "test"):
        g = [r["gold"]["ko_possible"] for r in out[split] if r["stratum"] == "skill_damage_ko"]
        assert abs(sum(g) - len(g) / 2) <= 1, (split, sum(g), len(g))   # round-robin over yes/no groups


def test_team_grader_picks_the_winner_clause():
    from pokesage.eval.graders import grade
    row = {"id": "skills/skill_team/outspeeds/Plusle/x", "stratum": "skill_team",
           "gold": {"answer": "Tentacruel", "options": ["Tentacruel", "Falinks", "Overqwil"]}}
    assert grade(row, _ans("Falinks and Overqwil are slower; Tentacruel outspeeds it."), None).strict
    res = {"id": "skills/skill_team/resists/X/Thunder/y", "stratum": "skill_team",
           "gold": {"answer": "Appletun", "options": ["Spectrier", "Chimecho", "Appletun"], "move": "Thunder"}}
    assert grade(res, _ans("Spectrier takes neutral damage and Chimecho is weak, but Appletun resists it."), None).strict
    assert not grade(res, _ans("Spectrier resists it."), None).strict


def test_via_metric_handles_multi_hop3():
    from pokesage.eval import nodes
    rows = {"a": {"id": "a", "stratum": "skill_multi_hop3", "gold": {"value": 80, "via": ["Piloswine", "Mamoswine"]}}}
    qs = {"a": {"llm": {}, "tool": [{"attrs": {"langfuse.observation.input": json.dumps({"name": "Mamoswine"})}}]}}
    got = nodes.planner([{"id": "a"}], rows, qs)["multi_hop_via_first"]
    assert got["n"] == 1 and got["value"] == 1.0, got

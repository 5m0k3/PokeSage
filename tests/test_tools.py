"""M1 tools (roadmap 5.6): every tool against the formula dossiers' worked examples and table rows, the schema
contract, each typed error, the normaliser, and the named edge cases.

Needs the DuckDB store (`python -m pokesage.kb.duck build`); damage tests also need Node. Tests skip, never fail,
when those are missing, so a fresh clone without the data still runs the rest of the suite.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pokesage.kb import duck

pytestmark = pytest.mark.skipif(not duck.DB.exists(), reason="no DuckDB store: python -m pokesage.kb.duck build")
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="Node.js not installed")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def T():
    from pokesage.tools.registry import all_tools
    return all_tools()


def ok(T, name, args):
    r = T[name].run(args)
    assert r.ok, (name, args, r.error, r.message, r.hint)
    return r.data


def runs(form):
    return [(x["gens"], x["value"]) for x in form["runs"]]


# ---------------------------------------------------------------- store (5.1)
def test_store_facts_by_generation():
    con = duck.connect()
    g1, g9 = (con.execute("SELECT spa FROM pokemon WHERE name = 'Charizard' AND gen = ?", [g]).fetchone()[0] for g in (1, 9))
    assert (g1, g9) == (85, 109)          # Gen 1 had one Special stat
    steel = dict(con.execute("SELECT gen, multiplier FROM type_chart WHERE attacking = 'Ghost' AND defending = 'Steel' "
                             "AND gen IN (5, 6)").fetchall())
    assert steel == {5: 0.5, 6: 1.0}
    assert len(duck.version()) == 12


def test_gen_runs_shape(T):
    f = ok(T, "get_pokemon", {"name": "Igglybuff"})["forms"][0]
    types = []
    for gens, v in runs(f):
        if types and types[-1]["value"] == v["types"]:
            types[-1]["gens"] += gens
        else:
            types.append({"gens": list(gens), "value": v["types"]})
    assert types == [{"gens": [2, 3, 4, 5], "value": "Normal"}, {"gens": [6, 7, 8, 9], "value": "Normal/Fairy"}]
    assert duck.gen_runs([(3, "a"), (1, "a"), (2, "b")]) == [{"gens": [1], "value": "a"}, {"gens": [2], "value": "b"},
                                                             {"gens": [3], "value": "a"}]


# ---------------------------------------------------------------- normaliser (5.2)
@pytest.mark.parametrize("raw,gen,want", [
    ("lando-t", 9, ["Landorus-Therian"]), ("DUGTRIO", 9, ["Dugtrio"]), ("ttar", 4, ["Tyranitar"]),
    ("Zygarde 10%", 8, ["Zygarde-10%"]), ("zygarde10", 8, ["Zygarde-10%"]),
    ("Alolan Raichu", 9, ["Raichu-Alola"]), ("Raichu (Alolan Form)", 9, ["Raichu-Alola"]),
    ("Thundurus (Therian Forme)", 9, ["Thundurus-Therian"]), ("Indeedee-F", 9, ["Indeedee-F"]),
    ("Calyrex-Ice", 9, ["Calyrex-Ice"]), ("Raichu", 9, ["Raichu"]),
    ("Mega Tyranitar", 6, ["Tyranitar-Mega"]), ("Mega Charizard Y", 6, ["Charizard-Mega-Y"]),
])
def test_pokemon_names(raw, gen, want):
    from pokesage.tools import normalize as nz
    assert nz.pokemon(raw, gen) == want


def test_umbrella_forms():
    from pokesage.tools import normalize as nz
    assert nz.pokemon("Urshifu", 9) == ["Urshifu", "Urshifu-Rapid-Strike"]
    assert nz.pokemon("Paldean Tauros", 9) == ["Tauros-Paldea-Aqua", "Tauros-Paldea-Blaze", "Tauros-Paldea-Combat"]
    assert nz.pokemon("Indeedee", 9) == ["Indeedee", "Indeedee-F"]
    assert set(nz.pokemon("Calyrex", 9)) == {"Calyrex", "Calyrex-Ice", "Calyrex-Shadow"}
    assert nz.pokemon("Tauros", 9) == ["Tauros"]            # regional forms are their own Pokémon
    assert nz.pokemon("Palafin", 9) == ["Palafin"]          # Hero is battle-only
    assert nz.pokemon("Charizard", 7) == ["Charizard"]      # Megas are battle-only


@pytest.mark.parametrize("raw,kind,want", [("u turn", "move", "U-turn"), ("U-Turn", "move", "U-turn"),
                                           ("icefang", "move", "Ice Fang"), ("choicespecs", "item", "Choice Specs"),
                                           ("LEVITATE", "ability", "Levitate")])
def test_other_names(raw, kind, want):
    from pokesage.tools import normalize as nz
    assert nz.resolve(raw, kind) == want


@pytest.mark.parametrize("raw,gens,game", [("Gen IX", [9], None), ("gen 4", [4], None), ("IV", [4], None),
                                           ("Platinum", [4], "platinum"), ("SV", [9], "scarlet-violet"),
                                           ("HGSS", [4], "heartgold-soulsilver"), (9, [9], None)])
def test_games_and_gens(raw, gens, game):
    from pokesage.tools import normalize as nz
    assert nz.gens(raw) == gens and nz.game(raw) == game


def test_did_you_mean(T):
    r = T["get_pokemon"].run({"name": "dugtrioo"})
    assert r.error == "not_found" and "Dugtrio" in r.hint


# ---------------------------------------------------------------- contract and typed errors
def test_every_schema_is_valid_json_schema(T):
    assert len(T) == 16
    for t in T.values():
        s = t.openai()
        assert s["function"]["name"] == t.name and s["function"]["parameters"]["type"] == "object"
        json.dumps(s)


def test_typed_errors(T):
    assert T["get_pokemon"].run({"name": "Dugtrio", "bogus": 1}).error == "bad_argument"
    assert T["get_pokemon"].run({"name": "Dugtrio", "gen": "gen 42"}).error == "bad_argument"
    assert T["can_learn"].run({"pokemon": "Dugtrio", "move": "Earthquake", "game": "Narnia"}).error == "unsupported_game"
    r = T["can_learn"].run({"pokemon": "Dugtrio", "move": "Earthquakee", "game": "Scarlet"})
    assert r.error == "not_found" and "Earthquake" in r.hint


def test_duplicate_call_guard(T):
    from pokesage.tools.registry import Runner
    run = Runner(T)
    first = run.call("get_pokemon", {"name": "Dugtrio"}, evidence_id="E1")
    assert first.ok and first.duplicate_of is None
    r = run.call("get_pokemon", {"name": "dugtrio"}, evidence_id="E2")
    assert r.ok and r.duplicate_of == "E1" and r.data == first.data and r.error is None
    assert run.call("nope", {}).error == "bad_argument"


def test_duplicate_call_race_two_threads():
    import threading, time
    from pokesage.tools.base import ToolResult
    from pokesage.tools.registry import Runner
    slow = type("S", (), {"run": lambda self, a: (time.sleep(0.3), ToolResult(ok=True, data={"x": 1}))[1]})()
    run, out, errs = Runner({"slow": slow}), [], []
    def go(eid):
        try:
            out.append(run.call("slow", {"a": 1}, evidence_id=eid))
        except Exception as e:
            errs.append(e)
    ts = [threading.Thread(target=go, args=(f"E{i}",)) for i in (1, 2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and len(out) == 2 and all(r.ok and r.data == {"x": 1} for r in out)


def test_can_learn_pre_evolution_not_in_game(T):
    d = ok(T, "can_learn", {"pokemon": "Crobat", "move": "Bite", "game": "lets-go-pikachu-lets-go-eevee"})
    assert d["legal"] is False and d["reason"] == "pokemon_not_in_game"


def test_tool_bug_becomes_typed_result(monkeypatch, T):
    from pokesage.tools import data
    tool = T["get_move"]
    monkeypatch.setattr(tool, "fn", lambda a: 1 / 0)
    r = tool.run({"name": "Tackle"})
    assert not r.ok and r.error == "service_down" and "ZeroDivisionError" in r.message
    assert data  # imported for the monkeypatch target's module


# ---------------------------------------------------------------- data tools and edge cases (5.3, 5.6)
def test_tyrogue_branches(T):
    f = ok(T, "get_pokemon", {"name": "Tyrogue", "gen": 9})["forms"][0]
    assert {e["name"]: e["method"] for e in f["evolves_to"]} == {
        "Hitmonlee": "level 20 with Attack higher than Defense", "Hitmonchan": "level 20 with Attack lower than Defense",
        "Hitmontop": "level 20 with Attack equal to Defense"}


def test_urshifu_returns_both_forms(T):
    d = ok(T, "get_pokemon", {"name": "Urshifu", "gen": 9})
    assert d["ambiguous_base_species"] and {f["name"] for f in d["forms"]} == {"Urshifu", "Urshifu-Rapid-Strike"}
    types = {f["name"]: runs(f)[0][1]["types"] for f in d["forms"]}
    assert types == {"Urshifu": "Fighting/Dark", "Urshifu-Rapid-Strike": "Fighting/Water"}


def test_gengar_levitate_gen4_vs_gen9(T):
    f = ok(T, "type_effectiveness", {"attack_type": "ground", "gen": [4, 9], "defender_pokemon": "gengar"})["forms"][0]
    (g4, v4), (g9, v9) = runs(f)
    assert g4 == [4] and v4["type_multiplier"] == 2 and v4["with_ability"] == {"Levitate": 0}
    assert g9 == [9] and v9["type_multiplier"] == 2 and "with_ability" not in v9


def test_type_effectiveness_by_types_skips_missing_types(T):
    d = ok(T, "type_effectiveness", {"attack_type": "Ghost", "gen": "all", "defender_types": "Steel"})
    assert [(r["gens"], r["value"]["type_multiplier"]) for r in d["runs"]] == [([2, 3, 4, 5], 0.5), ([6, 7, 8, 9], 1.0)]


def test_raichu_in_yellow(T):
    d = ok(T, "where_to_find", {"pokemon": "Raichu", "game": "Yellow"})["forms"]["Raichu"]
    assert d["available"] is False and d["dossier"] == ["Yellow: not available"]
    assert d["evolves_from"] == [{"name": "Pikachu", "method": "use a Thunder Stone"}]


def test_can_learn_yes_with_methods(T):
    d = ok(T, "can_learn", {"pokemon": "Happiny", "move": "Hyper Voice", "game": "ultra-sun-ultra-moon"})
    assert d["legal"] and d["methods"] == ["Tutor"] and d["reason"] is None


def test_can_learn_reasons(T):
    # Pokémon absent from the game: Pidgey is not in Sword/Shield
    d = ok(T, "can_learn", {"pokemon": "Pidgey", "move": "Tackle", "game": "sword-shield"})
    assert not d["legal"] and d["reason"] == "pokemon_not_in_game"
    # move absent from the game: Pursuit was cut in Gen 8
    d = ok(T, "can_learn", {"pokemon": "Tyranitar", "move": "Pursuit", "game": "sword-shield"})
    assert not d["legal"] and d["reason"] == "move_not_in_game"
    d = ok(T, "can_learn", {"pokemon": "Klang", "move": "Powder", "game": "Omega Ruby"})
    assert not d["legal"] and d["reason"] == "cannot_learn"


def test_can_learn_pre_evolution_moves(T):
    # Bagon's Emerald egg move is legal on Salamence, labelled with the pre-evolution
    d = ok(T, "can_learn", {"pokemon": "Salamence", "move": "Dragon Dance", "game": "emerald"})
    assert d["legal"] and d["reason"] is None and any("(as Bagon)" in m for m in d["methods"])
    d = ok(T, "can_learn", {"pokemon": "Salamence", "move": "Spore", "game": "emerald"})
    assert not d["legal"] and d["reason"] == "cannot_learn" and "legal_via_transfer" not in d


def test_can_learn_pre_evolution_regional_form(T):
    d = ok(T, "can_learn", {"pokemon": "Raichu-Alola", "move": "Nuzzle", "game": "sun-moon"})
    assert d["legal"] and any("(as Pikachu)" in m for m in d["methods"])


def test_can_learn_champions_roster(T):
    # Champions holds Pokémon absent from SV's Gen 9 roster: its own rows decide, matched by Dex number (2026-11-20)
    d = ok(T, "can_learn", {"pokemon": "Aerodactyl", "move": "Rock Slide", "game": "Champions"})
    assert d["legal"] and d["pokemon_in_game"] and d["reason"] is None
    assert ok(T, "can_learn", {"pokemon": "Charizard Mega X", "move": "Dragon Claw", "game": "Champions"})["legal"]
    assert ok(T, "can_learn", {"pokemon": "Floette Eternal", "move": "Moonblast", "game": "Champions"})["legal"]
    # used on Smogon's Champions ladders but missing from PokeAPI's Champions rows: Gen 9 learnset, with a note
    d = ok(T, "can_learn", {"pokemon": "Rillaboom", "move": "Grassy Glide", "game": "Champions"})
    assert d["legal"] and d["pokemon_in_game"] and "PokeAPI" in d["note"]
    # in the game but no learnset data anywhere: unknown, never "illegal"
    d = ok(T, "can_learn", {"pokemon": "Golisopod", "move": "First Impression", "game": "Champions"})
    assert d["legal"] is None and d["reason"] == "no_learnset_data" and d["pokemon_in_game"]
    # truly absent: no Champions rows and no Champions usage
    d = ok(T, "can_learn", {"pokemon": "Pidgey", "move": "Tackle", "game": "Champions"})
    assert d["legal"] is False and d["reason"] == "pokemon_not_in_game"
    # get_learnset reads the same roster
    assert ok(T, "get_learnset", {"pokemon": "Aerodactyl", "game": "Champions"})["learnsets"]
    d = ok(T, "get_learnset", {"pokemon": "Rillaboom", "game": "Champions"})
    assert any(m["move"] == "Grassy Glide" for ms in d["learnsets"].values() for m in ms) and "PokeAPI" in d["note"]


def test_ability_legal_latest_gen_fallback(T):
    # Megas are not in Gen 9's table; their ability doesn't change, so the latest gen they exist in answers
    d = ok(T, "ability_legal", {"pokemon": "Mega Metagross", "ability": "Tough Claws", "gen": 9})
    assert d["legal"] and "Gen 7" in d["note"]


def test_type_effectiveness_full_chart(T):
    # attack_type "all": one call gives the whole defensive chart (Nuzleaf and Zoroark needed it, 2026-11-20)
    d = ok(T, "type_effectiveness", {"attack_type": "all", "gen": 3, "defender_pokemon": "Nuzleaf"})
    by = d["forms"][0]["runs"][0]["value"]["by_multiplier"]
    assert by["4×"] == ["Bug"] and "Psychic" in by["0×"] and {"Water", "Electric", "Grass", "Ground", "Ghost", "Dark"} <= set(by["0.5×"])
    d = ok(T, "type_effectiveness", {"attack_type": "all", "gen": 5, "defender_pokemon": "Zoroark"})
    by = d["forms"][0]["runs"][0]["value"]["by_multiplier"]
    assert by["2×"] == ["Bug", "Fighting"] and by["0×"] == ["Psychic"]   # no Fairy before Gen 6
    assert T["type_effectiveness"].run({"attack_type": "Fairy", "gen": 5, "defender_types": "Dark"}).error == "bad_argument"
    d = ok(T, "type_effectiveness", {"attack_type": "all", "gen": 9, "defender_types": "Ground"})
    assert d["runs"][0]["value"]["by_multiplier"]["0×"] == ["Electric"]


def test_stringified_object_arguments_are_decoded(T):
    # Qwen 3.5 9B sends nested objects as JSON strings: all 33 damage_calc and 12 turn_order calls were rejected
    # (Qwen S2a, 2026-11-20). A failed validation is retried once with such strings decoded.
    atk = {"species": "Lokix", "level": 50, "nature": "Adamant", "ability": "Swarm", "evs": {"atk": 252}}
    dfn = {"species": "Zamazenta", "level": 50, "ability": "Dauntless Shield", "evs": {"hp": 252}}
    plain = ok(T, "damage_calc", {"attacker": atk, "defender": dfn, "move": "Sucker Punch", "gen": 9})
    as_text = ok(T, "damage_calc", {"attacker": json.dumps(atk), "defender": json.dumps(dfn), "move": "Sucker Punch", "gen": 9})
    assert as_text == plain
    bad = T["damage_calc"].run({"attacker": "{not json", "defender": json.dumps(dfn), "move": "Sucker Punch", "gen": 9})
    assert bad.error == "bad_argument"   # a string that isn't JSON still fails with the original message


def test_can_learn_transfer_only_flag(T):
    d = ok(T, "can_learn", {"pokemon": "Nihilego", "move": "Pain Split", "game": "sword-shield"})
    assert d["legal"] is False and d["reason"] == "transfer_only" and d["legal_via_transfer"] is True
    assert "transferred" in d["note"]
    d = ok(T, "can_learn", {"pokemon": "Glalie", "move": "Explosion", "game": "sword-shield"})   # the S2 v3 row
    assert d["legal_via_transfer"] and "Smogon" in d["note"]


def test_form_inherits_base_learnset(T):
    d = ok(T, "can_learn", {"pokemon": "Rotom-Wash", "move": "Thunderbolt", "game": "sword-shield"})
    assert d["legal"] and 8 in d["gens_where_legal"]


def test_umbrella_can_learn(T):
    d = ok(T, "can_learn", {"pokemon": "Urshifu", "move": "Wicked Blow", "game": "sword-shield"})
    assert d["legal"] and d["forms"]["Urshifu"]["legal"] and not d["forms"]["Urshifu-Rapid-Strike"]["legal"]


def test_usage_format_aliases(T):
    r = T["get_usage"].run({"pokemon": "Glalie", "format": "sszu"})
    assert r.ok and r.data["format"] == "gen8zu"
    assert T["get_usage"].run({"pokemon": "Arceus-Poison", "format": "gen9bh"}).data["format"] == "gen9balancedhackmons"
    assert T["get_usage"].run({"pokemon": "Garchomp", "format": "gen9vgc2026regf"}).data["format"] == "gen9vgc2026"
    assert T["get_usage"].run({"pokemon": "Garchomp", "format": "national dex ru", "gen": 9}).data["format"] == "gen9nationaldexru"
    assert T["get_usage"].run({"pokemon": "Gholdengo", "format": "gen9ou"}).data["format"] == "gen9ou"
    bad = T["get_usage"].run({"pokemon": "Gholdengo", "format": "sszzz"})
    assert bad.error == "not_found" and "did you mean" in bad.hint


def test_ability_legal(T):
    assert ok(T, "ability_legal", {"pokemon": "Shiftry", "ability": "early bird", "gen": 3})["legal"]
    assert not ok(T, "ability_legal", {"pokemon": "Shiftry", "ability": "Levitate", "gen": 9})["legal"]


def test_find_and_usage_and_move(T):
    d = ok(T, "find_pokemon", {"gen": 9, "type": "Ghost", "min_stats": {"spe": 140}})
    assert "Dragapult" in {p["name"] for p in d["pokemon"]} and all(p["spe"] >= 140 for p in d["pokemon"])
    u = ok(T, "get_usage", {"pokemon": "Gholdengo", "format": "gen9ou"})
    assert u["usage"] and u["usage"][0]["rank"] >= 1
    assert T["get_usage"].run({"pokemon": "Gholdengo", "format": "gen9zzz"}).error == "not_found"
    hex_ = ok(T, "get_move", {"name": "hex"})["runs"]
    assert [(r["gens"], r["value"]["power"]) for r in hex_] == [([5], 50), ([6, 7, 8, 9], 65)]


# ---------------------------------------------------------------- formulas (dossiers' worked examples)
def test_stat_value_gen3_example(T):
    # stats.md: Level 78 Adamant Garchomp
    want = {"hp": (108, 24, 74, 289), "atk": (130, 12, 190, 278), "def": (95, 30, 91, 193), "spa": (80, 16, 48, 135),
            "spd": (85, 23, 84, 171), "spe": (102, 5, 23, 171)}
    for stat, (base, iv, ev, value) in want.items():
        assert ok(T, "stat_value", {"stat": stat, "base": base, "level": 78, "iv": iv, "ev": ev,
                                    "nature": "Adamant"})["value"] == value


def test_stat_value_gen1_example(T):
    # stats.md: Level 81 Pikachu, DVs and stat experience
    want = {"hp": (35, 7, 22850, 189), "atk": (55, 8, 23140, 137), "def": (30, 13, 17280, 101),
            "spa": (50, 9, 19625, 128), "spd": (40, 9, 19625, 112), "spe": (90, 5, 24795, 190)}
    for stat, (base, iv, ev, value) in want.items():
        assert ok(T, "stat_value", {"stat": stat, "base": base, "level": 81, "iv": iv, "ev": ev, "gen": 1})["value"] == value


def test_stat_value_looks_up_base_and_ranges(T):
    assert ok(T, "stat_value", {"stat": "def", "species": "Electivire", "level": 100, "iv": 0, "ev": 156,
                                "nature": "Brave"})["value"] == 178
    r = ok(T, "stat_ranges", {"stat": "spe", "species": "Garchomp", "level": 50, "value": 154, "ev": 252})
    assert r["ranges"]["neutral"] == {"min": 107, "max": 154} and r["ivs_matching_value"]["ivs"] == [31, 31]


def test_turn_order(T):
    a = {"species": "Infernape", "move": "Close Combat"}
    b = {"species": "Flapple", "move": "Leech Seed", "nature": "Timid", "spe_evs": 252}
    d = ok(T, "turn_order", {"a": a, "b": b})
    assert d["first"] == "b" and (d["a"]["effective_speed"], d["b"]["effective_speed"]) == (128, 134)
    assert ok(T, "turn_order", {"a": a, "b": b, "trick_room": True})["first"] == "a"
    d = ok(T, "turn_order", {"a": {**a, "move": "Endure"}, "b": b})   # +4 beats any Speed
    assert d["first"] == "a" and d["a"]["priority"] == 4 and "different priority" in d["bracket"]
    d = ok(T, "turn_order", {"a": a, "b": {**b, "paralyzed": True}})
    assert d["b"]["effective_speed"] == 67 and d["first"] == "a"


def test_catch_probability(T):
    # Gen 3-4: p is about a/255 (catching.md)
    d = ok(T, "catch_probability", {"game": "heartgold-soulsilver", "capture_rate": 45, "hp": "one_hp", "ball": "Great Ball",
                                    "status": "asleep"})
    assert d["a"] == 135 and abs(d["probability"] - 135 / 255) < 0.01
    # Gen 6+: p is about (a/1044480)^0.75
    d = ok(T, "catch_probability", {"game": "x-y", "species": "Eelektrik", "hp": "full", "ball": "Ultra Ball"})
    assert d["capture_rate"] == 60 and abs(d["probability"] - (d["a"] / 1044480) ** 0.75) < 0.002
    d = ok(T, "catch_probability", {"game": "black-white", "capture_rate": 45, "hp": "full", "ball": "Poké Ball"})
    assert d["shake_checks"] == 3 and abs(d["probability"] - (d["a"] / 1044480) ** 0.75) < 0.002
    assert T["catch_probability"].run({"game": "Red", "capture_rate": 45}).error == "unsupported_game"
    assert ok(T, "catch_probability", {"game": "x-y", "capture_rate": 3, "ball": "Master Ball"})["probability"] == 1


def test_catch_hp_unambiguous(T):
    # hp 1 (number) used to mean "fraction 1 = full HP" while "1" (text) meant 1 HP left; both are now rejected
    base = {"game": "x-y", "capture_rate": 45}
    assert T["catch_probability"].run({**base, "hp": 1}).error == "bad_argument"
    assert T["catch_probability"].run({**base, "hp": "1"}).error == "bad_argument"
    assert ok(T, "catch_probability", {**base, "hp": 0.5})["hp_factor"] == round(1 - 2 * 0.5 / 3, 4)


def test_search_has_no_doc_types(T):
    # the agent guessed hidden storage labels and the hard filter dropped the right page (progress.md, 2026-11-18)
    assert "doc_types" not in T["search_knowledge"].json_schema["properties"]
    assert T["search_knowledge"].run({"query": "x", "doc_types": ["mechanic"]}).error == "bad_argument"


# ---------------------------------------------------------------- damage (5.4)
@needs_node
def test_damage_dossier_example(T):
    # damage.md: Level 75 Glaceon (Atk 123) Ice Fang vs Garchomp (Def 163): 168-196
    d = ok(T, "damage_calc", {"gen": 9, "move": "Ice Fang",
                              "attacker": {"species": "Glaceon", "level": 75, "evs": {"atk": 28}},
                              "defender": {"species": "Garchomp", "level": 75, "ivs": {"def": 21, "hp": 31, "atk": 31,
                                                                                         "spa": 31, "spd": 31, "spe": 31}}})
    assert d["range"] == [168, 196]


@needs_node
def test_damage_forms_and_crit(T):
    d = ok(T, "damage_calc", {"attacker": {"species": "Aegislash"}, "defender": {"species": "Garchomp"},
                              "move": "Shadow Ball", "gen": 8})
    assert d["attacker_species"] == "Aegislash-Blade"
    d = ok(T, "damage_calc", {"attacker": {"species": "Palafin"}, "defender": {"species": "Garchomp"}, "move": "Jet Punch"})
    assert d["attacker_species"] == "Palafin-Hero"
    d = ok(T, "damage_calc", {"attacker": {"species": "Ogerpon-Wellspring"}, "defender": {"species": "Garchomp"},
                              "move": "Ivy Cudgel"})
    assert any("Wellspring Mask" in n for n in d["assumptions_applied"]) and d["move_type"] == "Water"
    d = ok(T, "damage_calc", {"attacker": {"species": "Urshifu"}, "defender": {"species": "Garchomp"}, "move": "Wicked Blow"})
    assert d["crit"] and any("critical" in n for n in d["assumptions_applied"])
    d = ok(T, "damage_calc", {"attacker": {"species": "Tornadus", "ability": "Prankster"},
                              "defender": {"species": "Garchomp"}, "move": "Hurricane"})
    assert d["attacker_species"] == "Tornadus"   # the ability picks Incarnate
    # Rivalry needs genders the question doesn't give: no boost (blind review, 2026-11-13)
    args = {"attacker": {"species": "Haxorus", "ability": "Rivalry"}, "defender": {"species": "Amoonguss"},
            "move": "Giga Impact"}
    riv = ok(T, "damage_calc", args)
    plain = ok(T, "damage_calc", {**args, "attacker": {"species": "Haxorus", "ability": "Mold Breaker"}})
    assert riv["range"] == plain["range"]


@needs_node
def test_damage_flags_illegal_but_computes(T):
    d = ok(T, "damage_calc", {"attacker": {"species": "Pikachu"}, "defender": {"species": "Garchomp"}, "move": "Hydro Pump"})
    assert d["range"][1] > 0 and d["legality_verified"]["move_learnable"] is False


@needs_node
def test_calc_worker_restarts_then_reports_service_down(T, monkeypatch):
    from pokesage.tools import calc
    args = {"attacker": {"species": "Glaceon"}, "defender": {"species": "Garchomp"}, "move": "Ice Fang"}
    ok(T, "damage_calc", args)
    calc.WORKER_PROC.proc.kill()                       # killed mid-run: the next call restarts it
    assert ok(T, "damage_calc", args)["range"][1] > 0
    calc.WORKER_PROC.stop()
    monkeypatch.setattr(calc, "WORKER", calc.NODE_DIR / "missing.js")   # can't start: typed error, no exception
    r = T["damage_calc"].run(args)
    assert r.error == "service_down"
    monkeypatch.undo()
    calc.WORKER_PROC.stop()


# ---------------------------------------------------------------- text tools
def test_walkthrough_next(T):
    d = ok(T, "walkthrough_next", {"game": "red-blue", "last_place": "the 4th Gym"})
    assert d["matched"]["heading"] == "Celadon City" and d["next_place"] == "Lavender Town"
    d = ok(T, "walkthrough_next", {"game": "Gold", "last_place": "Route 10 (North)"})   # passed twice on the route
    assert {d["next_place"], *(v["next_place"] for v in d["other_visits"])} >= {"Saffron City"}
    assert T["walkthrough_next"].run({"game": "Narnia", "last_place": "x"}).error == "unsupported_game"


def test_walkthrough_next_firered_roman_series(T):
    # a second, roman-numeral part series sits beside the numbered one; it must not crash the ordering
    d = ok(T, "walkthrough_next", {"game": "FireRed", "last_place": "the 4th Gym"})
    assert d["matched"]["heading"]


@pytest.mark.parametrize("game,place,heading", [
    ("legends-arceus", "just finished Riding Sneasler", "Riding Sneasler"),
    ("legends-arceus", "done with Mount Coronet", "Mount Coronet"),
    ("sword-shield", "I've beaten Hulbury Stadium", "Hulbury Stadium"),
    ("sword-shield", "after beating the Hulbury Stadium", "Hulbury Stadium"),
    ("legends-arceus", "I just finished Riding Sneasler", "Riding Sneasler"),
    ("legends-arceus", "after riding Sneasler", "Riding Sneasler"),
    ("legends-arceus", "Riding Sneasler", "Riding Sneasler"),
])
def test_match_strips_filler_prefix(game, place, heading):
    from pokesage.tools import knowledge as k
    secs = k.sections(game)
    found, how = k.match(secs, place)
    assert secs[found[0]]["heading"] == heading, how


def test_search_knowledge_shape(monkeypatch, T):
    """Offline: a stub retriever, so no embedding call is made."""
    from types import SimpleNamespace as NS

    from pokesage.tools import knowledge
    chunk = {"chunk_id": "d.md#1", "section_id": "d.md§1", "doc": "d.md", "header": "H", "text": "t" * 300, "entity": "Abra"}
    res = NS(hits=[NS(chunk_id="d.md#1", chunk=chunk, dense=0.7, sparse=None, fused=0.03)],
             contexts=[{"section_id": "d.md§1", "chunk_id": "d.md#1", "doc": "d.md", "header": "H", "root": None,
                        "text": "parent", "tokens": 9}],
             query=NS(entities={"abra"}), degraded=[])
    seen = {}
    monkeypatch.setattr(knowledge, "retriever", lambda: NS(search=lambda q, f: seen.update(q=q, f=f) or res))
    d = ok(T, "search_knowledge", {"query": "Abra", "games": ["Red"], "k": 1})
    assert seen["f"] == {"games": ["red-blue"]} and d["parents"][0]["parent_id"] == "d.md§1"
    assert d["signals"]["one_side"] and len(d["hits"][0]["snippet"]) == 240


# ---------------------------------------------------------------- the eval's table-derived dev gold
@pytest.mark.skipif(not (ROOT / "data/eval/dev.jsonl").exists(), reason="no eval set")
def test_tools_reproduce_dev_legality_and_walkthrough_gold(T):
    """Every dev legality and walkthrough row: the tool's answer equals the gold the eval was built from."""
    import re
    bad = []
    for r in map(json.loads, (ROOT / "data/eval/dev.jsonl").open()):
        g = r.get("gold")
        if r.get("stratum") == "skill_legality":
            m = re.match(r"skills/skill_legality/(move|ability)/(.+?)/(.+?)(?:/(.+))?$", r["id"])
            if m.group(1) == "move":
                d = ok(T, "can_learn", {"pokemon": m.group(2), "move": m.group(4), "game": m.group(3)})
                good = d["legal"] == g["legal"] and (not g.get("methods") or d["methods"] == sorted(g["methods"]))
            else:
                good = ok(T, "ability_legal", {"pokemon": m.group(2), "ability": m.group(3), "gen": 9})["legal"] == g["legal"]
        elif r.get("stratum") == "skill_walkthrough_next":
            parts = r["id"].split("/")
            d = ok(T, "walkthrough_next", {"game": parts[3], "last_place": parts[-1]})
            good = g["next"] in [d["next_place"], *(v["next_place"] for v in d.get("other_visits", []))]
        else:
            continue
        if not good:
            bad.append(r["id"])
    assert not bad, bad


# ---------------------------------------------------------------- M4: tools under 8 parallel workers
def test_duckdb_parallel_threads():
    """eval run --workers 8 calls tools from 8 threads; a DuckDB connection is not safe to share between threads."""
    from concurrent.futures import ThreadPoolExecutor
    from pokesage.tools.registry import all_tools
    tool = all_tools()["get_pokemon"]
    names = ["Pikachu", "Garchomp", "Urshifu", "Dugtrio", "Igglybuff", "Gengar", "Tyrogue", "Charizard"]
    want = {n: tool.run({"name": n, "gen": 9}) for n in names}
    jobs = [names[i % len(names)] for i in range(200)]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda n: (n, tool.run({"name": n, "gen": 9})), jobs))
    bad = [n for n, r in got if (r.ok, r.data, r.error) != (want[n].ok, want[n].data, want[n].error)]
    assert not bad, bad[:5]

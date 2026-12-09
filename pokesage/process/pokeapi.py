"""PokeAPI CSVs -> clean, readable tables: English names instead of ids, real units, one row per generation.

PokeAPI is normalised like a database: `pokemon_stats.csv` says "pokemon_id 6, stat_id 4, 109".
Readable tables join those ids to names, so a row reads "Charizard, Gen 9, Sp. Atk 109".

History is the hard part. PokeAPI stores *current* values plus "past" rows:
  - pokemon_stats_past / pokemon_types_past / pokemon_abilities_past / type_efficacy_past:
    `generation_id` is the LAST generation that had the old value. Butterfree's row
    "gen 5, Sp. Atk 80" means 80 up to Gen 5, then the current 90 from Gen 6.
    Several past rows for one value: each covers the gens after the previous one.
  - move_changelog: `changed_in_version_group_id` is the game where the value CHANGED;
    the row holds the value BEFORE it (Ice Beam: 95 power until X/Y). Empty = unchanged.
Both are expanded here into one row per generation (or per game for moves), so nobody
downstream has to remember these rules.

Output: data/processed/pokeapi/*.csv (+ manifest.json). Conquest tables, other languages,
sprites and contest data are left out.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

from pokesage.kb.evolution import Evolutions

from .scope import OUT_OF_SCOPE_GAMES
from .common import finish, fresh_dir, latest_snapshot, log, write_csv

EN = "9"
STAT_COLS = ["hp", "attack", "defense", "sp_atk", "sp_def", "speed"]
STAT_IDS = {"1": "hp", "2": "attack", "3": "defense", "4": "sp_atk", "5": "sp_def", "6": "speed", "9": "special"}
# Before Gen 4, a damaging move's category came from its type, not the move.
PHYSICAL_TYPES = {"Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel"}


class PokeAPI:
    def __init__(self, csv_dir: Path):
        self.dir = csv_dir
        # Colosseum and XD are out of scope (README): every row for their version groups and versions goes,
        # and so do the Shadow moves (ids above 10000), which exist only there.
        self.skip_vg = {r["id"] for r in self._read("version_groups") if r["identifier"] in OUT_OF_SCOPE_GAMES}
        self.skip_v = {r["id"] for r in self._read("versions") if r["version_group_id"] in self.skip_vg}

    def _read(self, name: str) -> list[dict[str, str]]:
        with open(self.dir / f"{name}.csv", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def _in_scope(self, name: str, r: dict[str, str]) -> bool:
        if name == "version_groups":
            return r["id"] not in self.skip_vg
        if name == "moves" and int(r["id"]) > 10000:
            return False
        return (r.get("version_group_id") not in self.skip_vg and r.get("changed_in_version_group_id") not in self.skip_vg
                and r.get("version_id") not in self.skip_v)

    @cache
    def rows(self, name: str) -> list[dict[str, str]]:
        return [r for r in self._read(name) if self._in_scope(name, r)]

    @cache
    def en(self, name: str, key: str, col: str = "name") -> dict[str, str]:
        lang = "local_language_id" if "local_language_id" in self.rows(name)[0] else "language_id"
        return {r[key]: r[col] for r in self.rows(name) if r[lang] == EN}


def flavor(text: str) -> str:
    """Game text box -> one clean line. '\\xad\\n' is a soft hyphen at a line break: join the word."""
    text = text.replace("\xad\n", "").replace("\xad", "").replace("-\n", "-")
    return " ".join(text.replace("\x0c", " ").split())


def past_value(past: dict[int, str], current: str, gen: int) -> str:
    """Value in `gen`, given past rows {last gen with that value: value} and the current value."""
    later = [g for g in past if g >= gen]
    return past[min(later)] if later else current


def build(out: Path, api: PokeAPI) -> dict[str, int]:
    stats: dict[str, int] = {}
    R, E = api.rows, api.en
    type_name = E("type_names", "type_id")
    species_name = E("pokemon_species_names", "pokemon_species_id")
    genus = E("pokemon_species_names", "pokemon_species_id", "genus")
    move_name = E("move_names", "move_id")
    item_name = E("item_names", "item_id")
    ability_name = E("ability_names", "ability_id")
    version_name = E("version_names", "version_id")
    location_name = E("location_names", "location_id")
    area_name = E("location_area_prose", "location_area_id")

    vg = {r["id"]: r for r in R("version_groups")}
    vg_gen = {k: int(r["generation_id"]) for k, r in vg.items()}
    vg_order = {k: int(r["order"]) for k, r in vg.items()}
    versions_of: dict[str, list[str]] = defaultdict(list)
    for v in R("versions"):
        versions_of[v["version_group_id"]].append(version_name.get(v["id"], v["identifier"]))
    vg_games = {k: "/".join(v) for k, v in versions_of.items()}
    version_vg = {v["id"]: v["version_group_id"] for v in R("versions")}
    vgs_sorted = sorted(vg, key=vg_order.get)

    # --- Pokémon (forms) and their display names
    species = {r["id"]: r for r in R("pokemon_species")}
    pokemon = {r["id"]: r for r in R("pokemon")}
    default_form = {f["pokemon_id"]: f for f in R("pokemon_forms") if f["is_default"] == "1"}
    form_names = {r["pokemon_form_id"]: r for r in R("pokemon_form_names") if r["local_language_id"] == EN}
    form_pokemon = {f["id"]: f["pokemon_id"] for f in R("pokemon_forms")}
    species_default = {p["species_id"]: p["id"] for p in pokemon.values() if p["is_default"] == "1"}

    def ids(pid: str) -> list[str]:
        """[ndex, pokemon_id] written next to every Pokémon name. ndex (National Dex number) is one per species in every
        generation; pokemon_id (PokeAPI's) tells forms apart: Raichu 26/26, Alolan Raichu 26/10100."""
        return [pokemon[pid]["species_id"], pid]

    def poke_name(pid: str) -> str:
        f = default_form.get(pid)
        fn = form_names.get(f["id"], {}) if f else {}
        return fn.get("pokemon_name") or species_name.get(pokemon[pid]["species_id"], pokemon[pid]["identifier"])

    def intro_gen(pid: str) -> int:
        f = default_form.get(pid)
        if f and f["introduced_in_version_group_id"]:
            return vg_gen[f["introduced_in_version_group_id"]]
        return int(species[pokemon[pid]["species_id"]]["generation_id"])

    egg = defaultdict(list)
    egg_name = E("egg_group_prose", "egg_group_id")
    for r in R("pokemon_egg_groups"):
        egg[r["species_id"]].append(egg_name.get(r["egg_group_id"], r["egg_group_id"]))
    growth = E("growth_rate_prose", "growth_rate_id")
    color, shape, habitat = E("pokemon_color_names", "pokemon_color_id"), E("pokemon_shape_prose", "pokemon_shape_id"), \
        E("pokemon_habitat_names", "pokemon_habitat_id")
    form_desc = E("pokemon_species_prose", "pokemon_species_id", "form_description")

    def gender(rate: str) -> str:  # gender_rate = females in eighths; -1 = genderless
        return "genderless" if rate == "-1" else f"{int(rate) * 12.5:g}% female"

    stats["species"] = write_csv(out / "species.csv",
        ["ndex", "name", "genus", "generation", "evolves_from_ndex", "evolves_from", "gender", "capture_rate", "base_friendship",
         "egg_cycles", "growth_rate", "egg_groups", "color", "shape", "habitat", "is_baby", "is_legendary", "is_mythical",
         "has_gender_differences", "form_description"],
        ([s["id"], species_name.get(s["id"]), genus.get(s["id"]), s["generation_id"],
          s["evolves_from_species_id"], species_name.get(s["evolves_from_species_id"], ""), gender(s["gender_rate"]), s["capture_rate"],
          s["base_happiness"], s["hatch_counter"], growth.get(s["growth_rate_id"]), "/".join(egg[s["id"]]),
          color.get(s["color_id"]), shape.get(s["shape_id"]), habitat.get(s["habitat_id"], ""), s["is_baby"],
          s["is_legendary"], s["is_mythical"], s["has_gender_differences"], flavor(form_desc.get(s["id"], ""))]
         for s in species.values()))

    stats["pokemon"] = write_csv(out / "pokemon.csv",
        ["pokemon_id", "identifier", "name", "ndex", "species", "is_default", "form", "is_mega", "is_battle_only",
         "introduced_in", "introduced_gen", "height_m", "weight_kg", "base_experience"],
        ([p["id"], p["identifier"], poke_name(p["id"]), p["species_id"], species_name.get(p["species_id"]),
          p["is_default"], form_names.get(default_form[p["id"]]["id"], {}).get("form_name", "") if p["id"] in default_form else "",
          default_form.get(p["id"], {}).get("is_mega", ""), default_form.get(p["id"], {}).get("is_battle_only", ""),
          vg_games.get(default_form.get(p["id"], {}).get("introduced_in_version_group_id", ""), ""), intro_gen(p["id"]),
          int(p["height"]) / 10, int(p["weight"]) / 10, p["base_experience"]] for p in pokemon.values()))

    # --- Stats / types / abilities per generation
    cur_stat: dict[str, dict[str, str]] = defaultdict(dict)
    cur_ev: dict[str, dict[str, str]] = defaultdict(dict)
    for r in R("pokemon_stats"):
        cur_stat[r["pokemon_id"]][STAT_IDS[r["stat_id"]]] = r["base_stat"]
        cur_ev[r["pokemon_id"]][STAT_IDS[r["stat_id"]]] = r["effort"]
    past_stat: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    past_ev: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for r in R("pokemon_stats_past"):
        past_stat[(r["pokemon_id"], STAT_IDS[r["stat_id"]])][int(r["generation_id"])] = r["base_stat"]
        past_ev[(r["pokemon_id"], STAT_IDS[r["stat_id"]])][int(r["generation_id"])] = r["effort"]

    def stat_rows():
        for pid in pokemon:
            for g in range(intro_gen(pid), 10):
                vals = {c: past_value(past_stat[(pid, c)], cur_stat[pid].get(c, ""), g) for c in STAT_COLS}
                special = past_stat[(pid, "special")].get(1, "") if g == 1 else ""
                if g == 1:  # Gen 1 had one Special stat instead of Sp. Atk and Sp. Def
                    vals["sp_atk"] = vals["sp_def"] = ""
                nums = [int(v) for c, v in vals.items() if v] + ([int(special)] if special else [])
                evs = "" if g < 3 else " ".join(f"{past_value(past_ev[(pid, c)], cur_ev[pid].get(c, '0'), g)} {c}"
                                                for c in STAT_COLS if past_value(past_ev[(pid, c)], cur_ev[pid].get(c, "0"), g) != "0")
                yield [*ids(pid), poke_name(pid), g, *vals.values(), special, sum(nums), evs]

    stats["stats_by_gen"] = write_csv(out / "stats_by_gen.csv",
        ["ndex", "pokemon_id", "name", "gen", *STAT_COLS, "special", "total", "ev_yield"], stat_rows())

    cur_types: dict[str, dict[str, str]] = defaultdict(dict)
    for r in R("pokemon_types"):
        cur_types[r["pokemon_id"]][r["slot"]] = type_name[r["type_id"]]
    past_types: dict[str, dict[int, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    for r in R("pokemon_types_past"):
        past_types[r["pokemon_id"]][int(r["generation_id"])][r["slot"]] = type_name[r["type_id"]]

    def type_rows():
        for pid in pokemon:
            for g in range(intro_gen(pid), 10):
                later = [x for x in past_types[pid] if x >= g]
                t = past_types[pid][min(later)] if later else cur_types[pid]
                yield [*ids(pid), poke_name(pid), g, t.get("1", ""), t.get("2", "")]

    stats["types_by_gen"] = write_csv(out / "types_by_gen.csv", ["ndex", "pokemon_id", "name", "gen", "type1", "type2"], type_rows())

    cur_ab: dict[str, dict[str, str]] = defaultdict(dict)
    for r in R("pokemon_abilities"):
        cur_ab[r["pokemon_id"]][r["slot"]] = ability_name.get(r["ability_id"], "")
    past_ab: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for r in R("pokemon_abilities_past"):  # empty ability_id = that slot didn't exist yet (e.g. hidden before Gen 5)
        past_ab[(r["pokemon_id"], r["slot"])][int(r["generation_id"])] = ability_name.get(r["ability_id"], "")

    def ability_rows():
        for pid in pokemon:
            for g in range(max(3, intro_gen(pid)), 10):  # abilities started in Gen 3
                yield [*ids(pid), poke_name(pid), g] + [past_value(past_ab[(pid, s)], cur_ab[pid].get(s, ""), g) for s in ("1", "2", "3")]

    stats["abilities_by_gen"] = write_csv(out / "abilities_by_gen.csv",
                                          ["ndex", "pokemon_id", "name", "gen", "ability1", "ability2", "hidden_ability"], ability_rows())

    # --- Type chart per generation (only types that existed then)
    types = {r["id"]: r for r in R("types") if int(r["id"]) < 10000 and r["identifier"] != "stellar"}
    past_eff: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for r in R("type_efficacy_past"):
        past_eff[(r["damage_type_id"], r["target_type_id"])][int(r["generation_id"])] = r["damage_factor"]

    def chart_rows():
        for g in range(1, 10):
            live = [t for t in types if int(types[t]["generation_id"]) <= g]
            for r in R("type_efficacy"):
                a, d = r["damage_type_id"], r["target_type_id"]
                if a in live and d in live:
                    yield [g, type_name[a], type_name[d], int(past_value(past_eff[(a, d)], r["damage_factor"], g)) / 100]

    stats["type_chart_by_gen"] = write_csv(out / "type_chart_by_gen.csv", ["gen", "attacking", "defending", "multiplier"], chart_rows())

    # --- Moves per game (changes are recorded per version group)
    damage_class = E("move_damage_class_prose", "move_damage_class_id")
    target = E("move_target_prose", "move_target_id")
    effect = E("move_effect_prose", "move_effect_id", "short_effect")
    moves = {r["id"]: r for r in R("moves")}
    changes: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in R("move_changelog"):
        changes[r["move_id"]].append(r)
    cols = ["type_id", "power", "pp", "accuracy", "priority", "target_id", "effect_id", "effect_chance"]

    def move_at(mid: str, v: str) -> dict[str, str]:
        m = dict(moves[mid])
        for c in cols:  # the earliest change AFTER this game holds the value this game had
            later = [r for r in changes[mid] if r[c] and vg_order[r["changed_in_version_group_id"]] > vg_order[v]]
            if later:
                m[c] = min(later, key=lambda r: vg_order[r["changed_in_version_group_id"]])[c]
        return m

    def move_rows():
        for mid, base in moves.items():
            for v in vgs_sorted:
                if vg_gen[v] < int(base["generation_id"]):
                    continue
                m = move_at(mid, v)
                ty = type_name.get(m["type_id"], "")
                cat = damage_class.get(m["damage_class_id"], "")
                if vg_gen[v] <= 3 and cat in ("physical", "special") and ty != "Shadow":
                    cat = "physical" if ty in PHYSICAL_TYPES else "special"
                yield [mid, move_name.get(mid, base["identifier"]), vg_games[v], vg_gen[v], ty, cat, m["power"], m["pp"],
                       m["accuracy"], m["priority"], target.get(m["target_id"], ""), m["effect_chance"],
                       effect.get(m["effect_id"], "").replace("$effect_chance", m["effect_chance"] or "")]

    stats["moves_by_game"] = write_csv(out / "moves_by_game.csv",
        ["move_id", "name", "games", "gen", "type", "category", "power", "pp", "accuracy", "priority", "target",
         "effect_chance", "short_effect"], move_rows())
    eff_change = E("move_effect_changelog_prose", "move_effect_changelog_id", "effect")
    stats["move_effect_changes"] = write_csv(out / "move_effect_changes.csv", ["effect_id", "moves", "changed_in", "gen", "before"],
        ([r["effect_id"], ", ".join(move_name.get(m, "") for m, x in moves.items() if x["effect_id"] == r["effect_id"]),
          vg_games[r["changed_in_version_group_id"]], vg_gen[r["changed_in_version_group_id"]], eff_change.get(r["id"], "")]
         for r in R("move_effect_changelog")))

    # --- Learnsets, machines
    method = E("pokemon_move_method_prose", "pokemon_move_method_id")
    stats["learnsets"] = write_csv(out / "learnsets.csv",
        ["ndex", "pokemon_id", "pokemon", "games", "gen", "move", "method", "level", "mastery_level"],
        ([*ids(r["pokemon_id"]), poke_name(r["pokemon_id"]), vg_games[r["version_group_id"]], vg_gen[r["version_group_id"]],
          move_name.get(r["move_id"]), method.get(r["pokemon_move_method_id"]), r["level"] if r["level"] != "0" else "",
          r["mastery"]] for r in R("pokemon_moves")))
    stats["machines"] = write_csv(out / "machines.csv", ["games", "gen", "machine", "move"],
        ([vg_games[r["version_group_id"]], vg_gen[r["version_group_id"]], item_name.get(r["item_id"], f"#{r['machine_number']}"),
          move_name.get(r["move_id"])] for r in R("machines")))

    # --- Wild encounters (Gen 1-7 + Let's Go; PokeAPI has none for SwSh-era and later games)
    area = {r["id"]: r for r in R("location_areas")}
    slot = {r["id"]: r for r in R("encounter_slots")}
    enc_method = E("encounter_method_prose", "encounter_method_id")
    cond = E("encounter_condition_value_prose", "encounter_condition_value_id")
    conds: dict[str, list[str]] = defaultdict(list)
    for r in R("encounter_condition_value_map"):
        conds[r["encounter_id"]].append(cond.get(r["encounter_condition_value_id"], ""))

    def enc_rows():
        for r in R("encounters"):
            a, s = area[r["location_area_id"]], slot[r["encounter_slot_id"]]
            loc = location_name.get(a["location_id"], "")
            sub = area_name.get(a["id"], "")
            lv = r["min_level"] if r["min_level"] == r["max_level"] else f"{r['min_level']}-{r['max_level']}"
            yield [version_name.get(r["version_id"]), vg_gen[version_vg[r["version_id"]]], loc,
                   sub if sub and sub != loc else "", enc_method.get(s["encounter_method_id"]), "; ".join(sorted(conds[r["id"]])),
                   *ids(r["pokemon_id"]), poke_name(r["pokemon_id"]), lv, f"{s['rarity']}%" if s["rarity"] else ""]

    stats["encounters"] = write_csv(out / "encounters.csv",
        ["game", "gen", "location", "area", "method", "conditions", "ndex", "pokemon_id", "pokemon", "levels", "rarity"], enc_rows())
    stats["wild_held_items"] = write_csv(out / "wild_held_items.csv", ["ndex", "pokemon_id", "pokemon", "game", "item", "rarity"],
        ([*ids(r["pokemon_id"]), poke_name(r["pokemon_id"]), version_name.get(r["version_id"]), item_name.get(r["item_id"]), f"{r['rarity']}%"]
         for r in R("pokemon_items")))

    # --- Evolutions (method text from kb/evolution.py, the same wording the dossiers use)
    evo = Evolutions(api.dir)
    def evo_ids(sid: str, form_id: str) -> list[str]:  # a form named by the method (Alolan Raichu) or the species' default
        return ids(form_pokemon.get(form_id) or species_default[sid])

    stats["evolutions"] = write_csv(out / "evolutions.csv",  # introduced_in: the game a method first appeared in; it carries on
        ["from_ndex", "from_pokemon_id", "from", "to_ndex", "to_pokemon_id", "to", "method", "introduced_in"],
        ([*evo_ids(species[sid]["evolves_from_species_id"], r["required_pokemon_form_id"]),
          evo.name(species[sid]["evolves_from_species_id"], r["required_pokemon_form_id"]),
          *evo_ids(sid, r["evolved_pokemon_form_id"]), evo.name(sid, r["evolved_pokemon_form_id"]),
          evo.describe(r), vg_games.get(r["version_group_id"], "")]
         for sid, rs in evo.methods.items() for r in rs))

    # --- Items, abilities, natures, regional dex numbers
    cat = E("item_category_prose", "item_category_id")
    pocket = E("item_pocket_names", "item_pocket_id")
    item_pocket = {r["id"]: r["pocket_id"] for r in R("item_categories")}
    fling_eff = E("item_fling_effect_prose", "item_fling_effect_id", "effect")
    item_short = E("item_prose", "item_id", "short_effect")
    item_gen: dict[str, int] = {}
    for r in R("item_game_indices"):
        item_gen[r["item_id"]] = min(item_gen.get(r["item_id"], 99), int(r["generation_id"]))
    stats["items"] = write_csv(out / "items.csv",
        ["item_id", "name", "category", "pocket", "first_gen", "buy_price", "fling_power", "fling_effect", "short_effect"],
        ([i["id"], item_name.get(i["id"], i["identifier"]), cat.get(i["category_id"]), pocket.get(item_pocket.get(i["category_id"], "")),
          item_gen.get(i["id"], ""), i["cost"] if i["cost"] != "0" else "", i["fling_power"], fling_eff.get(i["fling_effect_id"], ""),
          flavor(item_short.get(i["id"], ""))] for i in R("items")))
    ab_short = E("ability_prose", "ability_id", "short_effect")
    ab_long = E("ability_prose", "ability_id", "effect")
    stats["abilities"] = write_csv(out / "abilities.csv", ["ability_id", "name", "generation", "is_main_series", "short_effect", "effect"],
        ([a["id"], ability_name.get(a["id"], a["identifier"]), a["generation_id"], a["is_main_series"],
          flavor(ab_short.get(a["id"], "")), flavor(ab_long.get(a["id"], ""))] for a in R("abilities")))
    ab_change = E("ability_changelog_prose", "ability_changelog_id", "effect")
    stats["ability_changes"] = write_csv(out / "ability_changes.csv", ["ability", "changed_in", "gen", "before"],
        ([ability_name.get(r["ability_id"]), vg_games[r["changed_in_version_group_id"]], vg_gen[r["changed_in_version_group_id"]],
          flavor(ab_change.get(r["id"], ""))] for r in R("ability_changelog")))
    stat_name = E("stat_names", "stat_id")
    nature = E("nature_names", "nature_id")
    flavor_name = E("contest_type_names", "contest_type_id", "flavor")  # Spicy, Dry, ... (natures' liked/disliked flavours)
    stats["natures"] = write_csv(out / "natures.csv", ["nature", "increases", "decreases", "likes", "dislikes"],
        ([nature.get(n["id"]), stat_name.get(n["increased_stat_id"]) if n["increased_stat_id"] != n["decreased_stat_id"] else "",
          stat_name.get(n["decreased_stat_id"]) if n["increased_stat_id"] != n["decreased_stat_id"] else "",
          flavor_name.get(n["likes_flavor_id"]) if n["likes_flavor_id"] != n["hates_flavor_id"] else "",
          flavor_name.get(n["hates_flavor_id"]) if n["likes_flavor_id"] != n["hates_flavor_id"] else ""] for n in R("natures")))
    dex = E("pokedex_prose", "pokedex_id")
    stats["dex_numbers"] = write_csv(out / "dex_numbers.csv", ["ndex", "species", "pokedex", "number"],
        ([r["species_id"], species_name.get(r["species_id"]), dex.get(r["pokedex_id"]), r["pokedex_number"]] for r in R("pokemon_dex_numbers")))

    # --- In-game text: Pokédex entries, move/item/ability descriptions. Identical text in several games -> one row.
    def grouped(table: str, key: str, game_col: str, names: dict[str, str], kind: str, by_vg: bool):
        texts: dict[tuple[str, str], list[str]] = defaultdict(list)
        for r in R(table):
            if r["language_id"] == EN:
                g = r[game_col]
                texts[(r[key], flavor(r["flavor_text"]))].append(vg_games[g] if by_vg else version_name.get(g, g))
        for (k, text), games in texts.items():
            yield [kind, k, names.get(k, k), ", ".join(dict.fromkeys(games)), text]

    def all_text():
        yield from grouped("pokemon_species_flavor_text", "species_id", "version_id", species_name, "pokemon", False)
        yield from grouped("move_flavor_text", "move_id", "version_group_id", move_name, "move", True)
        yield from grouped("item_flavor_text", "item_id", "version_group_id", item_name, "item", True)
        yield from grouped("ability_flavor_text", "ability_id", "version_group_id", ability_name, "ability", True)

    stats["flavor_text"] = write_csv(out / "flavor_text.csv", ["kind", "id", "name", "games", "text"], all_text())

    # No-data-lost checks: these tables are 1:1 with a raw table.
    for table, raw in (("learnsets", "pokemon_moves"), ("machines", "machines"), ("encounters", "encounters"),
                       ("wild_held_items", "pokemon_items"), ("dex_numbers", "pokemon_dex_numbers")):
        if stats[table] != len(R(raw)):
            log.warning("pokeapi: %s has %d rows but raw %s has %d", table, stats[table], raw, len(R(raw)))
    return stats


def main() -> dict[str, int]:
    raw = latest_snapshot("pokeapi")
    out = fresh_dir("pokeapi")
    stats = build(out, PokeAPI(raw / "csv"))
    log.info("pokeapi: %s", stats)
    finish(out, "pokeapi", raw, stats)
    return stats

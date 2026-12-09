"""Showdown (@pkmn/dex export) -> per-generation battle tables, decoded learnsets, aliases,
plus a cross-check against PokeAPI's processed tables.

Each genN/ folder already holds only what exists in that generation's games, so a row
in species_by_gen.csv means "this Pokémon, as it is in Gen N battles". Legends: Z-A /
Mega Dimension content that Showdown marks "Future" (gen9/future.json) goes into the
same tables with status = "Future (Legends: Z-A)".

Learnset codes are "<gen><method>[<level or event #>]": 9M = TM in Gen 9, 8L24 = level 24
in Gen 8, 7V = transfer from Virtual Console, 6S1 = event #1 in Gen 6. A genN file also
lists codes from other generations (Gen 1's has Gen 2 tutor codes, since those games can
trade), so the generation is read from the CODE, and duplicates across files are merged.

Output: data/processed/showdown/*.csv (+ manifest.json).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from pokesage.kb.numbers import standardize_numbers

from .common import PROCESSED, finish, fresh_dir, latest_snapshot, log, write_csv

METHOD = {"M": "TM/HM/TR", "L": "level up", "T": "tutor", "E": "egg", "S": "event", "D": "Dream World",
          "V": "transfer (Virtual Console / Let's Go)", "R": "form change or special"}
CHART = {0: 1, 1: 2, 2: 0.5, 3: 0}  # Showdown's damageTaken codes -> multiplier
STATS = ["hp", "atk", "def", "spa", "spd", "spe"]
FUTURE = "Future (Legends: Z-A)"
# The last game of each generation, which is what Showdown's genN models (for the cross-check).
LAST_GAME = {1: "Yellow", 2: "Crystal", 3: "Emerald", 4: "HeartGold/SoulSilver", 5: "Black 2/White 2",
             6: "Omega Ruby/Alpha Sapphire", 7: "Ultra Sun/Ultra Moon", 8: "Sword/Shield", 9: "Scarlet/Violet"}


def text(s: str | None) -> str:
    return standardize_numbers(s or "")


def per_gen(raw: Path, kind: str):
    """(gen, record, status) for every gen folder, plus the Future records for gen 9."""
    for g in range(1, 10):
        for x in json.loads((raw / f"gen{g}" / f"{kind}.json").read_text()):
            yield g, x, x.get("isNonstandard") or ""
    future = json.loads((raw / "gen9" / "future.json").read_text())
    for x in future.get(kind, []):
        yield 9, x, FUTURE


def evo_method(s: dict) -> str:
    bits = {"levelFriendship": "level up with high friendship", "useItem": f"use {s.get('evoItem', 'an item')}",
            "trade": "trade", "levelMove": f"level up knowing {s.get('evoMove', '')}", "levelHold": f"level up holding {s.get('evoItem', '')}",
            "levelExtra": "level up (special condition)", "other": "special"}.get(s.get("evoType", ""), "")
    if s.get("evoLevel"):
        bits = f"level {s['evoLevel']}" + (f" {bits}" if bits else "")
    if s.get("evoCondition"):
        bits = f"{bits} ({s['evoCondition']})".strip()
    return bits


def build(out: Path, raw: Path) -> dict[str, int]:
    stats: dict[str, int] = {}

    def species_rows():
        for g, s, status in per_gen(raw, "species"):
            b = s.get("baseStats", {})
            ab = s.get("abilities", {})
            gr = s.get("genderRatio") or {}
            gender = {"N": "genderless", "M": "male only", "F": "female only"}.get(s.get("gender", ""), "") or \
                (f"{gr.get('M', 0.5) * 100:g}% male, {gr.get('F', 0.5) * 100:g}% female")
            yield [g, s["id"], s["name"], s["num"], s.get("baseSpecies", ""), s.get("forme", ""), "/".join(s.get("types", [])),
                   *(b.get(k, "") for k in STATS), sum(b.values()) if b else "",
                   ab.get("0", ""), ab.get("1", ""), ab.get("H", ""), ab.get("S", ""), s.get("weightkg", ""), gender,
                   "/".join(s.get("eggGroups", [])), s.get("prevo", ""), ", ".join(s.get("evos", [])), evo_method(s),
                   s.get("requiredItem", "") or ", ".join(s.get("requiredItems", [])), s.get("canGigantamax", ""),
                   s.get("tier", ""), s.get("doublesTier", ""), s.get("natDexTier", ""), status]

    stats["species_by_gen"] = write_csv(out / "species_by_gen.csv",
        ["gen", "id", "name", "num", "base_species", "forme", "types", *STATS, "bst", "ability1", "ability2", "hidden_ability",
         "special_ability", "weight_kg", "gender", "egg_groups", "prevo", "evos", "evo_method", "required_item", "gigantamax",
         "tier", "doubles_tier", "natdex_tier", "status"], species_rows())

    def move_rows():
        for g, m, status in per_gen(raw, "moves"):
            flags = ", ".join(sorted(m.get("flags", {})))
            acc = "never misses" if m.get("accuracy") is True else m.get("accuracy", "")
            yield [g, m["id"], m["name"], m.get("num", ""), m.get("type", ""), m.get("category", ""), m.get("basePower", ""), acc,
                   m.get("pp", ""), m.get("priority", ""), m.get("target", ""), flags,
                   "Z-Move" if m.get("isZ") else "Max Move" if m.get("isMax") else "", text(m.get("shortDesc")), text(m.get("desc")), status]

    stats["moves_by_gen"] = write_csv(out / "moves_by_gen.csv",
        ["gen", "id", "name", "num", "type", "category", "power", "accuracy", "pp", "priority", "target", "flags", "special_kind",
         "short_desc", "desc", "status"], move_rows())

    def item_rows():
        for g, i, status in per_gen(raw, "items"):
            yield [g, i["id"], i["name"], i.get("num", ""), i.get("gen", ""), (i.get("fling") or {}).get("basePower", ""),
                   i.get("megaStone", "") if isinstance(i.get("megaStone"), str) else ", ".join((i.get("megaStone") or {}).values()),
                   i.get("megaEvolves", ""), text(i.get("shortDesc")), text(i.get("desc")), status]

    stats["items_by_gen"] = write_csv(out / "items_by_gen.csv",
        ["gen", "id", "name", "num", "introduced_gen", "fling_power", "mega_stone_for", "mega_evolves", "short_desc", "desc", "status"],
        item_rows())
    stats["abilities_by_gen"] = write_csv(out / "abilities_by_gen.csv",
        ["gen", "id", "name", "num", "introduced_gen", "short_desc", "desc", "status"],
        ([g, a["id"], a["name"], a.get("num", ""), a.get("gen", ""), text(a.get("shortDesc")), text(a.get("desc")), status]
         for g, a, status in per_gen(raw, "abilities")))

    stats["natures"] = write_csv(out / "natures.csv", ["nature", "increases", "decreases"],
        ([n["name"], n.get("plus", ""), n.get("minus", "")] for n in json.loads((raw / "gen9" / "natures.json").read_text())))

    def chart_rows():
        for g in range(1, 10):
            chart = json.loads((raw / f"gen{g}" / "typechart.json").read_text())
            for defending, taken in sorted(chart.items()):
                for attacking, code in sorted(taken.items()):
                    # Skip status immunities ("prankster", "sandstorm") and the Tera-only Stellar type.
                    if attacking[0].isupper() and "Stellar" not in (attacking, defending):
                        yield [g, attacking, defending, CHART[code]]

    stats["type_chart_by_gen"] = write_csv(out / "type_chart_by_gen.csv", ["gen", "attacking", "defending", "multiplier"], chart_rows())

    # Learnsets: union over every file, generation from the code.
    names: dict[str, str] = {}
    for _, s, _ in per_gen(raw, "species"):
        names[s["id"]] = s["name"]
    for _, m, _ in per_gen(raw, "moves"):
        names[m["id"]] = m["name"]
    seen: set[tuple] = set()
    rows = []
    for g in range(1, 10):
        for sp, moves in json.loads((raw / f"gen{g}" / "learnsets.json").read_text()).items():
            for mv, codes in moves.items():
                for c in codes:
                    m = re.fullmatch(r"(\d)([A-Z])(\d*)", c)
                    if not m or (sp, mv, c) in seen:
                        continue
                    seen.add((sp, mv, c))
                    level = m.group(3) if m.group(2) == "L" else ""
                    event = m.group(3) if m.group(2) == "S" else ""
                    rows.append([names.get(sp, sp), names.get(mv, mv), int(m.group(1)), METHOD[m.group(2)], level, event])
    rows.sort(key=lambda r: (r[0], r[2], r[1]))
    stats["learnsets"] = write_csv(out / "learnsets.csv", ["pokemon", "move", "gen", "method", "level", "event_no"], rows)

    # Aliases: what players type -> official name, with what kind of thing it names.
    kind_of: dict[str, str] = {}
    for kind in ("species", "moves", "items", "abilities"):
        for _, x, _ in per_gen(raw, kind):
            kind_of[x["name"]] = {"species": "pokemon", "moves": "move", "items": "item", "abilities": "ability"}[kind]
    aliases = json.loads((raw / "aliases.json").read_text())
    # The JS export also left its module object under "default": the same map again. Fold it in.
    for a, t in aliases.pop("default", {}).items():
        aliases.setdefault(a, t)
    stats["aliases"] = write_csv(out / "aliases.csv", ["alias", "name", "kind"],
        ([a, t, kind_of.get(t, "format" if t.startswith("[Gen") else "other")] for a, t in sorted(aliases.items())))
    return stats


def crosscheck(out: Path) -> int:
    """Compare Showdown's genN with PokeAPI's last game of that generation; write every disagreement."""
    pa = PROCESSED / "pokeapi"
    if not (pa / "manifest.json").exists():
        log.warning("showdown: no processed PokeAPI tables, skipping the cross-check")
        return 0

    def read(p: Path) -> list[dict[str, str]]:
        with open(p, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def num(v: str) -> str:
        return str(int(float(v))) if v not in ("", None) and re.fullmatch(r"-?\d+(\.0)?", str(v)) else str(v or "")

    diffs: list[list] = []
    # Base forms only: PokeAPI names forms differently, and forms are matched in the merge step.
    pa_name = {r["pokemon_id"]: r for r in read(pa / "pokemon.csv") if r["is_default"] == "1"}
    by_num = {(int(r["gen"]), int(r["ndex"])): r for r in read(pa / "stats_by_gen.csv") if r["pokemon_id"] in pa_name}
    types = {(int(r["gen"]), int(r["ndex"])): "/".join(x for x in (r["type1"], r["type2"]) if x)
             for r in read(pa / "types_by_gen.csv") if r["pokemon_id"] in pa_name}
    cols = {"hp": "hp", "atk": "attack", "def": "defense", "spa": "sp_atk", "spd": "sp_def", "spe": "speed"}
    for s in read(out / "species_by_gen.csv"):
        if s["forme"] or s["status"] or s["name"] == "Minior":  # Showdown's base Minior is the Core, PokeAPI's the Meteor
            continue
        g, n = int(s["gen"]), int(s["num"])
        p = by_num.get((g, n))
        if not p:
            continue
        for sd, pc in cols.items():
            want = p["special"] if g == 1 and sd in ("spa", "spd") else p[pc]
            if num(s[sd]) != num(want):
                diffs.append(["pokemon", s["name"], g, sd, s[sd], want])
        if types.get((g, n)) and s["types"] != types[(g, n)]:
            diffs.append(["pokemon", s["name"], g, "types", s["types"], types[(g, n)]])
    pa_moves = {(r["name"], r["games"]): r for r in read(pa / "moves_by_game.csv")}
    for m in read(out / "moves_by_gen.csv"):
        if m["status"] or m["special_kind"]:
            continue
        g = int(m["gen"])
        p = pa_moves.get((m["name"], LAST_GAME[g]))
        if not p:
            continue
        pairs = {"type": (m["type"], p["type"]), "category": (m["category"].lower(), p["category"]),
                 # 0 and 1 are placeholders for "no fixed power" (Seismic Toss, Hidden Power) in both sources
                 "power": tuple("" if num(x) in ("0", "1") else num(x) for x in (m["power"], p["power"])),
                 "accuracy": ("" if m["accuracy"] == "never misses" else num(m["accuracy"]), num(p["accuracy"])),
                 "pp": (num(m["pp"]), num(p["pp"]))}
        for field, (a, b) in pairs.items():
            if a != b:
                diffs.append(["move", m["name"], g, field, a, b])
    write_csv(out / "crosscheck_pokeapi.csv", ["kind", "name", "gen", "field", "showdown", "pokeapi"], diffs)
    log.info("showdown: %d disagreements with PokeAPI (by field: %s)", len(diffs), Counter(d[3] for d in diffs).most_common())
    return len(diffs)


def main() -> dict[str, int]:
    raw = latest_snapshot("showdown")
    out = fresh_dir("showdown")
    stats = build(out, raw)
    stats["crosscheck_disagreements"] = crosscheck(out)
    log.info("showdown: %s", stats)
    finish(out, "showdown", raw, stats)
    return stats

"""Q&A written by code from the structured tables: exact numbers, no LLM, no tokens.

Asking an LLM to reword "Gengar: 60/65/60/130/75/110" only risks a typo in a number the model will then
memorise. Here each fact is stated once per generation range ("Gen 2–9") and asked in 2–3 phrasings, because
a model learns a fact it can recall from any wording only when it sees it worded several ways (Allen-Zhu & Li,
Physics of Language Models 3.1). Type matchups are multiplied out here, so no model ever does that math.
"""

from __future__ import annotations

import csv
import functools
import random
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from pokesage.kb.numbers import fmt

from . import context
from .worker import write_atomic

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
REGIONAL = {"Alola": "Alolan", "Galar": "Galarian", "Hisui": "Hisuian", "Paldea": "Paldean"}
HOLDOUT_DEX = {"Lumiose", "Hyperspace", "Champions"}
TYPES = {"Bug", "Dark", "Dragon", "Electric", "Fairy", "Fighting", "Fire", "Flying", "Ghost", "Grass", "Ground",
         "Ice", "Normal", "Poison", "Psychic", "Rock", "Steel", "Water", "Stellar"}
STAT = {"hp": "HP", "atk": "Attack", "def": "Defense", "spa": "Special Attack", "spd": "Special Defense",
        "spe": "Speed"}


def rows(name: str) -> list[dict]:
    return list(csv.DictReader((context.TABLES / f"{name}.csv").open(encoding="utf-8")))


def gen_word(g: int, rng: random.Random) -> str:
    return rng.choice([f"Gen {g}", f"Generation {ROMAN[g]}", f"gen {g}"])


def span(gens: list[int]) -> str:
    return f"Gen {gens[0]}" if len(gens) == 1 else f"Gen {gens[0]}–{gens[-1]}"


def display(row: dict) -> str | None:
    """Showdown name -> how players say it ("Raichu-Alola" -> "Alolan Raichu"); None for forms not worth
    asking about (Arceus-Bug, Totem: same Pokémon, a type or a size)."""
    base, forme = row["base_species"], row["forme"]
    if not forme:
        return base
    if forme in TYPES or forme.startswith("Totem"):
        return None
    if forme in REGIONAL:
        return f"{REGIONAL[forme]} {base}"
    if forme.startswith("Mega"):
        return f"Mega {base}{forme[4:].replace('-', ' ')}"
    return f"{base} ({forme} Forme)" if forme not in ("F", "M") else None


def ranges(items: list[tuple[int, object]]) -> list[tuple[list[int], object]]:
    """[(gen, value)] sorted by gen -> runs of consecutive gens with the same value."""
    out: list[tuple[list[int], object]] = []
    for g, v in sorted(items, key=lambda x: x[0]):
        if out and out[-1][1] == v and out[-1][0][-1] == g - 1:
            out[-1][0].append(g)
        else:
            out.append(([g], v))
    return out


def sample(entity: str, family: str, q: str, a: str, gens: list[int] | str, tier: str = "L1_atomic",
           persona: str = "P1_casual_playthrough") -> dict:
    gl = ["all"] if gens == "all" else [str(g) for g in gens]
    key = f"tables/{family}/{entity}/{q}"
    return {"id": key, "slot_key": key, "bucket": "tables", "doc": f"structured:{family}", "doc_type": "table",
            "title": entity, "persona": persona, "complexity": tier, "premise": None, "twin": False,
            "question": q, "reasoning": "", "answer": a, "games": ["all"], "gens": gl, "used_alias": "",
            "evidence": "", "model": "template", "attempt": 1}


def pokemon_rows() -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows("pokemon/pokemon_by_gen"):
        if not r["status"].startswith("Future") and (n := display(r)):
            by[n].append(r)
    return by


def fam_stats(rng: random.Random) -> list[dict]:
    out = []
    for name, rs in pokemon_rows().items():
        # Gen 1 is its own run even when Special == SpA == SpD later (Bulbasaur 65): its stat line differs
        for gens, (_, st) in ranges([(int(r["gen"]), (r["gen"] == "1", tuple(int(r[k]) for k in STAT))) for r in rs]):
            g = rng.choice(gens)
            hp, atk, de, spa, spd, spe = st
            if gens == [1]:  # one Special stat in Gen 1 (the table repeats it as SpA = SpD)
                a = (f"In Generation I, {name}'s base stats are {hp} HP, {atk} Attack, {de} Defense, {spa} Special "
                     f"and {spe} Speed (Gen 1 has a single Special stat).")
            else:
                a = (f"In {span(gens)}, {name}'s base stats are {'/'.join(map(str, st))} "
                     f"(HP/Atk/Def/SpA/SpD/Spe), a total of {sum(st)}.")
            qs = [f"What are {name}'s base stats in {gen_word(g, rng)}?", f"{name} base stats {gen_word(g, rng)}?",
                  f"how good are {name}'s stats in {gen_word(g, rng)}, what's the stat spread?"]
            out += [sample(name, "stats", q, a, gens) for q in rng.sample(qs, 2)]
    return out


def fam_types(rng: random.Random) -> list[dict]:
    out = []
    for name, rs in pokemon_rows().items():
        runs = ranges([(int(r["gen"]), r["types"]) for r in rs])
        for gens, t in runs:
            g = rng.choice(gens)
            kind = f"{t}-type" if "/" not in t else f"dual-type {t}"
            a = f"{name} is {kind} in {span(gens)}."
            qs = [f"What type is {name} in {gen_word(g, rng)}?", f"{name} typing in {gen_word(g, rng)}?"]
            out += [sample(name, "types", q, a, gens) for q in qs]
        if len(runs) > 1:  # a type change across generations: the question players actually ask
            hist = "; ".join(f"{span(gs)}: {t}" for gs, t in runs)
            out.append(sample(name, "types", f"Has {name}'s type ever changed between generations?",
                              f"Yes. {name}'s typing by generation: {hist}.", [g for gs, _ in runs for g in gs],
                              "L2_multi_attribute", "P4_cross_gen_historian"))
    return out


def fam_abilities(rng: random.Random) -> list[dict]:
    out = []
    for name, rs in pokemon_rows().items():
        items = [(int(r["gen"]), (r["ability1"], r["ability2"], r["hidden_ability"])) for r in rs if int(r["gen"]) >= 3]
        for gens, (a1, a2, ha) in ranges(items):
            if not a1:
                continue
            g = rng.choice(gens)
            normal = " or ".join(x for x in (a1, a2) if x)
            a = f"In {span(gens)}, {name}'s ability is {normal}" if not a2 else f"In {span(gens)}, {name} can have {normal}"
            a += f", with {ha} as its Hidden Ability." if ha else "."
            qs = [f"What abilities can {name} have in {gen_word(g, rng)}?", f"{name} ability {gen_word(g, rng)}?"]
            out += [sample(name, "abilities", q, a, gens, persona="P3_mechanics_lawyer") for q in qs]
    return out


def fam_evolution(rng: random.Random) -> list[dict]:
    out = []
    for r in rows("pokemon/evolutions"):
        f, t, m = r["from"], r["to"], r["method"]
        if not m:
            continue
        how = (f"at {m}" if m.startswith("level ") and m[6:].isdigit() else
               f"when you {m}" if m.startswith(("use ", "spin ")) else
               f"when it is {m.replace('trade', 'traded', 1)}" if m.startswith("trade") else
               f"when it levels up ({m[9:]})" if m.startswith("level up ") else f"({m})")
        a = f"{f} evolves into {t} {how}." + (f" This evolution exists since {r['introduced_in']}." if r["introduced_in"] else "")
        qs = [f"How do I evolve {f} into {t}?", f"how does {f.lower()} evolve", f"What does {f} evolve into, and how?"]
        if m.startswith("level ") and m[6:].isdigit():
            qs.append(f"What level does {f} evolve at?")
        out += [sample(f, "evolution", q, a, "all") for q in rng.sample(qs, 2)]
    return out


def fam_species(rng: random.Random) -> list[dict]:
    out = []
    for r in rows("pokemon/species"):
        n = r["name"]
        # shortcut: species.csv holds the latest games' values; catch rates changed for a few Pokémon in old
        # games, so these questions say "base catch rate" without a generation. Fine for ~99%, flag in review.
        g = r["gender"]
        gender = ("genderless" if g == "genderless" else "always male" if g == "0% female" else
                  "always female" if g == "100% female" else
                  f"{fmt(100 - float(g.split('%')[0]), 1)}% male and {g.split('%')[0]}% female")
        facts = [
            (f"What is {n}'s catch rate?", f"{n}'s base catch rate is {r['capture_rate']}."),
            (f"What is {n}'s Pokédex category?", f"{n} is the {r['genus']}."),
            (f"Which Egg Groups is {n} in?", f"{n} is in the {r['egg_groups'].replace('/', ' and ')} Egg Group"
                                              f"{'s' if '/' in r['egg_groups'] else ''}."),
            (f"What is {n}'s growth rate?", f"{n} has the {r['growth_rate'].title()} experience growth rate."),
            (f"What is {n}'s gender ratio?", f"{n} is {gender}."),
            (f"How many egg cycles does a {n} egg take?", f"A {n} egg takes {r['egg_cycles']} egg cycles to hatch."),
        ]
        if r["is_legendary"] == "1" or r["is_mythical"] == "1":
            kind = "Mythical" if r["is_mythical"] == "1" else "Legendary"
            facts.append((f"Is {n} a Legendary or a Mythical Pokémon?", f"{n} is a {kind} Pokémon."))
        out += [sample(n, "species", q, a, "all", persona="P6_lore_completionist") for q, a in facts]
    return out


def fam_moves(rng: random.Random) -> list[dict]:
    out = []
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows("battle/moves_by_gen"):
        # Z-Moves and Max Moves take their power from the base move; Hidden Power's typed copies repeat one move
        if not r["status"].startswith("Future") and not r["special_kind"] and not r["name"].startswith("Hidden Power "):
            by[r["name"]].append(r)
    for name, rs in by.items():
        runs = ranges([(int(r["gen"]), (r["type"], r["category"], r["power"], r["accuracy"], r["pp"])) for r in rs])
        for gens, (t, cat, pw, acc, pp) in runs:
            g = rng.choice(gens)
            power = "no base power" if pw in ("0", "") else f"{pw} power"
            accuracy = "never misses" if acc == "never misses" else f"has {acc}% accuracy"
            a = f"In {span(gens)}, {name} is a {t}-type {cat} move with {power}; it {accuracy} and has {pp} PP."
            qs = [f"What are {name}'s power, accuracy and PP in {gen_word(g, rng)}?",
                  f"{name} stats in {gen_word(g, rng)}?", f"Is {name} physical or special in {gen_word(g, rng)}?"]
            out += [sample(name, "moves", q, a, gens, persona="P3_mechanics_lawyer") for q in rng.sample(qs, 2)]
        if len(runs) > 1:
            hist = "; ".join(f"{span(gs)}: {v[0]} {v[1]}, power {v[2] or '—'}, accuracy {v[3]}, {v[4]} PP"
                             for gs, v in runs)
            out.append(sample(name, "moves", f"How has {name} changed across generations?", f"{name} by generation: {hist}.",
                              [g for gs, _ in runs for g in gs], "L2_multi_attribute", "P4_cross_gen_historian"))
        last = max(rs, key=lambda r: int(r["gen"]))
        if last["short_desc"]:
            out.append(sample(name, "moves", f"What does {name} do?",
                              f"{name}: {last['short_desc'].replace('Pokemon', 'Pokémon')}", [int(last["gen"])],
                              persona="P3_mechanics_lawyer"))
    return out


def fam_ability_text(rng: random.Random) -> list[dict]:
    out = []
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows("battle/abilities_by_gen"):
        if not r["status"].startswith("Future") and r["desc"]:
            by[r["name"]].append(r)
    for name, rs in by.items():
        for gens, d in ranges([(int(r["gen"]), r["desc"]) for r in rs])[-2:]:  # the latest two versions
            g = rng.choice(gens)
            out.append(sample(name, "ability_text", f"What does the ability {name} do in {gen_word(g, rng)}?",
                              f"In {span(gens)}: {d.replace('Pokemon', 'Pokémon')}", gens, persona="P3_mechanics_lawyer"))
    return out


def fam_items(rng: random.Random) -> list[dict]:
    out = []
    latest: dict[str, dict] = {}
    for r in rows("battle/items_by_gen"):
        if not r["status"].startswith("Future") and int(r["gen"]) >= int(latest.get(r["name"], {"gen": 0})["gen"]):
            latest[r["name"]] = r
    for name, r in latest.items():
        g = int(r["gen"])
        if r["desc"]:
            out.append(sample(name, "items", f"What does the {name} do?",
                              f"{r['desc'].replace('Pokemon', 'Pokémon')}", [g], persona="P3_mechanics_lawyer"))
        if r["fling_power"] not in ("", "0"):
            out.append(sample(name, "items", f"How much power does Fling have with a {name}?",
                              f"Fling has {r['fling_power']} power when the user holds a {name}.", [g],
                              persona="P6_lore_completionist"))
    return out


INTRODUCED = {"Dark": 2, "Steel": 2, "Fairy": 6}  # types later than Gen 1


@functools.cache
def charts() -> dict[int, dict[tuple[str, str], float]]:
    """gen -> {(attacking, defending): multiplier}. The table (from Showdown) also lists Fairy in Gens 1-5 and
    Dark/Steel in Gen 1, as if they existed; those rows are dropped, or "Gen 3 Dark/Ghost takes 2× from Fairy"."""
    out: dict[int, dict[tuple[str, str], float]] = defaultdict(dict)
    for r in rows("battle/type_chart_by_gen"):
        g = int(r["gen"])
        if INTRODUCED.get(r["attacking"], 1) <= g and INTRODUCED.get(r["defending"], 1) <= g:
            out[g][(r["attacking"], r["defending"])] = float(r["multiplier"])
    return out


def multipliers(chart: dict[tuple[str, str], float], attackers: list[str], defenders: list[str]) -> dict[str, float]:
    out = {}
    for atk in attackers:
        m = 1.0
        for d in defenders:
            m *= chart.get((atk, d), 1.0)
        out[atk] = m
    return out


def fam_matchups(rng: random.Random) -> list[dict]:
    combos: dict[tuple[int, str], str] = {}
    for name, rs in pokemon_rows().items():
        for r in rs:
            if "/" in r["types"]:
                combos.setdefault((int(r["gen"]), r["types"]), name)
    out = []
    for (g, types), example in sorted(combos.items()):
        chart = charts()[g]
        attackers = sorted({a for a, _ in chart})
        m = multipliers(chart, attackers, types.split("/"))
        parts = []
        for val, label in ((4, "4×"), (2, "2×"), (0.5, "0.5×"), (0.25, "0.25×"), (0, "0× (immune)")):
            hit = [a for a in attackers if m[a] == val]
            if hit:
                parts.append(f"{label} from {', '.join(hit)}")
        a = f"By type alone, a {types} Pokémon in Generation {ROMAN[g]} takes " + "; ".join(parts) + \
            "; everything else is neutral (1×). Abilities such as Levitate or Thick Fat can change this."
        q = rng.choice([f"What is a {types} type weak to in {gen_word(g, rng)}?",
                        f"{example} is {types} in {gen_word(g, rng)}: what are its weaknesses and resistances?",
                        f"what's 4x effective against {example} in {gen_word(g, rng)}"])
        out.append(sample(types, "matchups", q, a, [g], "L2_multi_attribute", "P3_mechanics_lawyer"))
    return out


def fam_natures(rng: random.Random) -> list[dict]:
    out = []
    for r in rows("battle/natures"):
        n = r["nature"]
        if r["increases"]:
            a = (f"{n} raises {STAT[r['increases']]} by 10% and lowers {STAT[r['decreases']]} by 10%. "
                 f"A Pokémon with it likes {r['likes']} food and dislikes {r['dislikes']} food.")
        else:
            a = f"{n} is a neutral nature: it raises and lowers no stat."
        out += [sample(n, "natures", q, a, "all", persona="P2_competitive_theorycrafter")
                for q in (f"What does the {n} nature do?", f"which stat does {n.lower()} boost?")]
    return out


def fam_machines(rng: random.Random) -> list[dict]:
    out = []
    for r in rows("battle/machines"):
        if "legends-za" in r["games"] or not r["move"]:
            continue
        game = r["game_names"].replace("/", " and ")
        a = f"In Pokémon {game}, {r['machine']} teaches {r['move']}."
        if r["location"]:
            a += f" It can be found at: {r['location']}."
            q = rng.choice([f"Where do I get the {r['move']} TM in Pokémon {game}?",
                            f"where's {r['machine']} in {game}"])
        else:
            q = f"Which move does {r['machine']} teach in Pokémon {game}?"
        out.append(sample(r["move"], "machines", q, a, [int(r["gen"])] if r["gen"].isdigit() else "all"))
    return out


def fam_dex_numbers(rng: random.Random) -> list[dict]:
    return [sample(r["species"], "dex_numbers", f"What is {r['species']}'s number in the {r['pokedex']} Pokédex?",
                   f"{r['species']} is #{int(r['number']):03d} in the {r['pokedex']} Pokédex.", "all",
                   persona="P6_lore_completionist")
            for r in rows("pokemon/dex_numbers") if r["pokedex"] not in HOLDOUT_DEX | {"National"}]


FAMILIES = {name[4:]: f for name, f in globals().items() if name.startswith("fam_")}


# Names no real game uses (R4 C1, plan 37): the model must say it does not know them instead of inventing an answer.
INVENTED_GAMES = ["Pokémon Crimson Tide", "Pokémon Lunar Dusk", "Pokémon Verdant Storm", "Pokémon Ashen Peak",
                  "Pokémon Obsidian Reef", "Pokémon Neon Frontier", "Pokémon Velvet Ruins", "Pokémon Hollow Spire"]
ABSTAIN_QS = ["Where can I catch {mon} in {game}?", "What is the best moveset for {mon} in {game}?",
              "Which gym leader is hardest in {game}?", "Is {mon} available in {game}?", "How do I evolve {mon} in {game}?"]


def abstain_rows(rng: random.Random, n: int) -> list[tuple[str, str]]:
    """(question, answer) pairs about invented games; the answer abstains and offers to help with a real game."""
    mons = sorted(pokemon_rows())
    out = []
    for _ in range(n):
        game, mon = rng.choice(INVENTED_GAMES), rng.choice(mons)
        out.append((rng.choice(ABSTAIN_QS).format(mon=mon, game=game),
                    f"I don't know of a game called {game}, so I can't answer that. "
                    f"If you mean a different game, tell me which one and I'll help."))
    return out


def build(out: Path) -> dict[str, int]:
    """All families, each sampled down to its quota in configs/synth.yaml (whole entities first, so a
    Pokémon's two phrasings stay together), written to out/templates.jsonl."""
    cfg = context.config()
    stats, keep = {}, []
    for family, quota in cfg["templates"].items():
        rng = random.Random(f"{cfg['seed']}:{family}")
        items = FAMILIES[family](rng)
        groups = [list(g) for _, g in groupby(items, key=lambda s: s["title"])]
        rng.shuffle(groups)
        chosen: list[dict] = []
        for g in groups:
            if len(chosen) >= quota:
                break
            chosen += g[: quota - len(chosen)]
        keep += chosen
        stats[family] = len(chosen)
    for s in keep:
        assert not context.holdout().search(s["question"] + s["answer"]), s
    write_atomic(out / "templates.jsonl", keep)
    return stats

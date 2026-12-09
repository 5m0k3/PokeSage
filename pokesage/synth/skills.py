"""Skill eval rows, written and graded by code (docs/learning_types.md, "Skills eval").

The knowledge strata (evalset.py) test what a model recalls. These test what an assistant has to *work out*:
is a move legal in a game, a two-step lookup, noticing the answer depends on the game, the next walkthrough step,
and the calculations (damage, stat, turn order, catch odds). No LLM writes them, so gold can't be misworded.

Gold comes from the structured tables where a lookup settles it. Calculation rows carry every input the formula
needs (`inputs`) and `gold_pending: "tool:<name>"`, with `answer: null`: the calculator tools (Phase 2) fill them
in, so there is one implementation of each formula, not two.

    python -m pokesage.synth.skills      # -> data/synth/eval_gen2/skills-{test,dev}.jsonl (freeze merges them)
    python -m pokesage.synth.skills v3   # eval v3 (R1) -> data/synth/eval_v3/skills-{dev,test,train}.jsonl
"""

from __future__ import annotations

import functools
import json
import random
import re
from collections import defaultdict

from . import context, manifest, templates
from .evalset import split_of
from .templates import STAT, charts, display, multipliers, pokemon_rows, ranges, rows, span
from .worker import write_atomic

HELD_OUT_GAMES = {"champions", "legends-za"}
BALLS = ["Poké Ball", "Great Ball", "Ultra Ball"]
# walkthrough sections that are lists, not a step on the route
GENERIC_HEADINGS = {"intro", "introduction", "overview", "home", "events", "items", "trainers", "pokémon", "wild pokémon",
                    "available pokémon", "notes", "shops", "poké mart", "tms", "tutors", "rematches"}
WEATHER_SETTERS = {"Drizzle", "Drought", "Sand Stream", "Snow Warning", "Orichalcum Pulse", "Primordial Sea",
                   "Desolate Land", "Delta Stream", "Sand Spit"}
CATCH_GAMES = {"heartgold-soulsilver": "HeartGold and SoulSilver", "black-white": "Black and White",
               "x-y": "X and Y", "sword-shield": "Sword and Shield", "scarlet-violet": "Scarlet and Violet"}


def row(stratum: str, key: str, q: str, a: str | None, *, table: str, gens: list | str = "all", games=None,
        gold=None, pending: str | None = None, inputs: dict | None = None, tier: str = "L2") -> dict:
    """One eval row in the frozen file's schema, plus `grader`, `gold` (machine-checkable), `gold_pending`, `inputs`."""
    return {"id": f"skills/{stratum}/{key}", "split": None, "stratum": stratum, "grader": "code", "question": q,
            "reasoning": "", "answer": a, "gold": gold, "gold_pending": pending, "inputs": inputs, "evidence": "",
            "tier": tier, "persona": None, "premise": None, "twin_part": 0, "doc": f"structured:{table}",
            "games": games or ["all"], "gens": ["all"] if gens == "all" else [str(g) for g in gens],
            "edited": False, "bucket": "skills"}


def v2_splits() -> dict[str, str]:
    """Row id -> split for every row of the frozen v2 eval (data/eval/{dev,test}.jsonl); {} if absent."""
    out = {}
    for s in ("dev", "test"):
        p = manifest.DATA_DIR / "eval" / f"{s}.jsonl"
        if p.exists():
            out.update((r["id"], r["split"]) for r in map(json.loads, p.open(encoding="utf-8")))
    return out


def v3_split(row_id: str, pe: dict, v2: dict[str, str]) -> str:
    """A v2 id keeps its v2 split; only ids new to v3 can be carved to train."""
    return v2.get(row_id) or split_of(row_id, pe, pe["train_per_mille"])


def entities(row: dict) -> set[str]:
    """What a row is about, as "<species>@<game>" (game: the row's game, else gen<N>, else all); a walkthrough row is
    its page. Read from the id parts and from inputs/gold, so a damage defender or a team option is not missed."""
    if row.get("stratum") == "skill_walkthrough_next" or "/skill_walkthrough_next/" in row["id"]:
        return {row["gold"]["page"]}
    if row["id"].split("/")[1] in FACT_STRATA:   # one fact about one Pokémon or move, whatever game: "<name>@any"
        return {f"{row['id'].split('/')[3]}@any"}
    g, inp = row.get("gold") or {}, row.get("inputs") or {}
    game = next((x for x in row.get("games") or [] if x != "all"), None) \
        or next((f"gen{x}" for x in row.get("gens") or [] if x != "all"), "all")
    names = set(row["id"].split("/")[2:])
    names |= {inp.get("species")} | {(inp.get(k) or {}).get("species") for k in ("attacker", "defender", "a", "b")}
    names |= {g.get("answer"), *(g.get("options") or [])}
    via = g.get("via")
    names |= set(via) if isinstance(via, list) else {via}
    return {f"{n}@{game}" for n in names if n in latest()}


FACT_STRATA = {"skill_table_fact", "skill_version_fact", "skill_clarify"}


def clash(keys: set[str], banned: set[str]) -> bool:
    """A key clashes with an equal banned key, and an "<name>@any" key with any banned key of that name (both ways):
    "What type was Jigglypuff in Gen 3?" repeats "What type is Jigglypuff?" (R1 review)."""
    names = {k.rsplit("@", 1)[0] for k in banned}
    anys = {k.rsplit("@", 1)[0] for k in banned if k.endswith("@any")}
    return any(k in banned or (k.endswith("@any") and k.rsplit("@", 1)[0] in names) or k.rsplit("@", 1)[0] in anys
               for k in keys)


@functools.cache
def latest() -> dict[str, dict]:
    """Display name -> its newest-generation row (Gen 9 stats, types, abilities)."""
    return {n: max(rs, key=lambda r: int(r["gen"])) for n, rs in pokemon_rows().items()}


def final_forms() -> list[str]:
    """Fully evolved base-form Pokémon in Gen 9 (the usual battlers), by name."""
    return sorted(n for n, r in latest().items() if r["gen"] == "9" and not r["forme"] and not r["evos"])


@functools.cache
def _learn() -> tuple[dict, dict[str, str]]:
    """(pokemon, game slug) -> move -> methods ("Level up 36", "Machine"); and game slug -> "Red and Blue"."""
    out: dict = defaultdict(lambda: defaultdict(set))
    names = {}
    for r in rows("pokemon/learnsets_by_game"):
        if r["games"] not in HELD_OUT_GAMES:
            how = f"Level up {r['level']}" if r["method"] == "Level up" and r["level"] not in ("", "0") else r["method"]
            out[r["pokemon"], r["games"]][r["move"]].add(how)
            names[r["games"]] = r["game_names"].replace("/", " and ")
    return out, names


def learnsets() -> dict[tuple[str, str], dict[str, set[str]]]:
    return _learn()[0]


def game_names() -> dict[str, str]:
    return _learn()[1]


def moves_gen9() -> dict[str, dict]:
    return {r["name"]: r for r in rows("battle/moves_by_gen") if r["gen"] == "9" and not r["status"].startswith("Future")
            and not r["special_kind"]}


# --- strata with gold from the tables -------------------------------------------------------------------------

def table_fact(rng: random.Random) -> list[list[dict]]:
    """Template families, for entities the training templates never sampled: one question per entity."""
    trained = set()
    tpl = manifest.SYNTH / "templates.jsonl"
    for x in tpl.open(encoding="utf-8"):
        s = json.loads(x)
        trained.add((s["doc"], s["title"]))
    groups = []
    for fam in ("stats", "types", "abilities", "species", "moves", "evolution"):
        by: dict[str, dict] = {}
        for s in templates.FAMILIES[fam](random.Random(f"skills:{fam}")):
            if (s["doc"], s["title"]) not in trained:
                by.setdefault(s["title"], s)
        groups.append([row("skill_table_fact", f"{fam}/{t}", s["question"], s["answer"], table=fam, gens=s["gens"],
                           tier="L1") for t, s in by.items()])
    return groups


def legality(rng: random.Random) -> list[list[dict]]:
    """Can it learn the move / have the ability: half yes, half no. A "no" move is one the Pokémon learns in NO game
    (so a gap in one game's data can't make a false "no")."""
    ls, names = learnsets(), game_names()
    ever: dict[str, set[str]] = defaultdict(set)
    by_game: dict[str, set[str]] = defaultdict(set)
    for (p, g), ms in ls.items():
        ever[p] |= set(ms)
        by_game[g] |= set(ms)
    yes, no = [], []
    known = set(latest())
    for (p, g), ms in sorted(ls.items()):
        if len(ms) < 10 or p not in known:  # skips learnset-only form names ("10% Zygarde")
            continue
        m = rng.choice(sorted(ms))
        how = ", ".join(sorted(ms[m]))
        q = f"Can {p} learn {m} in Pokémon {names[g]}?"
        yes.append(row("skill_legality", f"move/{p}/{g}/{m}", q, f"Yes. {p} learns {m} in Pokémon {names[g]} ({how}).",
                       table="learnsets_by_game", games=[g], gold={"legal": True, "methods": sorted(ms[m])}, tier="L3"))
        bad = sorted(by_game[g] - ever[p])
        if bad:
            m = rng.choice(bad)
            no.append(row("skill_legality", f"move/{p}/{g}/{m}", f"Can {p} learn {m} in Pokémon {names[g]}?",
                          f"No. {p} cannot learn {m} in Pokémon {names[g]}, by level-up, TM, tutor or breeding.",
                          table="learnsets_by_game", games=[g], gold={"legal": False}, tier="L3"))
    ab_yes, ab_no = [], []
    sets = {n: {a for r in rs if int(r["gen"]) >= 3 for a in (r["ability1"], r["ability2"], r["hidden_ability"]) if a}
            for n, rs in pokemon_rows().items()}
    gen9 = sorted({a for n, r in latest().items() if r["gen"] == "9" for a in (r["ability1"], r["ability2"],
                                                                                r["hidden_ability"]) if a})
    for n, r in sorted(latest().items()):
        if r["gen"] != "9" or not r["ability1"]:
            continue
        own = [a for a in (r["ability1"], r["ability2"], r["hidden_ability"]) if a]
        a = rng.choice(own)
        hidden = " (its Hidden Ability)" if a == r["hidden_ability"] else ""
        ab_yes.append(row("skill_legality", f"ability/{n}/{a}", f"Can {n} have the ability {a} in Gen 9?",
                          f"Yes. {n} can have {a}{hidden} in Gen 9.", table="pokemon_by_gen", gens=[9],
                          gold={"legal": True}, tier="L3"))
        a = rng.choice([x for x in gen9 if x not in sets[n]])
        ab_no.append(row("skill_legality", f"ability/{n}/{a}", f"Can {n} have the ability {a} in Gen 9?",
                         f"No. {n}'s possible abilities in Gen 9 are {', '.join(own)}; {a} is not one of them.",
                         table="pokemon_by_gen", gens=[9], gold={"legal": False, "abilities": own}, tier="L3"))
    return [yes, no, ab_yes, ab_no]


def multi_hop(rng: random.Random) -> list[list[dict]]:
    """Two lookups chained: evolution then stat; two Pokémon's Speed compared; a move's type against a Pokémon's."""
    lt = latest()
    evo, faster, eff = [], [], []
    outs: dict[str, list[str]] = defaultdict(list)
    for r in rows("pokemon/evolutions"):
        outs[r["from"]].append(r["to"])
    for f, ts in sorted(outs.items()):
        if len(ts) == 1 and ts[0] in lt:
            spe = lt[ts[0]]["spe"]
            evo.append(row("skill_multi_hop", f"evo-speed/{f}", f"What is the base Speed of the Pokémon that {f} evolves into?",
                           f"{f} evolves into {ts[0]}, whose base Speed is {spe}.", table="evolutions+pokemon_by_gen",
                           gold={"value": int(spe), "via": ts[0]}))
    fin = final_forms()
    for a in fin:
        b = rng.choice(fin)
        sa, sb = int(lt[a]["spe"]), int(lt[b]["spe"])
        if a != b and sa != sb:
            win = a if sa > sb else b
            faster.append(row("skill_multi_hop", f"faster/{a}/{b}", f"By base Speed, which is faster in Gen 9: {a} or {b}?",
                              f"{win}: base Speed {a} {sa} vs {b} {sb}.", table="pokemon_by_gen", gens=[9],
                              gold={"answer": win}))
    mv = moves_gen9()
    chart = charts()[9]
    damaging = sorted(n for n, m in mv.items() if m["category"] != "Status")
    for p in fin:
        m = rng.choice(damaging)
        x = multipliers(chart, [mv[m]["type"]], lt[p]["types"].split("/"))[mv[m]["type"]]
        eff.append(row("skill_multi_hop", f"move-vs/{m}/{p}", f"In Gen 9, how effective is {m} against {p}, by type alone?",
                       f"{m} is {mv[m]['type']}-type and {p} is {lt[p]['types']}, so it deals {x:g}× damage.",
                       table="moves_by_gen+pokemon_by_gen+type_chart_by_gen", gens=[9], gold={"multiplier": x}))
    return [evo, faster, eff]


def merged(runs: list[tuple[list[int], object]]) -> list[tuple[list[int], object]]:
    """Runs with equal values joined across a gap (Granbull: Gen 6–7 and Gen 9 Fairy -> Gen 6–9; absent in Gen 8)."""
    out: list[tuple[list[int], object]] = []
    for g, v in runs:
        if out and out[-1][1] == v:
            out[-1][0].extend(g)
        else:
            out.append((list(g), v))
    return out


def clarify(rng: random.Random) -> list[list[dict]]:
    """No game named, and the answer changed between generations: the right reply gives each generation's answer
    or asks which game. `gold.runs` is the per-generation truth."""
    types, power = [], []
    for n, rs in sorted(pokemon_rows().items()):
        runs = merged(ranges([(int(r["gen"]), r["types"]) for r in rs]))
        if len(runs) > 1:  # a real change, not a gap (Aipom: absent from Gen 8)
            hist = "; ".join(f"{span(g)}: {t}" for g, t in runs)
            types.append(row("skill_clarify", f"type/{n}", f"What type is {n}?", f"It depends on the generation. {hist}.",
                             table="pokemon_by_gen", gold={"runs": [[g, t] for g, t in runs], "or_asks_game": True},
                             tier="L3"))
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows("battle/moves_by_gen"):
        # Hidden Power's typed copies: its power varied per Pokémon (IVs) before Gen 6, the table says a flat 70
        if not r["status"].startswith("Future") and not r["special_kind"] and not r["name"].startswith("Hidden Power"):
            by[r["name"]].append(r)
    for n, rs in sorted(by.items()):
        runs = merged(ranges([(int(r["gen"]), r["power"]) for r in rs]))
        if len(runs) > 1 and all(p not in ("", "0") for _, p in runs):
            hist = "; ".join(f"{span(g)}: {p}" for g, p in runs)
            power.append(row("skill_clarify", f"power/{n}", f"What is {n}'s base power?",
                             f"It depends on the generation. {hist}.", table="moves_by_gen",
                             gold={"runs": [[g, p] for g, p in runs], "or_asks_game": True}, tier="L3"))
    return [types, power]


def walkthrough_next(rng: random.Random) -> list[list[dict]]:
    """"Just finished X in game G, where next?": gold is the next `##` location on the same walkthrough part page.
    A location named twice in one game is skipped (the question would be ambiguous). Headings are counted on every part
    page, `rag`-only ones too: counting only `both` pages let 8 of 30 test rows through with a second visit unseen
    (errata 2026-11-21, e.g. B2W2 Route 20); questions are still made from `both` pages only."""
    out = []
    index = [json.loads(x) for x in (context.DOCS / "index.jsonl").open(encoding="utf-8")]
    pages = [r for r in index if r["path"].startswith("walkthroughs/") and "-part-" in r["path"]]
    source = {r["path"] for r in pages if r["use"] == "both"}
    by_game: dict[str, list[tuple[str, list[tuple[str, str]]]]] = defaultdict(list)
    for r in pages:
        fields, body = context.parse((context.DOCS / r["path"]).read_text(encoding="utf-8"))
        title = fields.get("title", "")
        m = re.match(r"(?:Walkthrough:)?(Pokémon [^/]+)/", title)
        if not m or set(fields.get("games") or []) & HELD_OUT_GAMES:
            continue
        secs = []
        for part in re.split(r"^## ", body, flags=re.M)[1:]:
            head, _, text = part.partition("\n")
            first = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 40
                          and not ln.lstrip().startswith(("#", "|", "!", "*", "-"))), "")
            # a sentence ends after a lowercase word, so "Mt. Coronet" is not cut
            secs.append((head.strip(), re.split(r"(?<=[a-z]{3}[.!?])\s", first)[0]))
        game = m.group(1).replace(" Version", "").replace(" and Pokémon ", " and ")
        by_game[game].append((r["path"], secs))
    for game, parts in sorted(by_game.items()):
        count = defaultdict(int)
        for _, secs in parts:
            for h, _ in secs:
                count[h] += 1
        for path, secs in parts:
            if path not in source:
                continue
            for (h, _), (nxt, first) in zip(secs, secs[1:]):
                if count[h] == 1 and h != nxt and not {h.lower(), nxt.lower()} & GENERIC_HEADINGS and first:
                    out.append(row("skill_walkthrough_next", f"{path}/{h}",
                                   f"I'm playing {game} and just finished {h}. Where do I go next?",
                                   f"Next is {nxt}. {first}", table="walkthroughs", games=None,
                                   gold={"next": nxt, "page": path}))
    return [out]


# --- calculation strata: inputs now, gold from the Phase 2 tools ------------------------------------------------

def damage(rng: random.Random) -> list[list[dict]]:
    lt, ls, mv, fin = latest(), learnsets(), moves_gen9(), final_forms()
    natures = {"Physical": ("Adamant", "Atk"), "Special": ("Modest", "SpA")}
    out = []
    for a in fin:
        legal = sorted(m for m in ls.get((a, "scarlet-violet"), {}) if m in mv and mv[m]["category"] != "Status"
                       and mv[m]["power"] not in ("", "0") and int(mv[m]["power"]) >= 60)
        if not legal:
            continue
        m, d = rng.choice(legal), rng.choice(fin)
        cat = mv[m]["category"]
        nat, stat = natures[cat]
        dstat = "Def" if cat == "Physical" else "SpD"
        aa, da = lt[a]["ability1"], lt[d]["ability1"]
        # no weather when an ability would set its own on switch-in (Snow Warning "in sand" contradicts itself)
        weather = None if {aa, da} & WEATHER_SETTERS else rng.choice([None, None, "rain", "sun", "sand"])
        q = (f"Level 50 singles in Scarlet/Violet, no items: {'an' if nat[0] in 'AEIOU' else 'a'} {nat} 252 {stat} {a} ({aa}) uses {m} on a "
             f"252 HP / 0 {dstat} {d} ({da}) with a neutral nature, all IVs 31"
             f"{f', in {weather}' if weather else ''}. What damage range does it deal, as a percentage of {d}'s HP?")
        out.append(row("skill_damage", f"{a}/{m}/{d}/{weather}", q, None, table="calc", gens=[9], games=["scarlet-violet"],
                       pending="tool:smogon_calc", tier="L4",
                       inputs={"gen": 9, "level": 50, "format": "singles", "weather": weather,
                               "attacker": {"species": a, "ability": aa, "nature": nat, "evs": {stat.lower(): 252}, "ivs": 31},
                               "defender": {"species": d, "ability": da, "nature": "Hardy", "evs": {"hp": 252}, "ivs": 31},
                               "move": m}))
    return [out]


def stat(rng: random.Random) -> list[list[dict]]:
    lt = latest()
    natures = rows("battle/natures")
    out = []
    for p in final_forms():
        k = rng.choice(list(STAT))
        lvl, iv, ev, nat = rng.choice([50, 100, rng.randint(20, 99)]), rng.choice([31, 31, 0, rng.randint(1, 30)]), \
            rng.choice([0, 252, 4 * rng.randint(1, 62)]), rng.choice(natures)
        q = (f"In Gen 9, what is a level {lvl} {p}'s {STAT[k]} stat with {iv} IVs and {ev} EVs in it and a "
             f"{nat['nature']} nature?")
        out.append(row("skill_stat", f"{p}/{k}/{lvl}/{iv}/{ev}/{nat['nature']}", q, None, table="calc", gens=[9],
                       pending="tool:stat_value", tier="L4",
                       inputs={"gen": 9, "species": p, "stat": k, "base": int(lt[p][k]), "level": lvl, "iv": iv, "ev": ev,
                               "nature": nat["nature"]}))
    return [out]


def turn_order(rng: random.Random) -> list[list[dict]]:
    ls, mv, fin = learnsets(), moves_gen9(), final_forms()
    out = []
    for a in fin:
        b = rng.choice(fin)
        ma, mb = (sorted(m for m in ls.get((x, "scarlet-violet"), {}) if m in mv) for x in (a, b))
        if a == b or not ma or not mb:
            continue
        pa = [m for m in ma if mv[m]["priority"] not in ("0", "")]
        xa = rng.choice(pa) if pa and rng.random() < 0.3 else rng.choice(ma)
        xb = rng.choice(mb)
        cond = rng.choice([None, None, "Trick Room is active", f"Tailwind is up on {a}'s side", f"{b} is paralyzed"])
        sa, sb = rng.choice([("Jolly", 252), ("neutral-nature", 0)]), rng.choice([("Timid", 252), ("neutral-nature", 0)])
        q = (f"Level 50 singles in Scarlet/Violet, no items, all IVs 31: a {sa[0]} {a} with {sa[1]} Speed EVs uses {xa}, "
             f"and a {sb[0]} {b} with {sb[1]} Speed EVs uses {xb}{f', and {cond}' if cond else ''}. Which move goes first?")
        out.append(row("skill_turn_order", f"{a}/{xa}/{b}/{xb}/{cond}", q, None, table="calc", gens=[9],
                       games=["scarlet-violet"], pending="tool:turn_order", tier="L4",
                       inputs={"gen": 9, "level": 50, "condition": cond,
                               "a": {"species": a, "nature": sa[0], "spe_evs": sa[1], "move": xa},
                               "b": {"species": b, "nature": sb[0], "spe_evs": sb[1], "move": xb}}))
    return [out]


def catch(rng: random.Random) -> list[list[dict]]:
    ls = learnsets()
    rates = {r["name"]: int(r["capture_rate"]) for r in rows("pokemon/species") if r["capture_rate"].isdigit()}
    out = []
    for g, gname in CATCH_GAMES.items():
        here = sorted(p for p, gg in ls if gg == g and p in rates)  # in the game's data: a plausible wild encounter
        for p in rng.sample(here, min(60, len(here))):
            hp, status, ball = rng.choice(["full", "1"]), rng.choice([None, "asleep", "paralyzed"]), rng.choice(BALLS)
            state = "at full HP" if hp == "full" else "at 1 HP"
            q = (f"In Pokémon {gname}, what is the chance of catching a wild {p} {state}"
                 f"{f' while {status}' if status else ''} with one {ball}?")
            out.append(row("skill_catch", f"{g}/{p}/{hp}/{status}/{ball}", q, None, table="calc", games=[g],
                           pending="tool:catch_probability", tier="L4",
                           inputs={"game": g, "species": p, "capture_rate": rates[p], "hp": hp, "status": status,
                                   "ball": ball}))
    return [out]


# --- eval v3 strata (R1, plan 34) -------------------------------------------------------------------------------

def version_fact(rng: random.Random) -> list[list[dict]]:
    """Temporal: a past generation is named, gold is that generation's value. Only runs that are not today's value are
    asked (else it is a plain table fact); the runs come from the same per-gen tables as `clarify`."""
    def ask(runs, n, kind, q, parse):
        newest = max(runs, key=lambda x: max(x[0]))
        gens, v = rng.choice([x for x in runs if x is not newest])
        g = rng.choice(gens)
        return row("skill_version_fact", f"{kind}/{n}/{g}", q(g), None, table="pokemon_by_gen" if kind == "type" else
                   "moves_by_gen", gens=[g], tier="L3",
                   gold={"values": parse(v), "gen": g, "latest": parse(newest[1]), "latest_gens": newest[0]})
    groups = [[], []]
    for r in sum(clarify(rng), []):
        runs = [(gens, v) for gens, v in r["gold"]["runs"]]
        kind, n = r["id"].split("/")[2:4]
        if kind == "type":
            groups[0].append(ask(runs, n, kind, lambda g: f"What type was {n} in Gen {g}?", lambda v: v.split("/")))
        else:
            groups[1].append(ask(runs, n, kind, lambda g: f"What was {n}'s base power in Gen {g}?", lambda v: [int(v)]))
    return groups


def multi_hop3(rng: random.Random) -> list[list[dict]]:
    """Three lookups chained: evolution, evolution, stat; or evolution, types, type chart."""
    lt, mv, chart = latest(), moves_gen9(), charts()[9]
    outs: dict[str, list[str]] = defaultdict(list)
    for r in rows("pokemon/evolutions"):
        outs[r["from"]].append(r["to"])
    one = {f: ts[0] for f, ts in outs.items() if len(ts) == 1}   # branching lines would make the question ambiguous
    evo2, vs = [], []
    for f, t1 in sorted(one.items()):
        if (t2 := one.get(t1)) in lt:
            evo2.append(row("skill_multi_hop3", f"evo2-speed/{f}", f"{f} evolves twice. What is the base Speed of its "
                            f"second evolution?", f"{f} evolves into {t1}, then {t2}, whose base Speed is {lt[t2]['spe']}.",
                            table="evolutions+pokemon_by_gen", gold={"value": int(lt[t2]["spe"]), "via": [t1, t2]},
                            tier="L3"))
    damaging = sorted(n for n, m in mv.items() if m["category"] != "Status")
    for f, t in sorted(one.items()):
        if t in lt and lt[t]["gen"] == "9":
            m = rng.choice(damaging)
            x = multipliers(chart, [mv[m]["type"]], lt[t]["types"].split("/"))[mv[m]["type"]]
            vs.append(row("skill_multi_hop3", f"evo-move-vs/{m}/{f}", f"In Gen 9, how effective is {m} against the "
                          f"Pokémon that {f} evolves into, by type alone?", f"{f} evolves into {t} ({lt[t]['types']}); "
                          f"{m} is {mv[m]['type']}-type, so {x:g}×.", table="evolutions+moves_by_gen+type_chart_by_gen",
                          gens=[9], gold={"multiplier": x, "via": t}, tier="L3"))
    return [evo2, vs]


def team(rng: random.Random) -> list[list[dict]]:
    """Which one of three named Pokémon outspeeds X / resists X's move. Exactly one option qualifies, so the answer is
    a single name; a threat with no such triple in 50 tries is skipped."""
    lt, ls, mv, fin, chart = latest(), learnsets(), moves_gen9(), final_forms(), charts()[9]
    fast, resist = [], []

    def mult(m, p):
        return multipliers(chart, [mv[m]["type"]], lt[p]["types"].split("/"))[mv[m]["type"]]
    for x in fin:
        sx = int(lt[x]["spe"])
        for _ in range(50):
            opts = rng.sample([p for p in fin if p != x], 3)
            win = [p for p in opts if int(lt[p]["spe"]) > sx]
            if len(win) == 1 and all(int(lt[p]["spe"]) < sx for p in opts if p not in win):
                fast.append(row("skill_team", f"outspeeds/{x}/{'/'.join(opts)}", f"By base Speed in Gen 9, which of "
                                f"{opts[0]}, {opts[1]} or {opts[2]} outspeeds {x}?", f"{win[0]}.", table="pokemon_by_gen",
                                gens=[9], gold={"answer": win[0], "options": opts}, tier="L3"))
                break
        moves = sorted(m for m in ls.get((x, "scarlet-violet"), {}) if m in mv and mv[m]["category"] != "Status")
        if not moves:
            continue
        m = rng.choice(moves)
        for _ in range(50):
            opts = rng.sample([p for p in fin if p != x], 3)
            win = [p for p in opts if 0 < mult(m, p) <= 0.5]
            if len(win) == 1 and all(mult(m, p) >= 1 for p in opts if p not in win):
                resist.append(row("skill_team", f"resists/{x}/{m}/{'/'.join(opts)}", f"In Gen 9, {x} uses {m}. By type "
                                  f"alone, which of {opts[0]}, {opts[1]} or {opts[2]} resists it?", f"{win[0]}.",
                                  table="moves_by_gen+pokemon_by_gen+type_chart_by_gen", gens=[9],
                                  gold={"answer": win[0], "options": opts, "move": m}, tier="L3"))
                break
    return [fast, resist]


def damage_ko(rng: random.Random) -> list[list[dict]]:
    """KO yes/no, `damage`'s set-up but a move of power >= 90 that is super effective, no weather: random moves gave
    0/26 KOs, this gave 36/80 (R1 M2, 2026-11-25). "On its highest roll" makes it a clean yes/no: gold
    `ko_possible` = max % >= 100. The damage tool runs here too, only to sort rows into yes/no groups so `take()` balances
    them (an always-"No" system scored 75% on dev before, R1 review); the gold itself is written by fill_tool_gold.py."""
    from pokesage.tools.registry import all_tools
    calc = all_tools()["damage_calc"]
    lt, ls, mv, fin, chart = latest(), learnsets(), moves_gen9(), final_forms(), charts()[9]
    natures = {"Physical": ("Adamant", "Atk"), "Special": ("Modest", "SpA")}
    yes, no = [], []
    for a in fin:
        strong = sorted(m for m in ls.get((a, "scarlet-violet"), {}) if m in mv and mv[m]["category"] != "Status"
                        and mv[m]["power"] not in ("", "0") and int(mv[m]["power"]) >= 90)
        if not strong:
            continue
        m = rng.choice(strong)
        t = mv[m]["type"]
        ds = [d for d in fin if multipliers(chart, [t], lt[d]["types"].split("/"))[t] >= 2]
        if not ds:
            continue
        d = rng.choice(ds)
        nat, stat = natures[mv[m]["category"]]
        dstat = "Def" if mv[m]["category"] == "Physical" else "SpD"
        aa, da = lt[a]["ability1"], lt[d]["ability1"]
        q = (f"Level 50 singles in Scarlet/Violet, no items: {'an' if nat[0] in 'AEIOU' else 'a'} {nat} 252 {stat} {a} "
             f"({aa}) uses {m} on a 252 HP / 0 {dstat} {d} ({da}) with a neutral nature, all IVs 31. From full HP, can it "
             f"knock out {d} in one hit on its highest damage roll, without a critical hit?")
        inputs = {"gen": 9, "level": 50, "format": "singles", "weather": None,
                  "attacker": {"species": a, "ability": aa, "nature": nat, "evs": {stat.lower(): 252}, "ivs": 31},
                  "defender": {"species": d, "ability": da, "nature": "Hardy", "evs": {"hp": 252}, "ivs": 31}, "move": m}
        r = calc.run(damage_args(inputs))
        if not r.ok:
            raise RuntimeError(f"damage_ko {a}/{m}/{d}: {r.error}: {r.message}")
        ko = r.data["percent"][1] >= 100
        (yes if ko else no).append(row("skill_damage_ko", f"{a}/{m}/{d}", q, None, table="calc", gens=[9],
                                       games=["scarlet-violet"], pending="tool:smogon_calc", tier="L4", inputs=inputs,
                                       gold={"ko_possible": ko}))
    return [yes, no]


def damage_args(inp: dict) -> dict:
    """A damage row's `inputs` -> damage_calc arguments (also used by scripts/fill_tool_gold.py)."""
    return {"gen": inp["gen"], "move": inp["move"], "weather": inp["weather"], "doubles": inp["format"] != "singles",
            "attacker": {k: inp["attacker"][k] for k in ("species", "ability", "nature", "evs", "ivs")} | {"level": inp["level"]},
            "defender": {k: inp["defender"][k] for k in ("species", "ability", "nature", "evs", "ivs")} | {"level": inp["level"]}}


STRATA = {"skill_table_fact": table_fact, "skill_legality": legality, "skill_multi_hop": multi_hop,
          "skill_clarify": clarify, "skill_walkthrough_next": walkthrough_next, "skill_damage": damage,
          "skill_stat": stat, "skill_turn_order": turn_order, "skill_catch": catch,
          "skill_version_fact": version_fact, "skill_multi_hop3": multi_hop3, "skill_team": team,
          "skill_damage_ko": damage_ko}
# eval v3: learning type and difficulty by construction (D1 one fact; D2 two facts or a condition; D3 a chain)
STRATUM_META = {"skill_table_fact": ("declarative", "D1"), "skill_version_fact": ("temporal", "D2"),
                "skill_legality": ("legality", "D2"), "skill_damage": ("procedural", "D2"),
                "skill_damage_ko": ("procedural", "D2"), "skill_stat": ("procedural", "D2"),
                "skill_turn_order": ("procedural", "D3"), "skill_catch": ("procedural", "D2"),
                "skill_walkthrough_next": ("experiential", "D2"), "skill_multi_hop": ("compositional", "D3"),
                "skill_multi_hop3": ("compositional", "D3"), "skill_team": ("compositional", "D3"),
                "skill_clarify": ("epistemic", "D2")}


def take(groups: list[list[dict]], n: int, split: str, pe: dict, rng: random.Random,
         v2: dict[str, str] | None = None) -> list[dict]:
    """n rows of this split, taken round-robin over the groups (so yes/no or the sub-kinds come out even).
    With `v2` (eval v3), rows are split by `v3_split`."""
    pools = [[c for c in g if (split_of(c["id"], pe) if v2 is None else v3_split(c["id"], pe, v2)) == split]
             for g in groups]
    for p in pools:
        rng.shuffle(p)
    out, i = [], 0
    while len(out) < n and any(pools):
        if pools[i % len(pools)]:
            out.append(pools[i % len(pools)].pop())
        i += 1
    return out


def build_v3() -> dict:
    """Eval v3 code rows (R1): exact dev/test counts; train only from new ids whose species@game no dev, test or v2
    code row uses. Rows gain `qtype` and `difficulty` (STRATUM_META)."""
    cfg = context.config()
    ev, held, v2 = cfg["eval_v3"], context.holdout(), v2_splits()
    pe, root = {k: ev[k] for k in ("dev_per_mille", "train_per_mille")}, manifest.SYNTH / ev["dir"]
    groups = {s: f(random.Random(f"{cfg['seed']}:{s}")) for s, f in STRATA.items()}   # v2's seeds: v2 ids recur
    v2_code = [r for s in ("dev", "test") if (f := manifest.DATA_DIR / "eval" / f"{s}.jsonl").exists()
               for r in map(json.loads, f.open(encoding="utf-8")) if r.get("grader") == "code"]
    out, stats, banned = {}, {}, {e for r in v2_code for e in entities(r)}
    for split in ("dev", "test", "train"):
        rng, rows_ = random.Random(f"{cfg['seed']}:skills-v3:{split}"), []
        short = {}
        for s, n in ev["skills"][split].items():
            gs = groups[s] if split != "train" else [[c for c in g if not clash(entities(c), banned)] for g in groups[s]]
            got = take(gs, n, split, pe, rng, v2)
            if split != "train":
                assert len(got) == n, f"{split}/{s}: only {len(got)} of {n}"
            elif len(got) < n:
                short[s] = n - len(got)   # train shortfalls are reported, not fatal (plan 34 M1)
            rows_ += [{**r, "split": split, "qtype": STRATUM_META[s][0], "difficulty": STRATUM_META[s][1]} for r in got]
        for r in rows_:
            assert not held.search(r["question"] + (r["answer"] or "")), r["id"]
        if split != "train":
            banned |= {e for r in rows_ for e in entities(r)}
        out[split] = rows_
        stats[split] = {"rows": len(rows_), **({"short": short} if short else {}),
                        "difficulty": {d: sum(r["difficulty"] == d for r in rows_) for d in ("D1", "D2", "D3")},
                        "strata": {s: sum(r["stratum"] == s for r in rows_) for s in ev["skills"][split]}}
    assert not any(r["id"] in v2 for r in out["train"])
    assert not any(clash(entities(r), banned) for r in out["train"])
    for split, rows_ in out.items():
        write_atomic(root / f"skills-{split}.jsonl", rows_)
    return stats


def build(version: str = "v2") -> dict:
    if version == "v3":
        return build_v3()
    cfg = context.config()
    pe, root = cfg["pilot_eval"], manifest.pilot_root("eval")
    held = context.holdout()
    stats = {}
    groups = {s: f(random.Random(f"{cfg['seed']}:{s}")) for s, f in STRATA.items() if s in cfg["eval_skills"]["test"]}
    for split, counts in cfg["eval_skills"].items():
        rng, out = random.Random(f"{cfg['seed']}:skills:{split}"), []
        for s, n in counts.items():
            got = take(groups[s], n, split, pe, rng)
            assert len(got) == n, f"{split}/{s}: only {len(got)} of {n}"
            out += [{**r, "split": split} for r in got]
        for r in out:
            assert not held.search(r["question"] + (r["answer"] or "")), r["id"]
        write_atomic(root / f"skills-{split}.jsonl", out)
        stats[split] = {s: sum(r["stratum"] == s for r in out) for s in counts}
    return stats


if __name__ == "__main__":
    import sys
    print(json.dumps(build(*sys.argv[1:2]), indent=2))

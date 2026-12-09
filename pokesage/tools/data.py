"""Lookup tools over the DuckDB store (roadmap 5.3): facts per generation or game, never from the model's memory.

Every tool that takes `gen` accepts an int, a list or "all", and answers with generation runs (gens whose answer is the
same, grouped), so a game-dependent question costs one call, not nine. A name that stands for several forms in battle
("Urshifu") returns every form, with `ambiguous_base_species: true`.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from pokesage.kb import duck, games
from pokesage.tools import normalize as nz
from pokesage.tools.registry import Args, FnTool, ToolFail

ROOT = duck.ROOT
DOSSIERS = ROOT / "data" / "merged" / "unstructured"
GenArg = int | list[int] | str
GEN_DESC = 'A generation (1-9), a list of them, or "all". Words like "Gen IV" or a game name also work.'

# Abilities that change how much damage an attacking type does (immunities and resistances; roadmap 5.3), with the
# first generation the effect applies in. Damage-only effects that are not about type (Filter, Multiscale) are left out.
ABILITY_TYPE_MODS: dict[str, tuple[int, dict[str, float]]] = {
    "Levitate": (3, {"Ground": 0}), "Flash Fire": (3, {"Fire": 0}), "Water Absorb": (3, {"Water": 0}),
    "Volt Absorb": (3, {"Electric": 0}), "Wonder Guard": (3, {}), "Thick Fat": (3, {"Fire": 0.5, "Ice": 0.5}),
    "Motor Drive": (4, {"Electric": 0}), "Dry Skin": (4, {"Water": 0, "Fire": 1.25}), "Heatproof": (4, {"Fire": 0.5}),
    "Lightning Rod": (5, {"Electric": 0}), "Storm Drain": (5, {"Water": 0}), "Sap Sipper": (5, {"Grass": 0}),
    "Fluffy": (7, {"Fire": 2}), "Water Bubble": (7, {"Fire": 0.5}), "Purifying Salt": (9, {"Ghost": 0.5}),
    "Well-Baked Body": (9, {"Fire": 0}), "Earth Eater": (9, {"Ground": 0}),
}


def con():
    return duck.connect()


def gens_of(value) -> list[int]:
    g = nz.gens(value)
    if not g:
        raise ToolFail("bad_argument", f"can't read the generation {value!r}", GEN_DESC)
    return g


def game_of(value) -> str:
    g = nz.game(value)
    if not g:
        raise ToolFail("unsupported_game", f"unknown game {value!r}", f"games: {', '.join(games.ALL_GAMES)}")
    return g


def forms_by_gen(name: str, gens: list[int]) -> dict[int, list[str]]:
    """gen -> forms, only gens where the Pokémon exists; not_found (with did-you-mean) if it exists in none."""
    out = {g: f for g in gens if (f := nz.pokemon(name, g))}
    if not out:
        everywhere = [g for g in range(1, 10) if g not in gens and nz.pokemon(name, g)]
        if everywhere:
            raise ToolFail("not_found", f"{name} is not in Gen {', '.join(map(str, gens))}",
                           f"it exists in Gen {everywhere[0]}-{everywhere[-1]}")
        raise ToolFail("not_found", f"no Pokémon called {name!r}", nz.hint(name, "pokemon"))
    return out


def pick_form(name: str, gen: int, ability: str | None = None, notes: list[str] | None = None) -> str:
    """One form for a calculation: the only one; else the one the given ability fits ("Tornadus (Prankster)" =
    Incarnate); else the exact base name, as Showdown reads it ("Urshifu" = Single Strike, "Greninja" = not -Bond),
    with a note. bad_argument only when none of these decides."""
    fs = forms_by_gen(name, [gen])[gen]
    if len(fs) == 1:
        return fs[0]
    fit = [f for f in fs if ability and ability in abilities(row(f, gen))]
    if len(fit) == 1:
        return fit[0]
    base = nz.resolve(name, "pokemon")
    if base in fs:
        if notes is not None:
            notes.append(f"{name} taken as {base}; other forms: {', '.join(f for f in fs if f != base)}")
        return base
    raise ToolFail("bad_argument", f"{name} has several forms in Gen {gen}; name one", ", ".join(fs))


def row(name: str, gen: int) -> dict:
    cur = con().execute("SELECT * FROM pokemon WHERE name = ? AND gen = ?", [name, gen])
    cols = [d[0] for d in cur.description]
    r = cur.fetchone()
    return dict(zip(cols, r)) if r else {}


def abilities(r: dict) -> list[str]:
    return [a for a in (r.get("ability1"), r.get("ability2"), r.get("hidden_ability"), r.get("special_ability")) if a]


def per_form_runs(fbg: dict[int, list[str]], value) -> tuple[list[dict], bool]:
    """[{name, runs}] for every form seen in any gen; value(row) -> what is compared across gens."""
    names = list(dict.fromkeys(f for fs in fbg.values() for f in fs))
    out = []
    for n in names:
        pairs = [(g, value(r, g)) for g in fbg if n in fbg[g] and (r := row(n, g))]
        out.append({"name": n, "runs": duck.gen_runs(pairs)})
    return out, any(len(fs) > 1 for fs in fbg.values())


# ---------------------------------------------------------------- get_pokemon
class PokemonArgs(Args):
    name: str = Field(description="Pokémon name, any spelling or nickname (e.g. 'lando-t', 'Alolan Raichu')")
    gen: GenArg = Field("all", description=GEN_DESC)


def evolutions(pid: int) -> dict:
    q = "SELECT {other}, method FROM evolutions WHERE {me} = ?"
    frm = con().execute(q.format(other='"from"', me="to_pokemon_id"), [pid]).fetchall()
    to = con().execute(q.format(other='"to"', me="from_pokemon_id"), [pid]).fetchall()
    return {"evolves_from": [{"name": n, "method": m} for n, m in frm],
            "evolves_to": [{"name": n, "method": m} for n, m in to]}


def species(ndex: int) -> dict:
    cur = con().execute("SELECT genus, capture_rate, base_friendship, egg_cycles, growth_rate, egg_groups, gender, "
                        "is_legendary, is_mythical, introduced_gen FROM species WHERE ndex = ?", [ndex])
    r = cur.fetchone()
    return dict(zip([d[0] for d in cur.description], r)) if r else {}


def get_pokemon(a: PokemonArgs):
    fbg = forms_by_gen(a.name, gens_of(a.gen))

    def value(r, g):
        return {"types": r["types"], "stats": {k: r[k] for k in ("hp", "atk", "def", "spa", "spd", "spe", "bst")},
                "abilities": abilities(r), "hidden_ability": r["hidden_ability"]}
    forms, ambiguous = per_form_runs(fbg, value)
    for f in forms:
        g = max(gg for gg, fs in fbg.items() if f["name"] in fs)
        r = row(f["name"], g)
        f.update(evolutions(r["pokemon_id"]))
        f["species"] = species(r["ndex"])
    return {"query": a.name, "forms": forms, "ambiguous_base_species": ambiguous}, "pokemon_by_gen+species+evolutions"


# ---------------------------------------------------------------- get_move
class MoveArgs(Args):
    name: str = Field(description="Move name, any spelling")
    gen: GenArg = Field("all", description=GEN_DESC)


def move_name(name: str) -> str:
    m = nz.resolve(name, "move")
    if not m:
        raise ToolFail("not_found", f"no move called {name!r}", nz.hint(name, "move"))
    return m


def get_move(a: MoveArgs):
    m = move_name(a.name)
    rows = con().execute("SELECT gen, type, category, power, accuracy, pp, priority, short_desc FROM moves "
                         "WHERE name = ? AND gen IN (SELECT unnest(?)) ORDER BY gen", [m, gens_of(a.gen)]).fetchall()
    if not rows:
        raise ToolFail("not_found", f"{m} does not exist in the generations asked")
    pairs = [(r[0], {"type": r[1], "category": r[2], "power": r[3], "accuracy": r[4], "pp": r[5], "priority": r[6],
                     "short_desc": r[7]}) for r in rows]
    return {"move": m, "runs": duck.gen_runs(pairs)}, "moves_by_gen"


# ---------------------------------------------------------------- can_learn / get_learnset
class LearnArgs(Args):
    pokemon: str
    move: str
    game: str = Field(description="Game, any spelling: 'Scarlet', 'scarlet-violet', 'Platinum', 'USUM'")


class LearnsetArgs(Args):
    pokemon: str
    game: str
    method: str | None = Field(None, description="Only this method: 'Level up', 'Machine', 'Egg', 'Tutor'")


def how(method: str, level) -> str:
    """The eval gold's method wording: 'Level up 36' when there is a level, else the method."""
    return f"{method} {level}" if method == "Level up" and level not in (None, 0) else method


def learn_rows(form: str, game: str) -> list[tuple[str, str]]:
    """(move, method) a form learns in a game. A form with almost no moves of its own (Rotom-Wash: its one signature
    move) learns its base form's moves too, as in Showdown's `changesFrom` rule.
    shortcut: < 20 own moves = inherits the base form; read Showdown's changesFrom if a form slips through."""
    r = row(form, games.GEN_OF[game]) or {}
    pid, ndex = r.get("pokemon_id"), r.get("ndex")
    q = "SELECT move, method, level FROM learnsets_by_game WHERE pokemon_id = ? AND games = ?"
    own = con().execute(q, [pid, game]).fetchall()
    if pid != ndex and len({m for m, *_ in own}) < 20:
        own += con().execute(q, [ndex, game]).fetchall()
    return [(m, how(meth, lvl)) for m, meth, lvl in own]


def game_has_learnsets(game: str) -> bool:
    return con().execute("SELECT 1 FROM learnsets_by_game WHERE games = ? LIMIT 1", [game]).fetchone() is not None


def _ndex(name: str) -> int | None:
    """National Dex number from any gen's table. A form name that doesn't resolve ("Floette Eternal") falls back to
    its first word that does (the species)."""
    for cand in (name, *name.split()):
        for g in range(9, 0, -1):
            for f in nz.pokemon(cand, g) or []:
                if n := row(f, g).get("ndex"):
                    return n
    return None


def champions_moves(name: str) -> tuple[dict[str, dict[str, set[str]]], str | None, bool]:
    """Champions: form -> move -> methods, a note when the data is a stand-in, and whether the Pokémon is in the game.
    The roster is PokeAPI's per-game rows ∪ every Pokémon on Smogon's Champions ladders, matched by Dex number.
    PokeAPI's rows hold Pokémon absent from SV's Gen 9 roster (Aerodactyl, Mawile) but miss others the ladders use
    (Rillaboom, Salamence, Golisopod, Indeedee; 2026-11-20: 9 of 60 analysed Pokémon were wrongly "not in game")."""
    ndex = _ndex(name)
    if ndex is None:
        raise ToolFail("not_found", f"no Pokémon called {name!r}", nz.hint(name, "pokemon"))

    def grouped(rows) -> dict[str, dict[str, set[str]]]:
        out: dict[str, dict[str, set[str]]] = {}
        for form, move, method in rows:
            out.setdefault(form, {}).setdefault(move, set()).add(method)
        return out
    rows = con().execute("SELECT pokemon, move, method FROM learnsets_by_game WHERE games = 'champions' AND ndex = ?",
                         [ndex]).fetchall()
    if rows:
        return grouped(rows), None, True
    names = [n for (n,) in con().execute("SELECT DISTINCT name FROM pokemon WHERE ndex = ?", [ndex]).fetchall()]
    if not con().execute("SELECT 1 FROM usage WHERE format LIKE 'gen9champions%' AND pokemon IN (SELECT unnest(?)) "
                         "LIMIT 1", [names]).fetchone():
        return {}, None, False
    note = "not in PokeAPI's Champions data (incomplete); in the game per Smogon's Champions ladders; "
    rows = con().execute("SELECT pokemon, move, method FROM learnsets WHERE gen = 9 AND pokemon IN (SELECT unnest(?))",
                         [names]).fetchall()
    if not rows:
        return {}, note + "no Gen 9 learnset data either, so legality is unknown", True
    return grouped(rows), note + "Gen 9 (Scarlet/Violet) learnset used", True


def champions_learn(name: str, move: str):
    """can_learn for Champions. `legal` is None, never False, for a Pokémon in the game without learnset data."""
    per, note, in_game = champions_moves(name)
    move_in_game = con().execute("SELECT 1 FROM learnsets_by_game WHERE games = 'champions' AND move = ? LIMIT 1",
                                 [move]).fetchone() is not None
    ms = sorted({h for moves in per.values() for h in moves.get(move, ())})
    out = {"pokemon": name, "move": move, "game": "champions", "methods": ms, "pokemon_in_game": in_game,
           "move_in_game": move_in_game, "forms": sorted(per)}
    if not in_game:
        out.update(legal=False, reason="pokemon_not_in_game")
    elif not per:
        out.update(legal=None, reason="no_learnset_data")
    else:
        out.update(legal=bool(ms), reason=None if ms else "cannot_learn" if move_in_game else "move_not_in_game")
    return ({**out, "note": note} if note else out), "learnsets_by_game"


def can_learn(a: LearnArgs):
    game = game_of(a.game)
    gen = games.GEN_OF[game]
    move = move_name(a.move)
    if game == "champions":   # its roster is not SV's Gen 9 roster
        return champions_learn(a.pokemon, move)
    if not nz.pokemon(a.pokemon, gen) and any(nz.pokemon(a.pokemon, g) for g in range(1, 10)):
        # a real Pokémon missing from this generation's data is a "no", not an error
        return {"pokemon": a.pokemon, "move": move, "game": game, "legal": False, "methods": [],
                "reason": "pokemon_not_in_game", "pokemon_in_game": False}, "pokemon_by_gen"
    fs = forms_by_gen(a.pokemon, [gen])[gen]
    if not game_has_learnsets(game):  # newest games: PokeAPI has no per-game rows, fall back to Showdown's per-gen data
        out = {}
        for f in fs:
            ms = [m for (m,) in con().execute("SELECT DISTINCT method FROM learnsets WHERE pokemon = ? AND move = ? "
                                              "AND gen = ?", [f, move, gen]).fetchall()]
            out[f] = {"legal": bool(ms), "methods": sorted(ms)}
        legal = any(v["legal"] for v in out.values())
        return ({"pokemon": fs[0] if len(fs) == 1 else a.pokemon, "move": move, "game": game, "legal": legal,
                 "methods": sorted({m for v in out.values() for m in v["methods"]}), "forms": out,
                 "ambiguous_base_species": len(fs) > 1,
                 "note": f"no per-game learnset data for {game}; Gen {gen} data (all Gen {gen} games) used"},
                "learnsets (Showdown, per gen)")
    move_in_game = con().execute("SELECT 1 FROM learnsets_by_game WHERE games = ? AND move = ? LIMIT 1",
                                 [game, move]).fetchone() is not None
    per = {}
    for f in fs:
        rows = learn_rows(f, game)
        methods = sorted({h for m, h in rows if m == move})
        in_game = bool(rows)
        if not methods and in_game:   # moves inherited from pre-evolutions (egg and level moves), same game only
            pid = (row(f, gen) or {}).get("pokemon_id")   # by id: the table's names are display names ("Alolan Raichu")
            while pid and not methods:
                # shortcut: first pre-evolution only; no species in the data has two distinct pre-evolutions
                pid, pre = next(iter(con().execute('SELECT from_pokemon_id, "from" FROM evolutions WHERE to_pokemon_id = ?',
                                                   [pid]).fetchall()), (None, None))
                if pid:
                    q = "SELECT method, level FROM learnsets_by_game WHERE pokemon_id = ? AND games = ? AND move = ?"
                    methods = sorted({f"{how(m, lv)} (as {pre})" for m, lv in con().execute(q, [pid, game, move]).fetchall()})
        if methods:
            reason = None
        elif not in_game:
            reason = "pokemon_not_in_game"
        elif not move_in_game:
            reason = "move_not_in_game"
        else:
            r = row(f, gen)
            earlier = con().execute("SELECT 1 FROM learnsets_by_game WHERE pokemon_id IN (?, ?) AND move = ? "
                                    "AND gen < ? LIMIT 1", [r.get("pokemon_id"), r.get("ndex"), move, gen]).fetchone()
            reason = "transfer_only" if earlier else "cannot_learn"
        per[f] = {"legal": bool(methods), "methods": methods, "reason": reason, "pokemon_in_game": in_game}
    names = list(fs)
    for f in fs:   # same inheritance rule as learn_rows, on Showdown's per-gen table
        base = row(f, gen).get("base_species")
        if base and base != f and con().execute("SELECT count(DISTINCT move) FROM learnsets WHERE pokemon = ?",
                                                [f]).fetchone()[0] < 20:
            names.append(base)
    legal_gens = sorted({g for (g,) in con().execute(
        "SELECT DISTINCT gen FROM learnsets WHERE pokemon IN (SELECT unnest(?)) AND move = ?", [names, move]).fetchall()})
    first = per[fs[0]]
    data = {"pokemon": fs[0] if len(fs) == 1 else a.pokemon, "move": move, "game": game,
            "legal": any(v["legal"] for v in per.values()),
            "methods": sorted({m for v in per.values() for m in v["methods"]}),
            "reason": None if any(v["legal"] for v in per.values()) else first["reason"],
            "pokemon_in_game": any(v["pokemon_in_game"] for v in per.values()), "move_in_game": move_in_game,
            "gens_where_legal": legal_gens}
    if data["reason"] == "transfer_only":
        data["legal_via_transfer"] = True   # `legal` stays strict in-game
        # S2 v3 read `legal: false` as "illegal" (Glalie's Explosion in SS ZU, 2026-11-20): say it in words
        data["note"] = ("not learnable in this game itself, but legal on a Pokémon transferred in from an earlier game "
                        "(Pokémon HOME); formats that allow transferred Pokémon, Smogon's and VGC's included, accept it")
    if len(fs) > 1:
        data.update(forms=per, ambiguous_base_species=True)
    return data, "learnsets_by_game"


def get_learnset(a: LearnsetArgs):
    game = game_of(a.game)
    gen = games.GEN_OF[game]
    if game == "champions":   # its roster is not SV's Gen 9 roster
        per, note, in_game = champions_moves(a.pokemon)
        if not in_game:
            raise ToolFail("not_found", f"{a.pokemon} is not in Champions")
        out = {f: [{"move": m, "methods": sorted(h)} for m, h in sorted(mv.items())
                   if not a.method or any(x.lower().startswith(a.method.lower()) for x in h)] for f, mv in per.items()}
        res = {"game": game, "learnsets": out, "ambiguous_base_species": len(out) > 1}
        return ({**res, "note": note} if note else res), "learnsets_by_game"
    out = {}
    for f in forms_by_gen(a.pokemon, [gen])[gen]:
        moves: dict[str, set[str]] = {}
        for m, h in learn_rows(f, game):
            if not a.method or h.lower().startswith(a.method.lower()):
                moves.setdefault(m, set()).add(h)
        out[f] = [{"move": m, "methods": sorted(v)} for m, v in sorted(moves.items())]
    return {"game": game, "learnsets": out, "ambiguous_base_species": len(out) > 1}, "learnsets_by_game"


# ---------------------------------------------------------------- ability_legal
class AbilityArgs(Args):
    pokemon: str
    ability: str
    gen: GenArg = Field(9, description=GEN_DESC)


def ability_legal(a: AbilityArgs):
    ab = nz.resolve(a.ability, "ability")
    if not ab:
        raise ToolFail("not_found", f"no ability called {a.ability!r}", nz.hint(a.ability, "ability"))
    gs = [g for g in gens_of(a.gen) if g >= 3]
    if not gs:
        return {"ability": ab, "legal": False, "note": "abilities exist from Gen 3"}, "pokemon_by_gen"
    note = None
    try:
        fbg = forms_by_gen(a.pokemon, gs)
    except ToolFail as e:   # e.g. Megas are not in Gen 9's table, though Champions has them
        latest = next((g for g in range(9, 2, -1) if nz.pokemon(a.pokemon, g)), None)
        if e.error != "not_found" or latest is None:
            raise
        fbg = forms_by_gen(a.pokemon, [latest])
        note = f"{a.pokemon} is not in the asked gen's data; Gen {latest} data used, the latest gen it appears in"
    forms, amb = per_form_runs(fbg, lambda r, g: {"legal": ab in abilities(r), "abilities": abilities(r),
                                                    "hidden_ability": r["hidden_ability"]})
    legal = any(run["value"]["legal"] for f in forms for run in f["runs"])
    out = {"ability": ab, "legal": legal, "forms": forms, "ambiguous_base_species": amb}
    return ({**out, "note": note} if note else out), "pokemon_by_gen"


# ---------------------------------------------------------------- type_effectiveness
class TypeArgs(Args):
    attack_type: str = Field(description="an attacking type, or 'all' for the defender's full chart (every type, "
                                         "grouped by multiplier)")
    gen: GenArg = Field(9, description=GEN_DESC)
    defender_types: list[str] | str | None = Field(None, description="e.g. ['Ghost', 'Poison'] or 'Ghost/Poison'")
    defender_pokemon: str | None = Field(None, description="instead of types: the defending Pokémon")
    defender_ability: str | None = Field(None, description="the defender's ability, if known")


def chart(gen: int) -> dict[tuple[str, str], float]:
    return {(x, d): m for x, d, m in con().execute(
        "SELECT attacking, defending, multiplier FROM type_chart WHERE gen = ?", [gen]).fetchall()}


TYPE_FROM = {"Dark": 2, "Steel": 2, "Fairy": 6}   # the type chart table has stray Fairy rows in Gens 1-5


def type_name(t: str, gen: int, ch: dict) -> str:
    names = {x for x, _ in ch if gen >= TYPE_FROM.get(x, 1)}
    hit = next((n for n in names if n.lower() == str(t).strip().lower()), None)
    if not hit:
        raise ToolFail("bad_argument", f"{t!r} is not a type in Gen {gen}", f"types: {', '.join(sorted(names))}")
    return hit


def multiplier(atk: str, defenders: list[str], gen: int, ch: dict) -> float:
    m = 1.0
    for d in defenders:
        key = (atk, type_name(d, gen, ch))
        if key not in ch:   # e.g. Steel in Gen 1
            raise ToolFail("bad_argument", f"no {key[0]} vs {key[1]} matchup in Gen {gen}")
        m *= ch[key]
    return m


def ability_effect(ability: str, atk: str, base: float, gen: int) -> float | None:
    """The multiplier with this ability, or None if the ability doesn't change it."""
    first, mods = ABILITY_TYPE_MODS.get(ability, (99, {}))
    if gen < first:
        return None
    if ability == "Wonder Guard":
        return base if base > 1 else 0
    return base * mods[atk] if atk in mods else None


def full_chart(types: list[str], abil: list[str], g: int, ch: dict) -> dict:
    """Every attacking type of gen `g` against `types`, grouped by multiplier ("2×": [...]); abilities that change a
    multiplier (Levitate, Thick Fat...) are listed per type."""
    by: dict[str, list[str]] = {}
    mods: dict[str, dict[str, float]] = {}
    for atk in sorted({x for x, _ in ch if g >= TYPE_FROM.get(x, 1)}):
        try:
            base = multiplier(atk, types, g, ch)
        except ToolFail:   # a type the gen doesn't have (the table lists Fairy rows before Gen 6)
            continue
        by.setdefault(f"{base:g}×", []).append(atk)
        for x in abil:
            if (v := ability_effect(x, atk, base, g)) is not None and v != base:
                mods.setdefault(x, {})[atk] = v
    out = {"attack_type": "all", "defender_types": "/".join(types),
           "by_multiplier": dict(sorted(by.items(), key=lambda kv: -float(kv[0][:-1])))}
    if abil:
        out["abilities"] = abil
    if mods:
        out["with_ability"] = mods
    return out


def type_effectiveness(a: TypeArgs):
    gs = gens_of(a.gen)
    if not a.defender_types and not a.defender_pokemon:
        raise ToolFail("bad_argument", "give defender_types or defender_pokemon")
    given = nz.resolve(a.defender_ability, "ability") if a.defender_ability else None

    def entry(atk_t: str, types: list[str], abil: list[str], g: int, ch: dict) -> dict:
        if atk_t.strip().lower() == "all":   # one call for "what is it weak to / what can it switch into"
            return full_chart(types, abil, g, ch)
        atk = type_name(atk_t, g, ch)
        base = multiplier(atk, types, g, ch)
        e = {"attack_type": atk, "defender_types": "/".join(types), "type_multiplier": base}
        mods = {x: v for x in abil if (v := ability_effect(x, atk, base, g)) is not None}
        if abil:
            e["abilities"] = abil
        if mods:
            e["with_ability"] = mods
        if given:
            e["with_given_ability"] = {given: ability_effect(given, atk, base, g) if ability_effect(given, atk, base, g)
                                       is not None else base}
        return e

    if a.defender_pokemon:
        fbg = forms_by_gen(a.defender_pokemon, gs)
        cache = {g: chart(g) for g in fbg}
        forms, amb = per_form_runs(fbg, lambda r, g: entry(a.attack_type, r["types"].split("/"),
                                                            abilities(r) if g >= 3 else [], g, cache[g]))
        return {"forms": forms, "ambiguous_base_species": amb}, "type_chart_by_gen+pokemon_by_gen"
    types = a.defender_types.split("/") if isinstance(a.defender_types, str) else a.defender_types
    pairs = []
    for g in gs:
        ch = chart(g)
        try:
            pairs.append((g, entry(a.attack_type, types, [], g, ch)))
        except ToolFail:
            if len(gs) == 1:
                raise
    if not pairs:
        raise ToolFail("bad_argument", f"a type in {a.attack_type!r} vs {types} does not exist in those generations")
    return {"runs": duck.gen_runs(pairs)}, "type_chart_by_gen"


# ---------------------------------------------------------------- where_to_find
class FindWhereArgs(Args):
    pokemon: str
    game: str


def dossier_lines(name: str, game: str) -> list[str]:
    """The dossier's "Game locations" lines for this game ("- Yellow: not available")."""
    r = con().execute("SELECT dossier FROM entities WHERE kind = 'pokemon' AND name = ?", [name]).fetchone()
    if not r or not r[0] or not (DOSSIERS / r[0]).exists():
        return []
    text = (DOSSIERS / r[0]).read_text(encoding="utf-8")
    m = re.search(r"^### Game locations\n(.*?)(?=^#{1,3} )", text, flags=re.M | re.S)
    out = []
    for line in (m.group(1) if m else "").splitlines():
        lm = re.match(r"- ([^:]+):\s*(.+)", line.strip())
        if lm and game in games.game_ids(lm.group(1).replace(", ", "/"))[0]:
            out.append(line.strip()[2:])
    return out


def where_to_find(a: FindWhereArgs):
    game = game_of(a.game)
    gen = games.GEN_OF[game]
    fs = nz.pokemon(a.pokemon, gen)
    if not fs:
        if not any(nz.pokemon(a.pokemon, g) for g in range(1, 10)):
            raise ToolFail("not_found", f"no Pokémon called {a.pokemon!r}", nz.hint(a.pokemon, "pokemon"))
        return {"pokemon": a.pokemon, "game": game, "available": False,
                "note": f"not in Gen {gen} games' data"}, "pokemon_by_gen"
    out = {}
    for f in fs:
        r = row(f, gen)
        enc = con().execute(
            "SELECT location, area, method, conditions, levels, rarity FROM encounters WHERE pokemon_id = ? AND games = ? "
            "ORDER BY location, method LIMIT 40", [r["pokemon_id"], game]).fetchall()
        base = r["base_species"] or f
        lines = dossier_lines(base, game)
        evo = evolutions(r["pokemon_id"])["evolves_from"]
        out[f] = {"encounters": [dict(zip(("location", "area", "method", "conditions", "levels", "rarity"), e))
                                 for e in enc],
                  "dossier": lines, "evolves_from": evo,
                  "available": False if lines and all(re.search(r"not available|unobtainable", ln, re.I)
                                                      for ln in lines) and not enc else None}
    return {"game": game, "forms": out, "ambiguous_base_species": len(fs) > 1}, "encounters+dossier"


# ---------------------------------------------------------------- find_pokemon
STATS = ("hp", "atk", "def", "spa", "spd", "spe", "bst")


class FilterArgs(Args):
    gen: int = Field(9, ge=1, le=9)
    type: str | None = Field(None, description="has this type")
    type2: str | None = Field(None, description="and this type too")
    min_stats: dict[Literal["hp", "atk", "def", "spa", "spd", "spe", "bst"], int] = {}
    max_stats: dict[Literal["hp", "atk", "def", "spa", "spd", "spe", "bst"], int] = {}
    learns_move: str | None = None
    ability: str | None = None
    fully_evolved: bool = False
    limit: int = Field(30, ge=1, le=100)


def find_pokemon(a: FilterArgs):
    where, params = ["p.gen = ?"], [a.gen]
    for t in (a.type, a.type2):
        if t:
            where.append("list_contains(string_split(p.types, '/'), ?)")
            params.append(t.strip().title())
    for k, v in a.min_stats.items():
        where.append(f"p.{k} >= ?")   # k is checked against STATS by the Literal type, so the f-string is safe
        params.append(v)
    for k, v in a.max_stats.items():
        where.append(f"p.{k} <= ?")
        params.append(v)
    if a.learns_move:
        where.append("p.name IN (SELECT pokemon FROM learnsets WHERE move = ? AND gen = ?)")
        params += [move_name(a.learns_move), a.gen]
    if a.ability:
        ab = nz.resolve(a.ability, "ability") or a.ability
        where.append("? IN (p.ability1, p.ability2, p.hidden_ability)")
        params.append(ab)
    if a.fully_evolved:
        where.append("p.evos IS NULL")
    rows = con().execute(f"SELECT p.name, p.types, {', '.join('p.' + s for s in STATS)} FROM pokemon p "
                         f"WHERE {' AND '.join(where)} ORDER BY p.bst DESC, p.name LIMIT ?", [*params, a.limit + 1]
                         ).fetchall()
    out = [{"name": r[0], "types": r[1], **dict(zip(STATS, r[2:]))} for r in rows[:a.limit]]
    return {"count_shown": len(out), "more": len(rows) > a.limit, "pokemon": out}, "pokemon_by_gen"


# ---------------------------------------------------------------- get_usage
class UsageArgs(Args):
    pokemon: str
    format: str = Field(description="Smogon format id, e.g. 'gen9ou', 'gen9vgc2026'; or 'OU' with gen")
    gen: int | None = Field(None, ge=1, le=9)


# Smogon's own format names: its game prefixes ("ss" = Sword/Shield) and short names ("bh", "aaa", "natdex").
SMOGON_GEN = {"rby": 1, "gsc": 2, "adv": 3, "rs": 3, "dpp": 4, "dp": 4, "bw": 5, "b2w2": 5, "xy": 6, "oras": 6,
              "sm": 7, "usum": 7, "ss": 8, "swsh": 8, "sv": 9}
SMOGON_FORMAT = {"bh": "balancedhackmons", "aaa": "almostanyability", "natdex": "nationaldex", "nd": "nationaldex"}


def _usage_format(raw: str, gen: int | None) -> str:
    """The format id for what the model typed; an id the data knows is never rewritten."""
    known = lambda f: con().execute("SELECT 1 FROM usage WHERE format = ? LIMIT 1", [f]).fetchone()
    fmt = nz.fold(raw)
    if not fmt.startswith("gen") and gen:
        fmt = f"gen{gen}{fmt}"
    if known(fmt):
        return fmt
    m = re.fullmatch(r"gen(\d)(.*)", fmt) or re.fullmatch(
        rf"({'|'.join(sorted(SMOGON_GEN, key=len, reverse=True))})(.*)", fmt)
    if not m:
        return fmt
    g = m.group(1) if fmt.startswith("gen") else SMOGON_GEN[m.group(1)]
    rest = next((v + m.group(2)[len(k):] for k, v in SMOGON_FORMAT.items() if m.group(2).startswith(k)), m.group(2))
    # our VGC ids carry no regulation letter ("gen9vgc2026", not "gen9vgc2026regf")
    return next((c for c in (f"gen{g}{rest}", re.sub(r"reg[a-z]$", "", f"gen{g}{rest}")) if known(c)), fmt)


def get_usage(a: UsageArgs):
    fmt = _usage_format(a.format, a.gen)
    fs = [f for g in range(9, 0, -1) if (f := nz.pokemon(a.pokemon, g))][:1]
    names = fs[0] if fs else [a.pokemon]
    u = con().execute("SELECT pokemon, format_name, month, rank, usage_weighted_pct, usage_raw_pct FROM usage "
                      "WHERE format = ? AND pokemon IN (SELECT unnest(?)) ORDER BY month DESC", [fmt, names]).fetchall()
    if not u and not con().execute("SELECT 1 FROM usage WHERE format = ? LIMIT 1", [fmt]).fetchone():
        near = [f for (f,) in con().execute("SELECT DISTINCT format FROM usage ORDER BY "
                                            "jaro_winkler_similarity(format, ?) DESC LIMIT 3", [fmt]).fetchall()]
        raise ToolFail("not_found", f"no usage data for format {a.format!r}", f"did you mean: {', '.join(near)}?")
    sets = con().execute("SELECT pokemon, \"set\", moves, ability, item, nature, evs, ivs, tera_types FROM sets "
                         "WHERE gen || format = ? AND pokemon IN (SELECT unnest(?))", [fmt, names]).fetchall()
    cols = ("pokemon", "set", "moves", "ability", "item", "nature", "evs", "ivs", "tera_types")
    return {"format": fmt,
            "usage": [dict(zip(("pokemon", "format_name", "month", "rank", "usage_weighted_pct", "usage_raw_pct"), r))
                      for r in u[:3]],
            "sets": [dict(zip(cols, s)) for s in sets]}, "competitive/usage+sets"


TOOLS = [
    FnTool("get_pokemon", "Types, base stats, abilities, species facts and evolutions (both ways, with conditions) "
           "of a Pokémon per generation; every form for an umbrella name.", PokemonArgs, get_pokemon),
    FnTool("get_move", "A move's type, category, power, accuracy, PP, priority and effect per generation.", MoveArgs,
           get_move),
    FnTool("can_learn", "Whether a Pokémon can learn a move in a game, how, and if not, why.", LearnArgs, can_learn),
    FnTool("get_learnset", "Every move a Pokémon learns in a game, with methods.", LearnsetArgs, get_learnset),
    FnTool("ability_legal", "Whether a Pokémon can have an ability, and its possible abilities.", AbilityArgs,
           ability_legal),
    FnTool("type_effectiveness", "Type multiplier of an attacking type against types or a Pokémon per generation, "
           "plus abilities that change it (Levitate, Flash Fire...).", TypeArgs, type_effectiveness),
    FnTool("where_to_find", "Where and how to get a Pokémon in a game: wild encounters, the game's availability "
           "line, and what it evolves from.", FindWhereArgs, where_to_find),
    FnTool("find_pokemon", "List Pokémon matching filters (types, stat bounds, a move, an ability) in a generation.",
           FilterArgs, find_pokemon),
    FnTool("get_usage", "Smogon usage rank and recommended sets for a Pokémon in a format.", UsageArgs, get_usage),
]

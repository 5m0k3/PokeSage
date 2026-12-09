"""Formula tools (roadmap 5.3): stats, turn order and catch chance, coded from the formula dossiers
(data/merged/unstructured/dossiers/formula/{stats,turn-order,catching}.md). Damage is @smogon/calc (tools/calc.py).

Each result lists `assumptions_applied`: what the question did not say and the tool had to fix (no critical capture,
abilities not considered...). The eval gold for the calculation rows comes from these tools (scripts/fill_tool_gold.py),
so the assumptions are the benchmark's conventions too.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field

from pokesage.kb import games
from pokesage.tools import data as d
from pokesage.tools import normalize as nz
from pokesage.tools.registry import Args, FnTool, ToolFail

StatKey = Literal["hp", "atk", "def", "spa", "spd", "spe"]
STAT_NAMES = {"hp": "HP", "atk": "Attack", "def": "Defense", "spa": "Sp. Atk", "spd": "Sp. Def", "spe": "Speed"}


def nature_mult(nature: str | None, stat: str) -> float:
    """1.1 / 0.9 / 1.0. "neutral", "neutral-nature" or None = 1.0; an unknown name is a bad argument."""
    if not nature or "neutral" in nature.lower():
        return 1.0
    r = d.con().execute("SELECT increases, decreases FROM natures WHERE lower(nature) = lower(?)",
                        [nature.strip()]).fetchone()
    if not r:
        raise ToolFail("bad_argument", f"unknown nature {nature!r}", "e.g. Adamant, Modest, Jolly, Timid, Hardy")
    up, down = r
    return 1.1 if up == stat and up != down else 0.9 if down == stat and up != down else 1.0


def calc_stat(stat: str, base: int, level: int, iv: int, ev: int, nature: str | None = None, gen: int = 9) -> int:
    """The in-game stat (stats.md). Gen 1-2: iv = DV (0-15), ev = stat experience (0-65535), no nature."""
    if gen <= 2:
        core = ((base + iv) * 2 + math.ceil(math.sqrt(ev)) // 4) * level // 100
        return core + level + 10 if stat == "hp" else core + 5
    core = (2 * base + iv + ev // 4) * level // 100
    if stat == "hp":
        return 1 if base == 1 else core + level + 10   # Shedinja's HP is always 1
    return math.floor((core + 5) * nature_mult(nature, stat))


def base_stat(species: str | None, stat: str, gen: int, base: int | None) -> tuple[int, str | None]:
    if base is not None:
        return base, None
    if not species:
        raise ToolFail("bad_argument", "give species or base")
    form = d.pick_form(species, gen)
    return d.row(form, gen)[stat], form


# ---------------------------------------------------------------- stat_value / stat_ranges
class StatArgs(Args):
    stat: StatKey
    level: int = Field(ge=1, le=100)
    species: str | None = Field(None, description="looked up for the base stat if `base` is not given")
    base: int | None = Field(None, ge=1, le=255)
    iv: int = Field(31, ge=0, le=31, description="0-31 (Gen 1-2: DV 0-15)")
    ev: int = Field(0, ge=0, le=65535, description="0-252 (Gen 1-2: stat experience 0-65535)")
    nature: str | None = Field(None, description="e.g. Adamant; omit or 'neutral' for none")
    gen: int = Field(9, ge=1, le=9)


def stat_value(a: StatArgs):
    if a.gen >= 3 and a.ev > 252:
        raise ToolFail("bad_argument", "EVs are 0-252 per stat from Gen 3")
    base, form = base_stat(a.species, a.stat, a.gen, a.base)
    v = calc_stat(a.stat, base, a.level, a.iv, a.ev, a.nature, a.gen)
    return {"value": v, "stat": a.stat, "species": form or a.species, "base": base, "level": a.level, "iv": a.iv,
            "ev": a.ev, "nature": a.nature or "neutral", "gen": a.gen,
            "formula": "Gen 1-2 (DV, stat exp)" if a.gen <= 2 else "Gen 3+"}, "dossiers/formula/stats.md"


class RangeArgs(Args):
    stat: StatKey
    level: int = Field(ge=1, le=100)
    species: str | None = None
    base: int | None = Field(None, ge=1, le=255)
    gen: int = Field(9, ge=3, le=9)
    value: int | None = Field(None, description="an observed stat: returns the IVs that give it")
    ev: int = Field(0, ge=0, le=252)
    nature: str | None = None


def stat_ranges(a: RangeArgs):
    base, form = base_stat(a.species, a.stat, a.gen, a.base)
    out = {"species": form or a.species, "base": base, "level": a.level, "stat": a.stat}
    natures = [None] if a.stat == "hp" else ["-", None, "+"]
    names = {"-": "hindering", None: "neutral", "+": "boosting"}
    fake = {"-": "Lonely" if a.stat == "def" else "Bold", "+": "Adamant" if a.stat == "atk" else "Modest"}

    def nat(n):   # a nature that lowers / raises this stat (or none)
        if n is None:
            return None
        row = d.con().execute("SELECT nature FROM natures WHERE " + ("decreases" if n == "-" else "increases") +
                              " = ? LIMIT 1", [a.stat]).fetchone()
        return row[0] if row else fake[n]
    out["ranges"] = {names[n]: {"min": calc_stat(a.stat, base, a.level, 0, 0, nat(n), a.gen),
                                "max": calc_stat(a.stat, base, a.level, 31, 252, nat(n), a.gen)} for n in natures}
    if a.value is not None:
        ivs = [iv for iv in range(32) if calc_stat(a.stat, base, a.level, iv, a.ev, a.nature, a.gen) == a.value]
        out["ivs_matching_value"] = {"value": a.value, "ev": a.ev, "nature": a.nature or "neutral",
                                     "ivs": [ivs[0], ivs[-1]] if ivs else None}
    return out, "dossiers/formula/stats.md"


# ---------------------------------------------------------------- turn_order
# Abilities that can change move order; the questions don't name abilities, so the tool reports when one could apply.
ORDER_ABILITIES = {"Prankster": "+1 priority to status moves", "Gale Wings": "+1 to Flying moves at full HP",
                   "Triage": "+3 to healing moves", "Stall": "moves last in its bracket",
                   "Mycelium Might": "status moves last in their bracket", "Quick Draw": "30% to move first",
                   "Swift Swim": "2x Speed in rain", "Chlorophyll": "2x Speed in sun", "Sand Rush": "2x Speed in sand",
                   "Slush Rush": "2x Speed in snow", "Unburden": "2x Speed after losing its item",
                   "Quick Feet": "1.5x Speed with a status (ignores the paralysis drop)",
                   "Surge Surfer": "2x Speed on Electric Terrain", "Speed Boost": "+1 Speed each turn end"}


class Side(Args):
    species: str
    move: str
    nature: str | None = Field(None, description="e.g. Jolly; omit or 'neutral' for none")
    spe_evs: int = Field(0, ge=0, le=252)
    spe_iv: int = Field(31, ge=0, le=31)
    level: int | None = Field(None, ge=1, le=100, description="default: the call's level")
    paralyzed: bool = False
    tailwind: bool = False
    stage: int = Field(0, ge=-6, le=6, description="Speed stat stage")


class OrderArgs(Args):
    a: Side
    b: Side
    level: int = Field(50, ge=1, le=100)
    gen: int = Field(9, ge=3, le=9)
    trick_room: bool = False


def effective_speed(s: Side, level: int, gen: int) -> tuple[int, int, list[str]]:
    base, form = base_stat(s.species, "spe", gen, None)
    stat = calc_stat("spe", base, s.level or level, s.spe_iv, s.spe_evs, s.nature, gen)
    v, notes = stat, []
    if s.stage:
        v = v * max(2, 2 + s.stage) // max(2, 2 - s.stage)
    if s.tailwind:
        v *= 2
        notes.append("Tailwind 2x")
    if s.paralyzed:
        v = v // 2 if gen >= 7 else v // 4
        notes.append(f"paralysis {'1/2' if gen >= 7 else '1/4'}")
    return stat, v, notes


def turn_order(a: OrderArgs):
    sides = {}
    for key, s in (("a", a.a), ("b", a.b)):
        mv = d.move_name(s.move)
        r = d.con().execute("SELECT priority FROM moves WHERE name = ? AND gen = ?", [mv, a.gen]).fetchone()
        if not r:
            raise ToolFail("not_found", f"{mv} is not in Gen {a.gen}")
        stat, speed, notes = effective_speed(s, a.level, a.gen)
        form = d.pick_form(s.species, a.gen)
        could = {ab: why for ab in d.abilities(d.row(form, a.gen)) if (why := ORDER_ABILITIES.get(ab))}
        sides[key] = {"species": form, "move": mv, "priority": int(r[0] or 0), "speed_stat": stat,
                      "effective_speed": speed, "modifiers": notes, "abilities_that_could_change_order": could}
    pa, pb = sides["a"]["priority"], sides["b"]["priority"]
    sa, sb = sides["a"]["effective_speed"], sides["b"]["effective_speed"]
    if pa != pb:
        first = "a" if pa > pb else "b"
        bracket = f"different priority ({pa:+d} vs {pb:+d}): higher priority moves first"
    else:
        bracket = f"same priority ({pa:+d})"
        if sa == sb:
            first = "tie"
        elif a.trick_room:
            first = "a" if sa < sb else "b"
            bracket += ", Trick Room: the slower Pokémon moves first"
        else:
            first = "a" if sa > sb else "b"
            bracket += ", the faster Pokémon moves first"
    assumptions = ["abilities and held items not considered (the question names none)"]
    if first == "tie":
        assumptions.append("Speed tie: each side moves first 50% of the time")
    out = {"first": first, "first_move": None if first == "tie" else sides[first]["move"],
           "first_species": None if first == "tie" else sides[first]["species"],
           "bracket": bracket, "trick_room": a.trick_room, "a": sides["a"], "b": sides["b"],
           "assumptions_applied": assumptions}
    return out, "dossiers/formula/turn-order.md+moves_by_gen"


# ---------------------------------------------------------------- catch_probability
BALLS = {"poke ball": 1.0, "great ball": 1.5, "ultra ball": 2.0, "master ball": 255.0}


class CatchArgs(Args):
    game: str = Field(description="Game, any spelling (the formula depends on the generation)")
    ball: str = Field("Poké Ball", description="Poké Ball, Great Ball, Ultra Ball or Master Ball")
    species: str | None = Field(None, description="looked up for the catch rate if `capture_rate` is not given")
    capture_rate: int | None = Field(None, ge=1, le=255)
    # "one_hp", not "1": a number 1 read as "fraction 1 = full HP" and a model sent it for "1 HP left" (S2a dev run)
    hp: Literal["full", "one_hp"] | Annotated[float, Field(gt=0, lt=1)] = Field(
        "full", description='"full", "one_hp" (exactly 1 HP left), or the share of HP left as a number between 0 and 1 '
                            '(0.5 = half)')
    max_hp: int | None = Field(None, ge=1, description="the wild Pokémon's max HP, if known (exact 1-HP factor)")
    status: Literal["asleep", "frozen", "paralyzed", "poisoned", "burned"] | None = None
    level: int | None = Field(None, ge=1, le=100, description="wild level (matters below 20 in Gen 8, 13 in Gen 9)")


def catch_probability(a: CatchArgs):
    game = d.game_of(a.game)
    gen = games.GEN_OF[game]
    if gen < 3 or game in {"lets-go-pikachu-lets-go-eevee", "legends-arceus", "legends-za"}:
        # shortcut: Gen 1-2, Let's Go and Legends use other formulas (catching.md); add them when a question needs one
        raise ToolFail("unsupported_game", f"catch formula for {game} is not implemented",
                       "supported: Gen 3-9 core-series games")
    ball = BALLS.get(nz.fold(a.ball).replace("ball", " ball").replace("poke ", "poke "))
    ball = ball or {nz.fold(k): v for k, v in BALLS.items()}.get(nz.fold(a.ball))
    if ball is None:
        raise ToolFail("bad_argument", f"ball {a.ball!r} not supported", "Poké Ball, Great Ball, Ultra Ball, Master Ball")
    rate = a.capture_rate
    if rate is None:
        if not a.species:
            raise ToolFail("bad_argument", "give species or capture_rate")
        rate = d.species(d.row(d.pick_form(a.species, gen), gen)["ndex"]).get("capture_rate")
    assumptions = ["no critical capture", "no dark grass, O-Power/Pass Power or Capture Power",
                   "shake checks pass with probability b/65536 each"]
    if ball == 255.0:
        return {"probability": 1.0, "percent": 100.0, "assumptions_applied": ["Master Ball never fails"]}, "catching.md"
    # HP factor (3M - 2H) / 3M
    if a.hp == "full":
        hp_factor = 1 / 3
    elif a.hp == "one_hp":
        if a.max_hp:
            hp_factor = (3 * a.max_hp - 2) / (3 * a.max_hp)
        else:
            hp_factor = 1.0
            assumptions.append("1 HP left: HP factor (3M-2)/3M taken as 1 (max HP unknown; under 1% off for M > 66)")
    else:
        hp_factor = 1 - 2 * float(a.hp) / 3
    sleep = 2.0 if gen <= 4 else 2.5   # Gen 5+ raised sleep/freeze to 2.5x (catching.md lists Gen 3-4's 2x)
    status = {"asleep": sleep, "frozen": sleep}.get(a.status or "", 1.5 if a.status else 1.0)
    level_bonus = 1.0
    if gen == 8 and a.level and a.level < 20:
        level_bonus = max((30 - a.level) / 10, 1)
    elif gen == 9 and a.level and a.level < 13:
        level_bonus = max((36 - 2 * a.level) / 10, 1)
    elif gen >= 8:
        assumptions.append(f"wild level {'20' if gen == 8 else '13'}+ (no low-level bonus)")
    if gen <= 4:
        x = math.floor(hp_factor * rate * ball * status)
        x = max(x, 1)
        if x >= 255:
            p, b, shakes = 1.0, 65536, 4
        else:
            b = math.floor(1048560 / math.sqrt(math.sqrt(16711680 / x)))
            p, shakes = (b / 65536) ** 4, 4
        a_val = x
    else:
        a_val = math.floor(math.floor(hp_factor * 4096 * rate * ball) * level_bonus * status)
        shakes = 3 if gen == 5 else 4
        if a_val >= 1044480:
            p, b = 1.0, 65536
        else:
            b = math.floor(65536 * (a_val / 1044480) ** (0.25 if gen == 5 else 0.1875))
            p = (b / 65536) ** shakes
    p = min(p, 1.0)
    return {"probability": round(p, 6), "percent": round(100 * p, 2), "game": game, "gen": gen, "capture_rate": rate,
            "ball_multiplier": ball, "status_multiplier": status, "hp_factor": round(hp_factor, 4), "a": a_val, "b": b,
            "shake_checks": shakes, "assumptions_applied": assumptions}, "dossiers/formula/catching.md"


TOOLS = [
    FnTool("stat_value", "A Pokémon's stat at a level from base stat, IV, EV and nature.", StatArgs, stat_value),
    FnTool("stat_ranges", "Lowest and highest possible stat at a level per nature; or the IVs that give an observed "
           "stat.", RangeArgs, stat_ranges),
    FnTool("turn_order", "Which of two moves goes first: priority brackets, effective Speeds (nature, EVs, Tailwind, "
           "paralysis, stages) and Trick Room.", OrderArgs, turn_order),
    FnTool("catch_probability", "Chance to catch a wild Pokémon with one ball (Gen 3-9 core games).", CatchArgs,
           catch_probability),
]

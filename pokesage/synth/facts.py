"""Reference facts for L4 (strategy) jobs: a short, exact block built by code from the tables.

Why: L4 answers need general battle knowledge (typing, weaknesses, what an ability or move does) that a boss-fight
walkthrough or Smogon page doesn't spell out. Without it, the 2026-10-29 pilot's generators filled the gap from
memory and 20% of code-clean L4 samples were wrong ("Ground is super effective on Camerupt"). With it, those
claims become grounded and checkable: the block counts as source for the code checks and the spot check.

Kept small on purpose: only entities the source itself names, in order of first mention, capped per kind
(about 600-1,000 tokens at most), and only for the job's generation (the latest one when a page spans several).
"""

from __future__ import annotations

import functools
import re
from collections import defaultdict

from .templates import charts, multipliers, pokemon_rows, rows

MAX_POKEMON, MAX_MOVES, MAX_ABILITIES = 10, 8, 8


@functools.cache
def _tables():
    poke = {name: {int(r["gen"]): r for r in rs} for name, rs in pokemon_rows().items()}
    moves: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rows("battle/moves_by_gen"):
        if not r["status"].startswith("Future"):
            moves[r["name"]][int(r["gen"])] = r
    abil: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rows("battle/abilities_by_gen"):
        if not r["status"].startswith("Future"):
            abil[r["name"]][int(r["gen"])] = r
    return poke, charts(), moves, abil


def _pattern(names) -> re.Pattern[str]:
    return re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                      + r")(?![\w-])")


@functools.cache
def _patterns():
    poke, _, moves, abil = _tables()
    # 4+ characters: "Cut", "Hex", "Mew" are also plain words or substrings of other text
    return tuple(_pattern(n for n in d if len(n) > 3) for d in (poke, moves, abil))


def _mentioned(pat: re.Pattern[str], text: str) -> list[str]:
    """Names in the text, most-mentioned first (a boss's team over a starter named once), ties by first mention."""
    found = [m.group(0) for m in pat.finditer(text)]
    first = {n: i for i, n in reversed(list(enumerate(found)))}
    return sorted(first, key=lambda n: (-found.count(n), first[n]))


def _at(by_gen: dict[int, dict], gen: int) -> dict | None:
    """The row for `gen`, else the latest earlier one (tables only list gens where something exists)."""
    return by_gen.get(gen) or next((by_gen[g] for g in sorted(by_gen, reverse=True) if g <= gen), None)


def job_gen(gens: list[str] | None) -> int:
    nums = [int(g) for g in gens or [] if str(g).isdigit()]
    return max(nums) if nums else 9


def _lines(source: str, gen: int) -> list[str]:
    """The fact lines for one generation: named Pokémon (types, abilities, matchups), moves, abilities."""
    poke, charts, moves, abil = _tables()
    p_pat, m_pat, a_pat = _patterns()
    chart = charts.get(gen) or charts[max(charts)]
    attackers = sorted({a for a, _ in chart})
    lines, abilities = [], _mentioned(a_pat, source)
    for name in _mentioned(p_pat, source)[:MAX_POKEMON]:
        r = _at(poke[name], gen)
        if not r:
            continue  # introduced after this generation
        mult = multipliers(chart, attackers, r["types"].split("/"))
        parts = [f"{name}: {r['types']}"]
        ab = [a for a in (r["ability1"], r["ability2"]) if a]
        if ab:
            parts.append("abilities " + ", ".join(ab) + (f" (hidden: {r['hidden_ability']})" if r["hidden_ability"] else ""))
            abilities += ab + ([r["hidden_ability"]] if r["hidden_ability"] else [])
        for val, label in ((4, "4× from"), (2, "2× from"), (0.5, "0.5× from"), (0.25, "0.25× from"), (0, "immune to")):
            hit = [a for a in attackers if mult[a] == val]
            if hit:
                parts.append(f"{label} {', '.join(hit)}")
        lines.append("- " + "; ".join(parts))
    for name in _mentioned(m_pat, source)[:MAX_MOVES]:
        if r := _at(moves[name], gen):
            power = f", {r['power']} power" if r["power"] not in ("", "0") else ""
            acc = f", {r['accuracy']}% accuracy" if r["accuracy"] not in ("", "true", "True") else ""
            lines.append(f"- {name} (move): {r['type']}, {r['category']}{power}{acc}. {r['short_desc']}")
    for name in list(dict.fromkeys(a for a in abilities if a in abil))[:MAX_ABILITIES]:
        if r := _at(abil[name], gen):
            lines.append(f"- {name} (ability): {r['short_desc']}")
    return lines


def eras(gens: list[str] | None) -> list[list[int]]:
    """The job's generations grouped by era where the facts change: Gen 1 | 2 | 3-4 | 5 | 6+ (type chart: Dark/Steel
    in Gen 2, Fairy in Gen 6; abilities from Gen 3, hidden abilities from Gen 5). Round 2: a BW Virizion answer used
    Gen 8's Fairy weakness; CommandCode smoke: a Platinum Leafeon got Gen 5's hidden Chlorophyll."""
    nums = sorted({int(g) for g in gens or [] if str(g).isdigit()}) or [9]
    out: dict[int, list[int]] = {}
    for g in nums:
        out.setdefault(1 if g == 1 else 2 if g == 2 else 3 if g <= 4 else 5 if g == 5 else 6, []).append(g)
    return list(out.values())


def block(source: str, gens: list[str] | None) -> str:
    """The facts text for one job, or "" when the source names nothing the tables know. One set of lines per
    type-chart era the job spans (each era's latest generation); a line the eras share is printed once, others
    carry their era, e.g. "(Gen 4–5)"."""
    groups = eras(gens)
    per = [(g, _lines(source, g[-1])) for g in groups]
    if not any(lines for _, lines in per):
        return ""
    if len(per) == 1:
        g, lines = per[0]
        return f"Game data for Generation {g[-1]} (type matchups are by type alone, before abilities or items):\n" + \
            "\n".join(lines)
    common = set.intersection(*(set(lines) for _, lines in per))
    out = [line for line in per[-1][1] if line in common]
    for g, lines in per:
        span = f"Gen {g[0]}" if len(g) == 1 else f"Gen {g[0]}–{g[-1]}"
        out += [f"- ({span}) {line[2:]}" for line in lines if line not in common]
    return (f"Game data by generation (type matchups are by type alone, before abilities or items; a line marked "
            f"with generations holds only there):\n" + "\n".join(out))

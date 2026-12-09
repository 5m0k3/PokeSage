"""Formula dossiers: dossiers/formula/*.md, every game formula distilled from the scraped pages (docs/dossiers.md).

A formula is spread over many pages: the damage formula over Damage, STAB, Weather and Terrain; move power rules over
~50 move dossiers. Each dossier gathers one area into a fixed layout that retrieval can cut at headings:

    # <Area>
    ## At a glance          one line per formula: what it computes, versions, tool
    ## <Formula>            one per formula
    ### <Version>           one per generation, game or source section
    #### <sub-heading>      the source's own sub-headings, kept so each version stays its own chunk
                            ```latex``` formula, a Variables table from the source's "- *X* is ..." bullets,
                            the tables, and "Source: [page](url)"

"Distilled" = reorganised, never reworded: only formula lines, their variable lists, tables and (for residual damage)
sentences that state a number are copied, verbatim. Everything else stays on the source page, which stays in the
corpus (the merge skips formula dossiers when it drops pages a dossier was built from). Built by
`python -m pokesage.kb.dossiers formula`, after the move, item, location and character dossiers it reads.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pokesage.process.common import LATEX, MERGED, PROCESSED, front_matter, log

DOSSIERS = MERGED / "unstructured" / "dossiers"
HEADING = re.compile(r"^(#{1,6}) (.+?)\s*$")
# "Damage = ...", "HP = floor(...)", "a = \dfrac{...}": a line that is an equation, not a sentence that cites one
EQUATION = re.compile(r"^\*?[A-Za-z][\w {}^\\,()'-]{0,60}?\*?\s?(?:=|≈|\\approx)\s?.+|^\\")
VARIABLE = re.compile(r"^- \*(?P<sym>[^*]{1,60})\*(?:\s*(?:is|are|=|:)\s*)(?P<desc>.+)$")
NUMBER = re.compile(r"\d+(?:\.\d+)?%|≈\d|\d+/\d+|\d+(?:\.\d+)?×|×\d")
MAX_TABLE_ROWS = 40  # a longer table is a list of things (every Max Move, every Radar Pokémon), not a formula table
SHOWDOWN = re.compile(r"^- \*\*In battle \(Showdown[^)]*\):\*\* (.+)$")


def src(kind: str, path: str) -> Path:
    """kind: a processed source page ("bulbapedia/mechanics/damage") or a dossier ("move/gyro-ball")."""
    return (DOSSIERS if kind == "dossier" else PROCESSED) / f"{path}.md"


def B(page: str) -> Path:
    return src("processed", f"bulbapedia/mechanics/{page}")


def BG(page: str) -> Path:
    return src("processed", f"bulbapedia/{page}")


def SER(game: str, page: str) -> Path:
    return src("processed", f"serebii/{game}/{page}")


def D(path: str) -> Path:
    return src("dossier", path)


# A block: (label, source file, heading regex or None for the whole body, mode).
# mode: "all" = equations + variables + tables; "formula" = equations + variables; "table" = tables;
#       "numbers" = sentences that state a number (residual damage); "lead" = the prose before the first sub-heading;
#       "move" = "all" + the Showdown one-liner.
Block = tuple[str, Path, str | None, str]
MOVE_POWER = ["gyro-ball", "electro-ball", "return", "frustration", "eruption", "water-spout", "dragon-energy",
              "crush-grip", "wring-out", "hard-press", "stored-power", "power-trip", "punishment", "flail",
              "reversal", "trump-card", "magnitude", "present", "fling", "spit-up", "fury-cutter", "rollout",
              "ice-ball", "beat-up", "echoed-voice", "last-respects", "rage-fist", "pika-papow", "veevee-volley"]
FIXED = ["seismic-toss", "night-shade", "super-fang", "nature-s-madness", "ruination", "psywave", "endeavor",
         "dragon-rage", "sonic-boom", "final-gambit", "counter", "mirror-coat", "metal-burst", "bide"]


def title_of(slug: str) -> str:
    return " ".join(w.capitalize() for w in slug.split("-")).replace("Nature S", "Nature's")


SPECS: dict[str, dict[str, Any]] = {
    "damage": {"name": "Damage", "computes": "HP damage a damaging move deals", "formulas": [
        {"name": "Damage formula", "computes": "damage per generation and per game", "tool": "smogon-calc", "blocks": [
            ("Generation I", B("damage"), r"Generation I", "all"),
            ("Generation II", B("damage"), r"Generation II", "all"),
            ("Generation III", B("damage"), r"Generation III", "all"),
            ("Generation IV", B("damage"), r"Generation IV", "all"),
            ("Generation V onward", B("damage"), r"Generation V onward", "all"),
            ("Pokémon Legends: Arceus", B("damage"), r"Pokémon Legends: Arceus", "all"),
            ("Pokémon Legends: Z-A", B("damage"), r"Pokémon Legends: Z-A", "all"),
            ("Let's Go, Pikachu and Eevee (Auto Battle)", B("let-s-go"), r"Damage calculation", "all")]},
        {"name": "Same-type attack bonus", "computes": "the STAB multiplier", "tool": "smogon-calc", "blocks": [
            ("Core series", B("same-type-attack-bonus"), r"In the core series games", "lead")]},
        {"name": "Weather and terrain modifiers", "computes": "move power changes from weather and terrain",
         "tool": "smogon-calc", "blocks": [
            ("Weather", B("weather"), r"List of weather", "table"),
            ("Terrain", B("terrain"), r"Effects", "table")]}]},
    "critical-hit": {"name": "Critical hits", "computes": "critical hit chance and damage", "formulas": [
        {"name": "Critical hit chance and damage", "computes": "chance per stage and the damage multiplier",
         "tool": "crit_chance", "blocks": [
            ("Generation I", B("critical-hit"), r"Generation I", "all"),
            ("Generation II onward", B("critical-hit"), r"Generation II onwards", "all")]}]},
    "stats": {"name": "Stats", "computes": "a Pokémon's stat values", "formulas": [
        {"name": "Stat formula", "computes": "HP and other stats from base stats, IVs, EVs, level and nature",
         "tool": "stat_value", "blocks": [
            ("Core series and spin-offs", B("stat"), r"Formula", "all"),
            ("Nature", B("nature"), r"Mechanics", "numbers"),
            ("Let's Go AVs", B("go-power"), r"In battle", "lead"),
            ("Let's Go AVs in the stat formula", B("go-power"), r"Comparison to effort values", "formula"),
            ("Legends: Arceus effort levels", B("effort-level"), r"Calculation", "all"),
            ("Champions stat points", B("stat-point"), r"Calculation", "all")]}]},
    "stat-stages-and-accuracy": {"name": "Stat stages and accuracy", "computes": "stage multipliers and hit chance",
                                 "formulas": [
        {"name": "Stat stage multipliers", "computes": "multiplier per stage", "tool": "smogon-calc", "blocks": [
            ("Stages", B("stat-modifier"), r"Stage multipliers", "all"),
            ("Accuracy and evasion in the stat formula", B("stat"), r"Accuracy and evasion", "all")]},
        {"name": "Accuracy check", "computes": "whether a move hits", "tool": "hit_chance", "blocks": [
            ("Accuracy check", B("accuracy"), r"Accuracy check", "all")]},
        {"name": "One-hit KO moves", "computes": "OHKO move accuracy", "tool": "hit_chance", "blocks": [
            ("Fissure, Guillotine, Horn Drill", D("move/fissure"), r"Effect", "move"),
            ("Sheer Cold", D("move/sheer-cold"), r"Effect", "move")]},
        {"name": "Protect success chance", "computes": "consecutive-use failure chance", "tool": "none", "blocks": [
            ("Protection moves", B("protection"), r"Failure chances", "all")]}]},
    "turn-order": {"name": "Turn order", "computes": "who moves first", "formulas": [
        {"name": "Priority and Speed", "computes": "move order", "tool": "turn_order", "blocks": [
            ("Priority", B("priority"), r"Mechanics", "lead"),
            ("Paralysis Speed drop", B("paralysis-status-condition"), r"Generations VII and VIII", "lead"),
            ("Trick Room", D("move/trick-room"), r"Effect", "move")]},
        {"name": "Legends: Z-A cooldown", "computes": "action timing in Legends: Z-A", "tool": "none", "blocks": [
            ("Cooldown and Speed", B("pokemon-battle-legends-z-a"), r"Cooldown and Speed", "all"),
            ("Cooldown", B("cooldown"), r"Pokémon Legends: Z-A", "lead")]}]},
    "move-power": {"name": "Move power", "computes": "power of moves whose power varies", "formulas": [
        {"name": "Weight-based power", "computes": "Low Kick, Grass Knot, Heat Crash, Heavy Slam",
         "tool": "smogon-calc", "blocks": [
            ("Low Kick and Grass Knot", B("weight"), r"Low Kick and Grass Knot", "all"),
            ("Heat Crash and Heavy Slam", B("weight"), r"Heat Crash and Heavy Slam", "all")]},
        {"name": "Variable-power moves", "computes": "power from HP, Speed, friendship, turns or uses",
         "tool": "smogon-calc", "blocks": [(title_of(m), D(f"move/{m}"), r"Effect", "move") for m in MOVE_POWER]},
        {"name": "Hidden Power", "computes": "Hidden Power's power", "tool": "none", "blocks": [
            ("Hidden Power", D("move/hidden-power"), r"Effect", "move")]},
        {"name": "Z-Move and Max Move power", "computes": "power from the base move's power", "tool": "smogon-calc",
         "blocks": [("Z-Moves", B("z-move"), r"Power", "all"), ("Max Moves", B("max-move"), r"Power", "all")]}]},
    "fixed-and-residual-damage": {"name": "Fixed and residual damage", "computes": "damage outside the damage formula",
                                  "formulas": [
        {"name": "Fixed-damage moves", "computes": "damage set by level, HP or damage taken", "tool": "smogon-calc",
         "blocks": [(title_of(m), D(f"move/{m}"), r"Effect", "move") for m in FIXED]},
        {"name": "Residual damage", "computes": "damage at the end of a turn or on switch-in",
         "tool": "residual_damage", "blocks": [
            ("Poison and bad poison", B("poison-status-condition"), r"In battle", "numbers"),
            ("Burn", B("burn-status-condition"), r"Effect", "numbers"),
            ("Sandstorm", B("sandstorm-weather-condition"), r"In battle", "numbers"),
            ("Hail", B("hail-weather-condition"), r"In battle", "numbers"),
            ("Stealth Rock", D("move/stealth-rock"), r"Effect", "move"),
            ("Leech Seed", D("move/leech-seed"), r"Effect", "move"),
            ("Confusion self-hit", B("confusion-status-condition"), r"Effect", "numbers")]}]},
    "catching": {"name": "Catching", "computes": "the chance to catch a wild Pokémon", "formulas": [
        {"name": "Catch rate", "computes": "capture chance and shake checks per generation",
         "tool": "catch_probability", "blocks": [
            ("Generation I", B("catch-rate"), r"Capture method \(Generation I\)", "all"),
            ("Generation II onward, overview", B("catch-rate"), r"General capture method.*", "lead"),
            ("Generation II onward, by generation", B("catch-rate"), r"Capture method \(Generation (?!I\)).*", "all"),
            ("Critical capture (Serebii, Black and White)", SER("black-white", "capture"), None, "all"),
            ("Legends: Arceus (Serebii)", SER("legends-arceus", "capture"), None, "all"),
            ("Let's Go (Serebii)", SER("lets-go-pikachu-lets-go-eevee", "capture"), None, "all")]},
        {"name": "Ball modifiers", "computes": "catch multipliers of special balls", "tool": "catch_probability",
         "blocks": [("Nest Ball", D("item/nest-ball"), None, "all"), ("Timer Ball", D("item/timer-ball"), None, "all"),
                    ("Heavy Ball", B("weight"), r"Heavy Ball", "all")]}]},
    "experience-and-training": {"name": "Experience and training", "computes": "experience, EVs, friendship",
                                "formulas": [
        {"name": "Experience", "computes": "experience gained and needed per level", "tool": "exp_gain",
         "blocks": [("Growth groups", B("experience"), r"Relation to level", "all"),
                    ("Gain formula", B("experience"), r"Gain formula", "all"),
                    ("Bonus multipliers", B("experience"), r"Bonus multipliers", "all")]},
        {"name": "Effort values", "computes": "EV and stat experience gains and limits", "tool": "stat_value",
         "blocks": [("Stat experience (Gen I–II)", B("effort-values"), r"Stat experience", "all"),
                    ("Modern system (Gen III+)", B("effort-values"), r"Modern system", "all")]},
        {"name": "Combat Power (Let's Go)", "computes": "CP", "tool": "none", "blocks": [
            ("Let's Go (Bulbapedia)", B("stat"), r"Combat Power", "formula"),
            ("Let's Go (Serebii)", SER("lets-go-pikachu-lets-go-eevee", "cp"), None, "formula")]},
        {"name": "Friendship", "computes": "friendship gains and losses", "tool": "none", "blocks": [
            ("Friendship rating", B("friendship"), r"Friendship rating", "lead")]}]},
    "wild-encounters-and-rng": {"name": "Wild encounters and RNG", "computes": "odds outside battle damage",
                                "formulas": [
        {"name": "Shiny odds", "computes": "Shiny chance and what raises it", "tool": "shiny_odds", "blocks": [
            ("Determining Shininess", B("shiny-pokemon"), r"Determining Shininess", "numbers"),
            ("Shiny rates", B("shiny-pokemon"), r"Shiny Pokémon rates", "all"),
            ("Poké Radar chains", D("item/poke-radar"), None, "all"),
            ("SOS chains (Serebii)", SER("sun-moon", "sosbattle"), None, "table")]},
        {"name": "Personality value", "computes": "gender, Ability, nature, Shininess from the PV", "tool": "none",
         "blocks": [("Usage", B("personality-value"), r"Usage", "all")]},
        {"name": "Escape and flee", "computes": "the chance to run away or force a flee", "tool": "escape_chance",
         "blocks": [("Running from battle", B("escape"), r"Success conditions", "all"),
                    ("Roar", D("move/roar"), r"Effect", "move"), ("Whirlwind", D("move/whirlwind"), r"Effect", "move"),
                    ("Teleport", D("move/teleport"), r"Effect", "move")]},
        {"name": "Obedience", "computes": "whether a Pokémon obeys", "tool": "none", "blocks": [
            ("Obedience checks", B("obedience"), r"Obedience formula and checks", "all")]},
        {"name": "Encounter mechanics", "computes": "Headbutt, Honey Tree and fishing encounters", "tool": "none",
         "blocks": [("Headbutt trees", B("headbutt-tree"), r"Encounter mechanics", "all"),
                    ("Honey Trees", B("honey-tree"), r"Shaking", "all"),
                    ("Fishing", B("fishing"), r"Catching Pokémon", "formula")]},
        {"name": "Size and weight", "computes": "size and weight variation", "tool": "none", "blocks": [
            ("Calculation", B("size-and-weight-variation"), r"Calculation", "all"),
            ("Let's Go and Legends: Arceus", B("size-and-weight-variation"),
             r"Pokémon: Let's Go, Pikachu! and Let's Go, Eevee!|Pokémon Legends: Arceus", "formula")]},
        {"name": "Prize money and black-out", "computes": "money won and lost", "tool": "none", "blocks": [
            ("Prize money", B("prize-money"), r"Game mechanics", "all"),
            ("Money lost on black-out", B("black-out"), r"Formula for money lost", "all")]}]},
    "minigames-and-glitches": {"name": "Minigames and glitches", "computes": "side-feature and glitch formulas",
                               "formulas": [
        {"name": "Contests and treats", "computes": "sheen and smoothness", "tool": "none", "blocks": [
            ("Sheen", B("sheen"), r"Checking sheen", "all"),
            ("Smoothness", B("smoothness"), r"Pokéblocks and Poffins", "all")]},
        {"name": "Minigames", "computes": "scores, odds and rewards in side features", "tool": "none", "blocks": [
            ("Pokéwalker dowsing", B("pokewalker"), r"Mathematical derivation of dowsing probabilities", "formula"),
            ("Underground Spheres", B("sphere"), r"Growing Spheres|Combining Spheres", "all"),
            ("Satchel Lost & Found", B("satchel"), r"Lost & Found", "all"),
            ("Cram-o-matic", B("cram-o-matic"), r"Correlations for standard recipes", "all"),
            ("Pokémon Musical", BG("game/pokemon-musical"), None, "formula"),
            ("Donuts (Legends: Z-A)", BG("game/donut"), None, "formula"),
            ("Pokémon Bank", B("pokemon-bank"), None, "formula"),
            ("GO Park", B("go-park"), None, "formula"),
            ("Battle Hall", D("location/battle-hall"), None, "formula"),
            ("Porto Marinada market", D("location/porto-marinada-market"), None, "formula"),
            ("Auctions (Serebii, Scarlet and Violet)", SER("scarlet-violet", "auctions"), None, "numbers"),
            ("Rotom Rally", D("character/watt-trader"), None, "formula")]},
        {"name": "Glitches", "computes": "glitch mechanics", "tool": "none", "blocks": [
            ("Mew glitch", BG("glitch/mew-glitch"), None, "formula"),
            ("Charge Beam effect-chance glitch", BG("glitch/charge-beam-additional-effect-chance-glitch"), None,
             "formula")]}]},
}


# ------------------------------------------------------------------ reading
def section(body: str, pattern: str) -> list[tuple[int, str, list[str]]]:
    """Every block whose heading text fully matches `pattern`: (level, heading, lines under it up to the next heading
    of the same or a higher level). A match inside a block already taken isn't taken twice."""
    lines, out, i = body.split("\n"), [], 0
    while i < len(lines):
        m = HEADING.match(lines[i])
        if m and re.fullmatch(pattern, m.group(2)):
            level, j = len(m.group(1)), i + 1
            while j < len(lines) and not ((n := HEADING.match(lines[j])) and len(n.group(1)) <= level):
                j += 1
            out.append((level, m.group(2), lines[i + 1:j]))
            i = j
        else:
            i += 1
    return out


def read(path: Path) -> tuple[dict[str, Any], str] | None:
    from pokesage.merge.unstructured import parse  # local: the merge imports the kb package
    return parse(path.read_text(encoding="utf-8")) if path.exists() else None


def link(fields: dict[str, Any], path: Path) -> str:
    """[Title (Site)](url) for a processed page; a dossier links its Bulbapedia source."""
    title = fields.get("title") or fields.get("name") or path.stem
    if url := fields.get("url"):
        site = "Serebii" if "serebii" in url else "Fandom" if "fandom" in url else "Bulbapedia"
        return f"[{title} ({site})]({url})"
    # the URL may hold parentheses ("Gyro_Ball_(move)"): it ends at the ")" before a space or the end
    m = re.search(r"\]\((https://\S+?)\)(?=\s|$|')", str(fields.get("sources", "")))
    return f"[{title} (Bulbapedia)]({m.group(1)})" if m else f"`dossiers/{path.parent.name}/{path.name}`"


# ------------------------------------------------------------------ distilling
def variable_rows(lines: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """The source's "- *X* is ..." bullets -> (symbol, meaning) rows; indented sub-bullets join their row.
    Bullets that don't name a variable come back as notes, verbatim."""
    rows: list[tuple[str, str]] = []
    notes: list[str] = []
    for line in lines:
        if line.startswith("  ") and line.strip().startswith("-") and rows:
            sym, desc = rows[-1]
            rows[-1] = (sym, f"{desc} {line.strip()[1:].strip()}")
        elif m := VARIABLE.match(line.strip()):
            rows.append((m.group("sym").strip(), m.group("desc").strip()))
        elif line.strip():
            notes.append(line.strip())
    return rows, notes


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def distill(lines: list[str], mode: str, level: int) -> list[str]:
    """Pick the formula lines, their variable lists, tables (and numeric sentences) out of a source section.
    The source's sub-headings that carry something are kept, re-levelled under the block's ### heading."""
    out: list[str] = []
    pending: dict[int, str] = {}  # sub-headings seen, written only when something lands under them
    i = 0

    def emit(chunk: list[str]) -> None:
        for lv in sorted(pending):
            out.extend(["", f"{'#' * min(6, lv)} {pending[lv]}"])
        pending.clear()
        out.extend([""] + chunk)

    if mode == "lead":  # the prose before the first sub-heading, verbatim
        lead = []
        for line in lines:
            if HEADING.match(line):
                break
            lead.append(line)
        return [""] + lead if any(l.strip() for l in lead) else []

    while i < len(lines):
        line = lines[i]
        if m := HEADING.match(line):
            lv = len(m.group(1)) - level + 3  # the block is ###, its sub-headings from ####
            pending = {k: v for k, v in pending.items() if k < lv}
            pending[max(4, lv)] = m.group(2)
            i += 1
            continue
        s = line.strip()
        if s.startswith("|") and mode in ("all", "table", "move"):
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            caption = lines[i - 2].strip() if i >= 2 and not lines[i - 1].strip() and lines[i - 2].strip() \
                and not lines[i - 2].strip().startswith(("|", "#")) and len(lines[i - 2]) < 200 else ""
            table = lines[i:j] if j - i - 2 <= MAX_TABLE_ROWS else \
                [f"*A table of {j - i - 2} rows is on the source page.*"]
            emit(([caption, ""] if caption else []) + table)
            i = j
            continue
        if mode in ("all", "formula", "move") and (EQUATION.match(s) or (LATEX.search(s) and len(s) < 400)) \
                and not s.startswith(("- ", "* ", "|")):
            eqs, j = [s], i + 1
            if s.startswith("\\begin{"):  # a multi-line align block: everything up to its \end{...}
                while j < len(lines) and not lines[j - 1].strip().startswith("\\end{"):
                    if lines[j].strip():
                        eqs.append(lines[j].strip())
                    j += 1
            while j < len(lines) and (lines[j].strip() == "" or EQUATION.match(lines[j].strip())):
                if lines[j].strip():
                    eqs.append(lines[j].strip())
                j += 1
            lead = lines[i - 1].strip() if i and lines[i - 1].strip() and not HEADING.match(lines[i - 1]) else \
                (lines[i - 2].strip() if i >= 2 and lines[i - 2].strip().endswith(":") else "")
            k = j
            if k < len(lines) and re.match(r"(?i)^\s*-?\s*where:?\s*$", lines[k]):
                k += 1
            bullets: list[str] = []
            while k < len(lines) and (lines[k].strip().startswith("-") or (lines[k].startswith("  ") and bullets)
                                      or (not lines[k].strip() and k + 1 < len(lines)
                                          and lines[k + 1].strip().startswith("- *"))):
                bullets.append(lines[k])
                k += 1
            rows, notes = variable_rows(bullets)
            fence = "latex" if any(LATEX.search(e) or "\\" in e for e in eqs) else "text"
            chunk = ([lead, ""] if lead and not lead.startswith("|") and len(lead) < 600 else []) + \
                    [f"```{fence}", *eqs, "```"]
            if rows:
                chunk += ["", "**Variables**", "", "| Symbol | Meaning |", "|---|---|",
                          *[f"| {cell(a)} | {cell(b)} |" for a, b in rows]]
            if notes:
                chunk += [""] + [f"- {n.lstrip('- ')}" for n in notes]
            emit(chunk)
            i = k
            continue
        if mode in ("numbers", "all", "formula", "move") and s and LATEX.search(s) and not s.startswith("|") \
                and not s.startswith("\\"):
            emit([s])  # a sentence that cites a formula inline (Gen I crit threshold): kept whole
            i += 1
            continue
        if mode == "numbers" and s and NUMBER.search(s) and not s.startswith("|"):
            emit([s])
        i += 1
    return out


def block(label: str, path: Path, pattern: str | None, mode: str) -> tuple[list[str], str] | None:
    """### label + what the source section yields + Source line; None if the source has nothing to give."""
    got = read(path)
    if got is None:
        log.warning("formula dossiers: %s missing", path)
        return None
    fields, body = got
    parts: list[tuple[int, list[str]]] = [(1, body.split("\n"))] if pattern is None else \
        [(lv, lines) for lv, _, lines in section(body, pattern)]
    if pattern and not parts:
        log.warning("formula dossiers: no section %r in %s", pattern, path)
    body_out: list[str] = []
    if mode == "move":
        whole = body.split("\n")
        sd = next((m.group(1) for l in whole if (m := SHOWDOWN.match(l.strip()))), "")
        if sd:
            body_out += ["", f"- **Showdown (Gen 9):** {sd}"]
    for lv, lines in parts:
        body_out += distill(lines, mode, lv)
    if not [l for l in body_out if l.strip()]:
        log.warning("formula dossiers: nothing kept from %s (%s)", path, pattern)
        return None
    ref = link(fields, path)
    return [f"### {label}", *body_out, "", f"Source: {ref}", ""], ref


def build_dossier(slug: str, spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    glance, sections, sources = [], [], []
    for f in spec["formulas"]:
        built = [(b[0], r) for b in f["blocks"] if (r := block(*b))]
        if not built:
            continue
        labels = ", ".join(lbl for lbl, _ in built)
        glance.append(f"- **{f['name']}:** {f['computes']}. Versions: {labels}. Tool: `{f['tool']}`.")
        sections += ["", f"## {f['name']}", ""]
        for _, (lines, ref) in built:
            sections += lines
            sources.append(ref)
    sources = list(dict.fromkeys(sources))
    fields = {"kind": "formula", "name": spec["name"], "computes": spec["computes"],
              "tools": list(dict.fromkeys(f["tool"] for f in spec["formulas"])), "sources": sources}
    body = "\n".join([f"# {spec['name']} formulas", "", "## At a glance", "", *glance, *sections,
                      "", "## Related pages", "", *[f"- {s}" for s in sources]])
    body = re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"
    return front_matter(fields) + body, fields


def build(out: Path) -> list[dict[str, Any]]:
    """Write every formula dossier into `out`; return their index rows."""
    rows = []
    for slug, spec in SPECS.items():
        text, fields = build_dossier(slug, spec)
        (out / f"{slug}.md").write_text(text, encoding="utf-8")
        rows.append({"kind": "formula", "name": spec["name"], "sources": len(fields["sources"]),
                     "chars": len(text), "tokens_est": len(text) // 4, "path": f"formula/{slug}.md"})
    return rows

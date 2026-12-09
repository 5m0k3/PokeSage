"""Turn Bulbapedia wikitext into clean Markdown: pick sections, render templates.

Two jobs, both needed for the entity dossiers:

1. `select_sections()`: keep only the sections we want. Bulbapedia pages
   follow community templates, so headings are predictable: every Pokémon
   page has `== Biology ==`, `== Game data ==` (with `=== Learnset ===`
   etc. inside), `== In animation ==`, `== In the manga ==`, ... We keep a
   few top-level (H2) sections and drop named subsections inside them.

2. `render()`: wikitext -> Markdown. Wikitext is full of *templates*
   (`{{p|Charmeleon}}`, `{{Availability/Entry1|v=Red|area=...}}`); a plain
   text-stripper deletes them and loses the facts. So: inline templates
   become their display text, the handful of templates that carry core facts
   (where to catch, teams, evolutions, held items, stats) get a dedicated
   renderer, and the rest (infoboxes, styling, icons) are dropped.

mwparserfromhell does the parsing: it turns wikitext into a tree of nodes
(Text, Wikilink, Template, Tag, Heading, ...) so we never regex nested braces.
"""

from __future__ import annotations

import re
from collections import Counter

import mwparserfromhell

from .numbers import fmt
from mwparserfromhell.nodes import Comment, ExternalLink, Heading, HTMLEntity, Tag, Template, Text, Wikilink

# A comment may follow the closing "==" ("==In the spin-off games==<!--"); MediaWiki still reads a heading.
HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*(?:<!--.*)?$", re.M)


# --------------------------------------------------------------- sections
def heading_title(raw: str) -> str:
    """'{{game|Platinum}}' -> 'platinum', '=Mega Charizard X=' -> 'mega charizard x' (for matching)."""
    return " ".join(render(raw).strip("= ").lower().split())  # "In the spin-off  games" (two spaces) too


def select_sections(wikitext: str, keep_h2: set[str], drop: set[str] = frozenset(), lead: bool = False) -> str:
    """Wikitext of the kept H2 sections (with their subsections), minus dropped subsections.

    A heading of level N runs until the next heading of level <= N. Headings
    deeper than 6 don't exist; Bulbapedia's '=====X=====' (5) is handled.
    """
    heads = [(len(m.group(1)), heading_title(m.group(2)), m.start()) for m in HEADING_RE.finditer(wikitext)]
    ends = []
    for i, (lvl, _, _) in enumerate(heads):
        nxt = next((s for l2, _, s in heads[i + 1:] if l2 <= lvl), len(wikitext))
        ends.append(nxt)
    keep: list[tuple[int, int]] = []
    if lead:
        keep.append((0, heads[0][2] if heads else len(wikitext)))
    for (lvl, title, start), end in zip(heads, ends):
        if lvl == 2 and title in keep_h2:
            keep.append((start, end))
    cut = [(start, end) for (lvl, title, start), end in zip(heads, ends) if lvl > 2 and title in drop]
    out = []
    for a, b in keep:
        pos = a
        for c, d in sorted(cut):
            if a <= c < b and c >= pos:
                out.append(wikitext[pos:c])
                pos = d
        out.append(wikitext[pos:b])
    return "".join(out)


# --------------------------------------------------------------- templates
def _pos(t: Template) -> list[str]:
    return [render(p.value).strip() for p in t.params if not p.showkey]


def _named(t: Template) -> dict[str, str]:
    return {str(p.name).strip(): render(p.value).strip() for p in t.params if p.showkey}


def _flat(x: str) -> str:
    """A cell that used <br> between entries -> one comma-separated line."""
    return ", ".join(part.strip() for part in x.splitlines() if part.strip())


def _versions(n: dict[str, str]) -> str:
    return ", ".join(n[k] for k in ("v", "v2", "v3", "v4") if n.get(k))


FIRST_PARAM = {"obp", "tt", "ga", "an", "pcolor", "mcolor"}  # display text is the first parameter
# Evolution charts are drawings (icons, arrows, columns = branches). They're replaced by
# this marker; the dossier builder swaps in a clean family list from PokeAPI's data.
EVO = "\x03EVOLUTION\x03"
LAST_PARAM = {"color2", "colorlink", "tcolor"}  # ... or the last one
DROP = {"-", "clear", "cleanup", "main", "seealso", "about", "other", "search", "otheruses", "for", "-start", "-end",
        "ms", "msp", "mdisprite", "ani", "spoilers", "endspoilers", "incomplete"}  # icons, notices
FLAGS = {"s", "e", "a", "l", "p"}  # single-letter switches like {{game|Diamond and Pearl|s}}
COLOUR = re.compile(r"#?(?:[0-9A-Fa-f]{6}|000|FFF|fff)")


# Bulbapedia spells one template several ways ("Stats", "BaseStats", "Base Stats",
# "Base stats", ...). Comparing a canonical key (lower case, no spaces/underscores)
# stops a spelling variant from silently falling through to "drop".
def canon(name: str) -> str:
    return re.sub(r"[\s_]+", "", name.lower())


STAT_TEMPLATES = {"stats", "basestats", "basestatswithrby", "stats/pe"}
EFFECT = {400: "4×", 200: "2×", 50: "0.5×", 25: "0.25×", 0: "0× (immune)"}  # decimals, never ½ (see kb/numbers.py)
# Quantity templates that print only a number; the unit is the template's name.
UNITS = {"colorfulscrew": "Colorful Screw", "sleeppoint": "Sleep Point", "dreamshard": "Dream Shard"}
TYPES = ["Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel",
         "Fire", "Water", "Grass", "Electric", "Psychic", "Ice", "Dragon", "Dark", "Fairy"]

# Every template with named data that we drop is counted here, so a build can report
# what it threw away (that's how the missing "BaseStats" variants were found).
DROPPED: Counter[str] = Counter()
# Templates with 3+ positional values that fell through to the generic "print one value" rule: likely data
# rows we don't understand yet (how the clothing-shop and {{game2}} gaps were found). Reported per build.
GENERIC: Counter[str] = Counter()

# Templates whose named parameters are themselves the facts (found via DROPPED).
DATA_TEMPLATES = {"legendsmove": "Legends: Arceus move data", "legendszamove": "Legends: Z-A move data",
                  "berrygrowth": "Berry growth"}
STYLE_KEYS = {"name", "image", "img", "background", "border", "bordercolor", "headcolor", "size", "sprite", "colorscheme"}


def render_template(t: Template) -> str:
    name = str(t.name).strip()
    key = name.lower()
    ckey = canon(name)
    n = _named(t)
    out = _render_template(t, name, key, ckey, n)
    if not out.strip() and n:
        DROPPED[ckey] += 1
    return out


def _render_template(t: Template, name: str, key: str, ckey: str, n: dict[str, str]) -> str:
    if ckey.startswith("evobox") and ckey != "evobox/formes":
        return EVO
    if ckey == "evobox/formes":  # form changes: forme1, (loc1/item1 = how), forme2, ...
        forms, how = [], []
        for p in t.params:
            k = str(p.name).strip()
            v = _flat(render(p.value).strip().replace("\n", " "))
            if re.fullmatch(r"forme\d+", k) and v:
                forms.append(v)
            elif re.fullmatch(r"(loc|item)\d+", k) and v:
                how.append(v)
        out = f"- Forms: {' ↔ '.join(forms)}" if forms else ""
        return out + (f" · How: {'; '.join(how)}" if how else "") + "\n" if out else ""
    if ckey in ("yes", "no"):
        return ckey.capitalize()
    if ckey in STAT_TEMPLATES:
        order = [("HP", "HP"), ("Attack", "Atk"), ("Defense", "Def"), ("SpAtk", "SpA"), ("SpDef", "SpD"), ("Speed", "Spe")]
        st = " · ".join(f"{short} {n[k]}" for k, short in order if k in n)
        return f"Base stats: {st}" + (f" (Gen 1 Special {n['Special']})" if "Special" in n else "") + "\n"
    if ckey == "typeeffectiveness":  # values are % damage taken: 200 = 2x, 50 = 1/2x, 0 = immune
        groups: dict[int, list[str]] = {}
        for ty in TYPES:
            v = n.get(ty)
            if v and v.strip().isdigit() and int(v) != 100:
                groups.setdefault(int(v), []).append(ty)
        lines = [f"- Takes {EFFECT.get(v, f'{v}%')} from: {', '.join(groups[v])}" for v in sorted(groups, reverse=True)]
        return "\n".join(lines) + "\n" if lines else ""
    if ckey == "availability/na":
        return f"\n**Generation {n.get('gen', '')}**\n- not available\n"
    if ckey == "helditems":  # named form: event1=Weakness Policy, event1rar=100, ...
        items = [f"{v} ({n.get(k + 'rar', '?')}%)" for k, v in n.items()
                 if re.fullmatch(r"[a-z]+\d+", k) and v and not k.startswith("type")]
        return f"- Held items: {', '.join(items)}\n" if items else ""
    if ckey == "compare":  # side-by-side forms (Aegislash, Gourgeist, ...)
        types = "/".join(x for x in (n.get("type"), n.get("type2")) if x)
        abil = ", ".join(x for x in (n.get("ab"), n.get("ab2")) if x) + (f" (hidden {n['abd']})" if n.get("abd") else "")
        how = f" · How: {_flat(n['how'])}" if n.get("how") else ""
        return f"- {n.get('forme') or n.get('name', '')} ({types}) · Abilities: {abil}{how}\n"
    if ckey in DATA_TEMPLATES or ckey.startswith("berryingredient/"):  # facts as labelled key: value pairs
        label = DATA_TEMPLATES.get(ckey) or f"{ckey.split('/', 1)[1].title()} ingredient"
        kv = " · ".join(f"{k}: {_flat(v)}" for k, v in n.items() if v and k.lower() not in STYLE_KEYS)
        return f"- **{label}:** {kv}\n" if kv else ""
    if ckey in ("tm", "hm", "tr") and len(_pos(t)) >= 2:  # {{TM|12|Water Gun}} -> "TM12 Water Gun" (was just "Water Gun")
        p = _pos(t)
        return f"{ckey.upper()}{p[0]} {p[1]}"
    if ckey == "gldr":  # a region page's Gym Leader list: leader, type, city, badge
        badge = n.get("bdg") or n.get("bdge", "")
        bits = [f"{n['type']}-type" if n.get("type") else "", n.get("loc", ""), f"{badge} Badge" if badge else ""]
        return f"- Gym Leader {n.get('ldr', '')} · " + " · ".join(b for b in bits if b) + "\n"
    if key.startswith("#tag:ref") or key.startswith("#tag: ref"):  # a footnote written as a parser function
        return ""
    if key.startswith("#switch"):  # Pikachu's rotating form names: list every option
        return " / ".join(render(p.value).strip() for p in t.params if render(p.value).strip())

    if key == "availability/gen":
        return f"\n**Generation {n.get('gen', '')}**\n"
    if key.startswith("availability/entry"):
        area = n.get("area", "") or ("not available" if "/none" in key else "")
        ex = f" {n['ex']}" if n.get("ex") else ""
        return f"- {_versions(n)}{ex}: {_flat(area)}\n"
    if key.startswith("helditems/games"):
        return f"- {', '.join(_pos(t)[:-1])}: "  # last positional is the full game title
    if key.startswith("helditems/items"):
        p = _pos(t)
        return ", ".join(f"{p[i]} ({p[i + 1]}%)" for i in range(0, len(p) - 1, 2)) + "\n"
    if key.startswith("evobox"):
        chain = []
        for p in t.params:  # keep the template's own order: name1, evo1, name2, evo2, ...
            k = str(p.name).strip()
            if re.fullmatch(r"name\d+\w?", k):
                chain.append(render(p.value).strip())
            elif re.fullmatch(r"evo\d+\w?", k) and render(p.value).strip():
                chain.append(f"({' '.join(render(p.value).split())})")
        return "Evolution: " + " → ".join(chain) + "\n"
    if ckey in ("party", "party/2"):  # party/2 = a double battle
        where = n.get("locationname") or n.get("location", "")
        game = f" ({n['game']})" if n.get("game") else ""
        prize = f" · prize {n['prize']}" if n.get("prize") else ""
        return f"\n**{n.get('class', '')} {n.get('name', '')}** at {where}{game}{prize}\n"
    if key == "pokémon" and "pokemon" in n:  # one party member inside a {{Party}} block
        types = "/".join(x for x in (n.get("type1"), n.get("type2")) if x)
        moves = ", ".join(n[f"move{i}"] for i in range(1, 5) if n.get(f"move{i}"))
        extra = " · ".join(f"{label}: {n[k]}" for k, label in
                           (("ability", "Ability"), ("held", "Item"), ("tera", "Tera"), ("nature", "Nature"), ("ev", "EVs"), ("iv", "IVs")) if n.get(k))
        form = n.get("form", "")
        parts = [f"{n['pokemon']}{form} Lv. {n.get('level', '?')} ({types})", extra, f"Moves: {moves}" if moves else ""]
        return "- " + " · ".join(x for x in parts if x) + "\n"  # Gen 1-2 have no ability: no empty slot

    if key in ("lop/facility", "lop/facility8"):  # Battle Tower / Frontier sets, positional
        p = [render(x.value).strip() for x in t.params if not x.showkey]  # keep blanks: positions matter
        ab = 1 if key.endswith("8") else 0  # facility8 adds an ability after the name
        if len(p) < 11 + ab:
            return ""
        moves = ", ".join(p[i] for i in range(3 + ab, 11 + ab, 2) if p[i])
        bits = [f"Ability: {p[2]}" if ab and p[2] else "", f"Item: {p[2 + ab]}" if p[2 + ab] else "",
                f"Moves: {moves}", f"Nature: {p[11]}" if not ab and len(p) > 11 and p[11] else ""]
        return f"- {p[1]} · " + " · ".join(x for x in bits if x) + "\n"
    if key.endswith(("/head", "/foot", "/end", "/header", "/footer", "/rowhead")) or key.endswith(" color light"):
        return ""  # table frames and colour helpers
    if key == "itemprice":  # {{ItemPrice|games|buy|sell}}
        p = _pos(t)
        return f"- {_flat(p[0])}: buy {p[1]} · sell {p[2]}\n" if len(p) >= 3 else ""
    if key == "movedescentry":  # {{movedescentry|games|in-game description}}
        p = _pos(t)
        return f"- {_flat(p[0])}: {_flat(p[-1])}\n" if len(p) >= 2 else ""
    if (key in DROP or "infobox" in key or key == "movedesc"
            or key.startswith(("bag/", "party/", "availability/", "helditems/", "itemprice/", "itemavailability/",
                               "pokémonprevnext", "sprite", "mdi"))):
        return ""
    if key in ("2t", "type2"):  # {{2t|Fire|Flying}}: a dual type
        return "/".join(_pos(t))
    if key == "player":
        return "player"  # 2,471 of 2,605 uses are written "the {{player}}"; "the player" gave "the the player"
    if key == "sign":  # {{sign|style|header}}, {{sign|style|title|The Pokétch Company}}, {{sign|style|text}}: in-game signs
        p = _pos(t)
        if len(p) >= 2 and p[1].lower() in ("header", "footer"):
            return ""
        return (p[2] if len(p) > 2 and p[1].lower() == "title" else p[-1]) + "\n" if len(p) >= 2 else ""
    if key == "pdollar":
        return "₽"
    if key == "gen":
        p = _pos(t)
        return f"Generation {p[0]}" if p else ""
    if key.startswith("sup/"):
        p = _pos(t)
        return f" ({p[0]})" if p else ""
    if n and not _pos(t):
        return ""  # named parameters only: an infobox or layout box
    # Skip empties and colour codes: {{mcolor|Wicked Blow|{{dark color dark}}}} has an empty 2nd param,
    # {{a|Shields Down|000}} a colour; picking those once lost move names and printed "000".
    if len(t.params) - len(n) >= 3:
        GENERIC[ckey] += 1
    p = [x for x in _pos(t) if x and x.lower() not in FLAGS and not COLOUR.fullmatch(x)]
    if not p:
        # {{B2W2}}, {{LGPE}}, {{Pokémon XD}}: parameter-less templates that print a game name
        return name if len(t.params) == 0 and (len(name) <= 6 or name.startswith("Pokémon ")) else ""
    if ckey == "frac" and len(p) in (2, 3):
        # {{frac|1|4}} = 1/4 and {{frac|1|1|2}} = 1 1/2. Rendered as a plain fraction here; the dossier
        # builder turns every fraction into a percentage. (The generic rule printed just "4".)
        if len(p) == 3:
            return str(int(p[0]) + int(p[1]) / int(p[2])) if all(x.isdigit() for x in p) else "/".join(p)
        return f"{p[0]}/{p[1]}"
    if ckey in UNITS and p:  # {{Colorful Screw|3}} -> "3 Colorful Screws"
        return f"{p[0]} {UNITS[ckey]}{'' if p[0] == '1' else 's'}"
    if key == "tt" and len(p) >= 2 and len(p[0]) <= 2:  # {{tt|*|Generation I}}: a footnote mark; keep its text
        return f" ({p[1]})"
    if key == "badge":
        return f"{p[0]} Badge"
    if key in FIRST_PARAM:
        return p[0]
    if key in LAST_PARAM:
        return p[-1]
    return p[1] if len(p) >= 2 else p[0]  # {{wp|dragon|draconic}} -> "draconic"; {{p|Charmeleon}} -> "Charmeleon"


# --------------------------------------------------------------- render
SKIP_LINK = re.compile(r"^(file|image|media|category|[a-z]{2}(-[a-z]+)?):", re.I)  # interwiki: "fr:Dracaufeu"
SKIP_TAGS = {"ref", "references", "gallery", "imagemap", "noinclude", "templatestyles"}


def _cell(c: Tag) -> tuple[str, int, int]:
    def attr(name: str) -> int:
        v = next((str(a.value).strip() for a in c.attributes if str(a.name).strip().lower() == name), "1")
        return int(v) if v.isdigit() else 1
    text = render(c.contents).strip() if c.contents else ""
    if "\n" in text and not _is_block(text):  # "{{p|Vaporeon}}<br>..." : one cell, several short lines
        text = " ".join(l.strip() for l in text.splitlines() if l.strip())  # "Strawberry<br>Sweet" -> "Strawberry Sweet"
    return (text, attr("colspan"), attr("rowspan"))


NESTED_SEP = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")  # "|---|---|": a rendered table inside a cell


def _header_first(table: Tag) -> bool:
    """Does the table open with a row of header cells ("! #  ! Request ...")? Layout tables don't."""
    first = next((c for c in table.contents.nodes if isinstance(c, Tag) and str(c.tag).lower() in ("tr", "th", "td")), None)
    if first is None:
        return False
    if str(first.tag).lower() == "th":
        return True
    cells = [x for x in first.contents.nodes if isinstance(x, Tag) and str(x.tag).lower() in ("td", "th")]
    return bool(cells) and all(str(x.tag).lower() == "th" for x in cells)


def _join_list(text: str) -> str:
    """A list inside a cell ("- a\n- b", or the parser's own list markers) -> "a; b"."""
    if not (_is_block(text) or LIST in text):
        return text
    items = [i.strip().removeprefix("- ").strip() for i in re.split(f"\n|{LIST}[*#:;]+", text) if i.strip()]
    return "".join(i if k == 0 else (" " if items[k - 1][-1] in ".!?" else "; ") + i for k, i in enumerate(items))


def _is_block(text: str) -> bool:
    """Content a Markdown cell can't hold: list items or a nested table."""
    return any(l.lstrip().startswith(("- ", "| ")) for l in text.splitlines())


def _table_rows(table: Tag) -> list[list[tuple[str, int, int]]]:
    """Rows of (text, colspan). Cells written before the first "|-" form an implicit
    first row: the parser leaves them directly under the table, not inside a <tr>.
    Missing that once dropped the first row of every such table."""
    rows: list[list[tuple[str, int, int]]] = []
    heads: list[bool] = []  # is the row all header cells?
    loose: list[tuple[str, int, int]] = []
    loose_head = True
    for c in table.contents.nodes:
        if not isinstance(c, Tag):
            continue
        tag = str(c.tag).lower()
        if tag in ("td", "th"):
            loose.append(_cell(c))
            loose_head = loose_head and tag == "th"
        elif tag == "tr":
            if loose:
                rows.append(loose)
                heads.append(loose_head)
                loose, loose_head = [], True
            cells = [x for x in c.contents.nodes if isinstance(x, Tag) and str(x.tag).lower() in ("td", "th")]
            rows.append([_cell(x) for x in cells])
            heads.append(bool(cells) and all(str(x.tag).lower() == "th" for x in cells))
    if loose:
        rows.append(loose)
        heads.append(loose_head)
    # A header row whose every cell spans down ("! rowspan=2" on all of Mark's headers) leaves no room for a
    # second header row, so the next row is data: the spans end at the header, as MediaWiki's sortable tables
    # do (before, they shifted the first data row). A header with a group cell ("Time of day" over
    # "Morning | Day") keeps its spans.
    first = next((k for k, r in enumerate(rows) if r), None)
    if first is not None and heads[first] and all(rs > 1 for _, _, rs in rows[first]) \
            and first + 1 < len(rows) and not heads[first + 1]:
        rows[first] = [(t, cs, 1) for t, cs, _ in rows[first]]
    # Empty rows are dropped later, after the grid is built: a header row of icons renders empty, and
    # dropping it first broke the rowspans above it and shifted every row below by one column.
    return [r for r in rows if r]


def _grid(rows: list[list[tuple[str, int, int]]]) -> list[list[str]]:
    """Expand colspan (repeat blank) and rowspan (carry the value down) into a plain grid."""
    grid: list[list[str]] = []
    carry: dict[int, tuple[str, int]] = {}  # column -> (text, rows still to fill)
    for r in rows:
        out: list[str] = []
        cells = iter(r)
        col = 0
        while True:
            if col in carry:
                text, left = carry[col]
                out.append(text)
                carry[col] = (text, left - 1)
                if left - 1 == 0:
                    del carry[col]
                col += 1
                continue
            c = next(cells, None)
            if c is None:
                break
            text, cs, rs = c
            for k in range(cs):  # a spanned cell holds the same value in every column/row it covers
                out.append(text.replace("|", "\\|"))
                if rs > 1:
                    carry[col + k] = (text.replace("|", "\\|"), rs - 1)
            col += cs
        grid.append(out)
    return grid


ARROWS = {"↔", "→", "←", "↓", "↑", "⇄"}


def _inline(text: str) -> str | None:
    """A small diagram cell ("- With Solgaleo\n- Dusk Mane Necrozma") as one phrase, or None if it's a real block."""
    lines = [l.strip()[2:] if l.strip().startswith("- ") else l.strip() for l in text.splitlines() if l.strip()]
    if any(l.startswith("|") or len(l) > 60 or " · " in l for l in lines):
        return None  # a table, prose, or a full form line: keep it as its own block
    return ", ".join(lines)


def render_table(table: Tag) -> str:
    """A wikitable -> a Markdown table (keeps rows AND columns), or plain blocks.

    Read row by row, a grid whose columns mean something (Eevee's chart, an
    eligibility matrix) turns into a blob. A Markdown table keeps the grid. Layout
    tables whose cells hold whole blocks (a form line per cell, nested tables) are
    written out row by row instead: short label cells joined into one line
    ("Necrozma ↔ With Solgaleo, Dusk Mane Necrozma"), real blocks on their own lines.
    """
    if any(canon(str(t.name)).startswith("evobox") and canon(str(t.name)) != "evobox/formes"
           for t in table.contents.filter_templates()):
        return f"\n{EVO}\n"  # an evolution chart drawn as a table
    rows = _table_rows(table)
    if not any(c[0] for r in rows for c in r):
        return ""
    if _header_first(table) and not any(NESTED_SEP.match(l) for r in rows for c in r for l in c[0].splitlines()):
        # A data table (header row first) whose cells hold short lists ("Objectives: * Head to…"): the list goes
        # inside the cell, "a; b". Written as blocks, every row became one "- a · b · c" line (Z-A side missions).
        rows = [[(_join_list(t), cs, rs) for t, cs, rs in r] for r in rows]
    if any(_is_block(c[0]) for r in rows for c in r):  # layout table holding blocks
        out = []
        for r in rows:
            phrase: list[str] = []
            for text, *_ in r:
                if not text:
                    continue
                small = _inline(text)
                if small is None:
                    if phrase:
                        out.append("- " + " ".join(phrase))
                        phrase = []
                    out.append(text)
                else:
                    phrase.append(small if small in ARROWS else (f"· {small}" if phrase and phrase[-1] not in ARROWS else small))
            if phrase:
                out.append("- " + " ".join(phrase))
        return "\n" + "\n".join(out) + "\n"
    grid = [r for r in _grid(rows) if any(r)]
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    title = ""
    if len(grid[0]) == 1 and width > 1:  # a full-width caption row
        title = f"**{grid.pop(0)[0]}**\n\n"
    if not grid:
        return f"\n{title}"
    if width == 1:
        return "\n" + title + "\n".join(r[0] if r[0].startswith("- ") else f"- {r[0]}" for r in grid) + "\n"
    grid = [r + [""] * (width - len(r)) for r in grid]
    if not any(x for r in grid[1:] for x in r[1:]):
        # An image grid (Alcremie, Minior): every body cell was a picture. Keep the labels as lists.
        out = [f"- {'; '.join(x for x in grid[0] if x)}"] if any(grid[0]) else []
        out += [f"- {'; '.join(r[0] for r in grid[1:] if r[0])}"] if any(r[0] for r in grid[1:]) else []
        return "\n" + title + "\n".join(out) + "\n"
    lines = ["| " + " | ".join(grid[0]) + " |", "|" + "---|" * width] + ["| " + " | ".join(r) + " |" for r in grid[1:]]
    return "\n" + title + "\n".join(lines) + "\n"


def _render_node(node) -> str:
    if isinstance(node, Text):
        return str(node)
    if isinstance(node, Wikilink):
        target = str(node.title).strip()
        if SKIP_LINK.match(target):
            return ""
        return render(node.text) if node.text else target.lstrip("#").split("#")[0]
    if isinstance(node, Template):
        return render_template(node)
    if isinstance(node, Tag):
        tag = str(node.tag).lower()
        if tag in SKIP_TAGS:
            return ""
        if tag == "br":
            return "\n"
        if tag in ("li", "dt", "dd"):
            # Mark wiki list items with a placeholder: once rendered, a wiki "*" list
            # marker and Markdown "**bold**" look the same, so _tidy only converts these.
            return LIST + str(node.wiki_markup or "*")
        inner = render(node.contents) if node.contents else ""
        if tag == "sup" and re.search(r"[A-Za-z]", inner):
            return f" ({inner.strip()})"  # "12.5%<sup>Gen. IV-VI</sup>" -> "12.5% (Gen. IV-VI)"; keep x<sup>2</sup> as is
        if tag == "b":
            return f"**{inner}**" if inner.strip() else ""
        if tag == "i":
            return f"*{inner}*" if inner.strip() else ""
        if tag == "table":
            return render_table(node)
        return inner
    if isinstance(node, Heading):
        return f"\n{HEAD}{min(node.level, 6)}{HEAD}" + render(node.title).strip("= ") + "\n"
    if isinstance(node, ExternalLink):
        return render(node.title) if node.title else ""
    if isinstance(node, HTMLEntity):
        return node.normalize()
    if isinstance(node, Comment):
        return ""
    return ""  # Argument ({{{x}}}) and anything else


def render(wikitext) -> str:
    code = wikitext if hasattr(wikitext, "nodes") else mwparserfromhell.parse(str(wikitext))
    return "".join(_render_node(n) for n in code.nodes)


LIST, HEAD = "\x01", "\x02"  # placeholders, see _render_node
TABLE_JUNK = re.compile(r"^\s*(\{\||\|\}|\|-|\|\+|\||!)?\s*$")
STRAY_TAG = re.compile(r"</?(sup|sub|small|span|div|center|big|font|u|s)\b[^>]*>", re.I)  # unclosed tags the parser left as text
CELL_ATTRS = re.compile(r'(?:(?<=^)|(?<=[|!·] )|(?<=^- ))\s*(?:\b(?:style|rowspan|colspan|class|align|valign|width|bgcolor|scope)'
                        r'\s*=\s*(?:"[^"]*"|[^\s|"]+)\s*)+\|(?!\|)\s*')
LIST_RE = re.compile("^\\s*((?:\x01[*#:;])+)\\s*")
HEAD_RE = re.compile("^\x02(\\d)\x02")


def _rows(md: str) -> str:
    """Regroup bare table syntax ("|-" rows, "| cell" / "! header" cells) into "- a · b" lines.

    Bulbapedia opens many tables inside a header template ({{ItemAvailability/head}}),
    so the parser never sees "{|" and leaves the rows behind as plain text.
    """
    out: list[str] = []
    row: list[str] | None = None

    def flush() -> None:
        nonlocal row
        if row is not None and any(row):
            out.append("- " + " · ".join(c for c in row if c))
        row = None

    for line in md.splitlines():
        st = line.strip()
        if st == "|-":
            flush()
            row = []
        elif row is not None and st[:1] in ("|", "!") and not st.startswith(("|}", "{|")):
            cells = re.split(r"\s*(?:\|\||!!)\s*", st[1:])
            row.extend(c.rsplit(" | ", 1)[-1].strip() for c in cells)  # drop "style=... |" prefixes
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out)


def _tidy(md: str) -> str:
    lines = []
    for line in _rows(md).splitlines():
        if TABLE_JUNK.match(line) and line.strip():  # leftover table syntax from templates
            continue
        if m := LIST_RE.match(line):
            marker = m.group(1).replace(LIST, "")
            rest = line[m.end():]
            if marker[-1] in ":;":
                line = rest  # definition / indent: plain text
            else:
                line = "  " * (len(marker) - 1) + ("- " if marker[-1] == "*" else "1. ") + rest
        elif m := HEAD_RE.match(line):
            line = "#" * int(m.group(1)) + " " + line[m.end():]
        line = STRAY_TAG.sub("", line.replace(LIST, "")).rstrip()
        line = CELL_ATTRS.sub("", line)  # a table whose opener never rendered leaves 'style="..." |' before its text
        if line.strip() and not line.strip(" -↖↑↗←→↙↓↘↔⇄"):  # a line of arrows from a CSS chart
            continue
        lines.append(line)
    md = "\n".join(lines)
    md = re.sub(r"(?<=\S)[ \t]{2,}", " ", md)  # collapse runs of spaces, but keep list indentation
    md = re.sub(r"\n{3,}", "\n\n", md)
    # Rendered list items (locations, teams) end with their own newline; drop the blank between them.
    md = re.sub(r"(?m)^(- .*)\n\n(?=- )", r"\1\n", md)
    md = re.sub(r"(?m)^(- .*)\n\n(?=- )", r"\1\n", md)
    md = re.sub(r"(?m)^(- [^\n]*:)\n(?!\s*[-#]|\n)", r"\1 ", md)  # "- Red, Blue:" + its items, not a sub-list
    return md.strip()


# Site navigation, not facts: "(For specifics ..., refer to [[#Evolution data|Game data→Evolution data]].)".
# Any parenthetical holding an in-page link points elsewhere on the same web page. Bulbapedia
# writes those two ways: [[#Section|...]] and [[<this page's own title>#Section|...]].
def in_page_paren(title: str = "") -> re.Pattern[str]:
    own = f"(?:{re.escape(title)})?" if title else ""
    return re.compile(r"\s*\([^()\n]*\[\[" + own + r"#[^\]]*\]\][^()\n]*\)")
NAV_PAREN = re.compile(r"\s*\((?:see|refer to)\b[^()\n]*\)", re.I)
NAV_LINE = re.compile(r"^\W*(?:see also|for more information|main article)\b.*$|^.*\brefer to the \w+ section\b.*$"
                      r"|^.*\bredirects here\b.*$|^\W*for (?:the|other|a) [^.\n]*, see\b.*$", re.I | re.M)  # + disambiguation hatnotes
# A template the parser couldn't close (list markup inside its parameters) is left as raw text.
RAW_TEMPLATE = re.compile(r"(?ms)^\{\{[^\n]*\n.*?^\}\}[ \t]*$\n?")


def strip_navigation(md: str) -> str:
    return NAV_LINE.sub("", NAV_PAREN.sub("", RAW_TEMPLATE.sub("", md)))


# Mixed numbers put the whole part OUTSIDE the template: "1{{frac|1|2}}" is 1½. Rendering the two
# pieces separately gave "11/2". Join them first, as a decimal (1.5; 1 + 1229/4096 = ≈1.3).
MIXED = re.compile(r"(\d+)\{\{\s*frac\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\}\}", re.I)


def _mixed(m: re.Match[str]) -> str:
    return fmt(int(m.group(1)) + int(m.group(2)) / int(m.group(3)), 3) if int(m.group(3)) else m.group(0)


# Hidden sort keys ("<span style="display:none">040</span>40" in movelist rows) printed power 40 as "04040".
HIDDEN = re.compile(r"""(?is)<span\b[^>]*display\s*:\s*none[^>]*>.*?</span>""")


def _close_bold(wikitext: str) -> str:
    """Close a bold left open at the end of its line, as MediaWiki does. The parser doesn't, and a cell like
    "| '''Pleasing Aron's Palate" (no closing ''') swallowed the next 20 rows of the Z-A missions table."""
    return "\n".join(l + "'''" if l.count("'''") % 2 and "''''" not in l else l for l in wikitext.split("\n"))


def to_markdown(wikitext: str, shift: int = 0, page_title: str = "") -> str:
    """Render wikitext to Markdown; `shift` demotes headings (H2 -> H3 when shift=1).

    `page_title` lets links to the page's own sections be recognised as navigation.
    """
    wikitext = _close_bold(MIXED.sub(_mixed, HIDDEN.sub("", wikitext)))
    md = _tidy(strip_navigation(render(in_page_paren(page_title).sub("", wikitext)))).replace("\xa0", " ")  # &nbsp; -> space
    if shift:
        md = re.sub(r"^(#+) ", lambda m: "#" * min(len(m.group(1)) + shift, 6) + " ", md, flags=re.M)
    return md

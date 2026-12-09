"""The move infobox's side tables (Battles, Range, Availability) and "Variations of the move", as text.

A move page's infobox is one template call with flags: `touches=yes`, `target=anyadjacent`,
`tm1=yes|tm#1=13`, ... Bulbapedia's *template* turns those into the side tables you
see: bullet lines, a 2x3 range diagram, a list of TMs and tutors. Rather than retype
those rules (a typo would silently flip a box), we read them out of the template's
own source (`Template:MoveInfobox`, part of the raw snapshot) and apply them:

  Range: a 2x3 grid, opponents on top, the user's side below:
        [Opponent] [Opponent] [Opponent]
        [  Self  ] [  Ally  ] [  Ally  ]
    Each box is coloured by a #switch on `target`: red = always affected,
    yellow = may be the chosen target, blue = not affected. The right-hand column only
    exists in Triple Battles.

  Variations: navbox templates such as {{Flamethrower|Ice}} expand to
    {{Variations|Flamethrower|...|special=Flamethrower • Ice Beam • Thunderbolt}},
    i.e. the move's family split into physical / special / status.
"""

from __future__ import annotations

import re

import mwparserfromhell

from .wikitext import canon, render

COLOUR = {"ED1C24": "affected", "FFBF00": "may be targeted", "709AD1": "not affected"}
# Battles box: the flags and the two sentences the template prints (yes / no). Copied from
# Template:MoveInfobox; "sound" and "field" print nothing when "no".
BATTLES = [
    ("touches", "Makes contact", "Does not make contact"),
    ("protect", "Affected by Protect", "Not affected by Protect"),
    ("magiccoat", "Affected by Magic Coat and Magic Bounce", "Not affected by Magic Coat"),
    ("snatch", "Affected by Snatch", "Not affected by Snatch"),
    ("mirrormove", "Affected by Mirror Move", "Not affected by Mirror Move"),
    ("kingsrock", "Affected by King's Rock", "Not affected by King's Rock"),
    ("sound", "Is a sound-based move", ""),
    ("field", "Usable outside of battle", ""),
]


def _matching(text: str, start: int) -> int:
    """Index just after the "}}" that closes the "{{" at `start`."""
    depth, i = 0, start
    while i < len(text) - 1:
        if text.startswith("{{", i):
            depth += 1
            i += 2
        elif text.startswith("}}", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return len(text)


def _split_top(body: str) -> list[str]:
    """Split on "|" that aren't inside {{...}} or [[...]]."""
    parts, depth, cur = [], 0, ""
    i = 0
    while i < len(body):
        two = body[i:i + 2]
        if two in ("{{", "[["):
            depth += 1; cur += two; i += 2; continue
        if two in ("}}", "]]"):
            depth -= 1; cur += two; i += 2; continue
        if body[i] == "|" and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += body[i]
        i += 1
    parts.append(cur)
    return parts


def parse_switch(body: str) -> tuple[dict[str, str], str]:
    """MediaWiki #switch cases: 'a|b=X|c=Y|Z' -> ({a: X, b: X, c: Y}, default Z).
    Cases without '=' fall through to the next value, as in MediaWiki."""
    cases, pending, default = {}, [], ""
    for part in _split_top(body):
        if "=" in part:
            k, v = part.split("=", 1)
            for key in pending + [k]:
                cases[key.strip()] = v.strip()
            pending = []
        elif part.strip():
            pending.append(part.strip())
    if pending:
        default = pending[-1]
    return cases, default


class MoveInfoboxRules:
    """Range cells, range descriptions and availability lines, read from Template:MoveInfobox."""

    def __init__(self, template: str):
        # Every range cell: a colour switch followed by its label. The first four belong to the
        # Shadow-move diagram (2x2); the last six are the normal 2x3 grid.
        cell = re.compile(r"\{\{#switch: \{\{\{target\|\}\}\}\|([^{}]*?)\}\};[^\n]*?\{\{!\}\} <small>(\w+)</small>")
        cells = [(parse_switch(m.group(1)), m.group(2)) for m in cell.finditer(template)]
        self.shadow_cells = cells[:4] if len(cells) >= 10 else []  # Colosseum/XD Shadow moves: 2x2, no Triple Battles
        self.cells = cells[-6:]
        i = template.find("{{#switch: {{{target|}}}|anyadjacent=")
        body = template[i + len("{{#switch: {{{target|}}}|"):_matching(template, i) - 2]
        self.descriptions, self.default_description = parse_switch(body)
        self.availability: list[tuple[str, str]] = []  # (flag param, text with {{{placeholders}}})
        for m in re.finditer(r"\{\{#switch: \{\{\{(\w+)\|no\}\}\}\|yes=", template):
            text = template[m.end():_matching(template, m.start()) - 2]
            text = re.sub(r"<includeonly>.*?</includeonly>", "", text, flags=re.S).lstrip("*")
            self.availability.append((m.group(1), text))

    def range_lines(self, target: str, shadow: bool = False) -> list[str]:
        cells = self.shadow_cells if shadow and self.shadow_cells else self.cells
        if not cells:
            return []
        desc = render(self.descriptions.get(target, self.default_description)).strip()
        state = [COLOUR.get(cases.get(target, default).upper(), "?") for (cases, default), _ in cells]
        labels = [label for _, label in cells]
        if len(cells) == 4:  # Shadow moves: Colosseum/XD only have Double Battles
            return [f"- **Target:** {desc}" if desc else "", "", "Positions in a battle (opponents on top, the user's side below):", "",
                    "| " + " | ".join(labels[:2]) + " |", "|---|---|", "| " + " | ".join(state[:2]) + " |",
                    "| " + " | ".join(labels[2:]) + " |", "| " + " | ".join(state[2:]) + " |", "",
                    "*affected* = the move acts on this position · *may be targeted* = the user picks one of these · *not affected* = never touched"]
        lines = [f"- **Target:** {desc}" if desc else "",
                 "", "Positions in a battle (opponents on top, the user's side below; the right-hand column only exists in Triple Battles):", "",
                 "| " + " | ".join(labels[:3]) + " |", "|---|---|---|",
                 "| " + " | ".join(state[:3]) + " |",
                 "| " + " | ".join(labels[3:]) + " |",
                 "| " + " | ".join(state[3:]) + " |", "",
                 "*affected* = the move acts on this position · *may be targeted* = the user picks one of these · *not affected* = never touched"]
        return [x for x in lines if x is not None]

    def availability_lines(self, n: dict[str, str]) -> list[str]:
        out = []
        for flag, text in self.availability:
            if n.get(flag, "no").strip().lower() == "yes":
                filled = re.sub(r"\{\{\{([^|{}]+)(?:\|[^{}]*)?\}\}\}", lambda m: n.get(m.group(1).strip(), ""), text)
                line = " ".join(render(filled).split())
                if line:
                    out.append(f"- {line}")
        return out


def infobox(lead: str) -> dict[str, str]:
    box = next((t for t in mwparserfromhell.parse(lead).filter_templates(recursive=True)
                if canon(str(t.name)) == "moveinfobox"), None)
    return {str(p.name).strip(): str(p.value).strip() for p in box.params} if box else {}


def side_tables(n: dict[str, str], rules: MoveInfoboxRules | None) -> list[str]:
    """'## Battle properties', '## Range', '## Availability' sections for one move."""
    out: list[str] = []
    battles = [yes if n.get(k, "").lower() in ("yes", "true") else no for k, yes, no in BATTLES if n.get(k)]
    battles = [b for b in battles if b]
    if battles:
        out += ["## Battle properties", ""] + [f"- {b}" for b in battles]
        if n.get("footnotes"):
            out += [f"- Note: {' '.join(render(n['footnotes']).split())}"]
        out.append("")
    target = re.sub(r"<!--.*", "", n.get("target", ""), flags=re.S).strip()
    if rules and target:
        out += ["## Range", ""] + rules.range_lines(target, shadow=n.get("type", "").strip().lower() == "shadow") + [""]
    if rules:
        avail = [f"- Introduced in Generation {render(n['gen']).strip()}"] if n.get("gen") else []
        avail += rules.availability_lines(n)
        if avail:
            out += ["## Availability", ""] + avail + [""]
    return out


def variations(wikitext: str, navboxes: dict[str, str]) -> list[str]:
    """'## Variations of the move X' from the page's navbox template(s), split by category."""
    out = []
    # Navboxes sit after the last heading (In other languages); parsing only that tail keeps this fast.
    tail = wikitext[max(0, wikitext.rfind("\n==")):]
    for t in mwparserfromhell.parse(tail).filter_templates(recursive=False):
        body = navboxes.get(canon(str(t.name)))
        if not body:
            continue
        var = next((v for v in mwparserfromhell.parse(body).filter_templates(recursive=True) if canon(str(v.name)) == "variations"), None)
        if var is None:
            continue
        pos = [str(p.value).strip() for p in var.params if not p.showkey]
        name = pos[0] if pos else str(t.name).strip()
        out += [f"## Variations of the move {name}", ""]
        for cat in ("physical", "special", "status"):
            if var.has(cat):
                moves = [m.strip() for m in render(var.get(cat).value).split("•") if m.strip()]
                out.append(f"- **{cat.title()}:** {', '.join(moves)}")
        out.append("")
    return out

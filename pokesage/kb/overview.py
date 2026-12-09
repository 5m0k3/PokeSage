"""What a game or DLC page lists, as rows: which Pokémon, moves, abilities, items and characters it adds.

Older games spread their content over many pages; newer ones (The Teal Mask, The Indigo Disk, Mochi Mayhem,
Mega Dimension) put it on one page with the same layout: Plot · Features › Characters / Pokémon (New, Returning)
/ New activities / Moves / Abilities / Items (Key, Held, Evolution, ...) · Trainers · Trivia. The page itself
stays a document; this module reads its sections by heading (not by position) and lists each thing they name:

    game, dlc, page, section, kind, name, detail
    scarlet-violet, the-teal-mask, The Teal Mask, Pokémon › Returning Pokémon, pokemon, Ekans, regional #18

The merge copies the rows to structured/games/game_contents.csv, and the metadata pass gives every dossier named
there that game and DLC (Ogerpon's dossier: dlc the-teal-mask), so a RAG filter on `dlc` finds the dossiers too.
"""

from __future__ import annotations

import re

from .games import game_ids
from .wikitext import HEADING_RE, heading_title

# Pages that are a game or a DLC (or a story expansion) as a whole, not one feature of it.
DLC_PAGES = {"The Isle of Armor", "The Crown Tundra", "Pokémon Sword and Shield Expansion Pass", "The Teal Mask",
             "The Indigo Disk", "The Hidden Treasure of Area Zero", "Mochi Mayhem", "Mega Dimension", "Daybreak",
             "Delta Episode", "Looker Episode", "Episode RR"}
GAME_PAGE = re.compile(r"^Pokémon:? [^()/]+$")

# heading words -> kind of thing listed under it (the innermost heading that matches decides). Names under
# "Characters" are links of any kind (Kitakami, Briar): the merge re-types them with entities.csv.
KINDS = [("pokemon", re.compile(r"(?i)pokémon")), ("move", re.compile(r"(?i)\bmoves?\b|\bTMs?\b")),
         ("ability", re.compile(r"(?i)abilit")), ("item", re.compile(r"(?i)\bitems?\b|berries|poké balls")),
         ("character", re.compile(r"(?i)characters?"))]
SKIP_SECTIONS = re.compile(r"(?i)gallery|logos|artwork|trivia|in other languages|references|related articles|names|music")
TEMPLATE_KIND = {"p": "pokemon", "m": "move", "a": "ability", "i": "item"}
CALL = re.compile(r"\{\{\s*(p|m|a|i|TM|rdex|Moveentrytm)\s*\|([^{}]*)\}\}", re.I)
LINK = re.compile(r"\[\[([^\]|#:]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")


def is_overview(title: str) -> bool:
    return title in DLC_PAGES or bool(GAME_PAGE.match(title) and game_ids(title.removeprefix("Pokémon").strip(": "))[0])


def _sections(wikitext: str) -> list[tuple[list[str], str]]:
    """(heading path, text) for every section; the lead has an empty path."""
    out: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []
    last = 0
    for m in HEADING_RE.finditer(wikitext):
        out.append(([t for _, t in path], wikitext[last:m.start()]))
        level = len(m.group(1))
        path = [p for p in path if p[0] < level] + [(level, heading_title(m.group(2)))]
        last = m.end()
    out.append(([t for _, t in path], wikitext[last:]))
    return out


def _kind(path: list[str]) -> str | None:
    for h in reversed(path):
        for kind, rx in KINDS:
            if rx.search(h):
                return kind
    return None


def contents(page: dict) -> list[list[str]]:
    """Rows of what a game or DLC page lists (see the module docstring); [] for other pages."""
    title = page["title"]
    if not is_overview(title):
        return []
    games, dlc = game_ids(title)
    games = games or list(page.get("games") or [])
    rows: list[list[str]] = []
    seen: set[tuple[str, str, str]] = set()
    for path, text in _sections(page["wikitext"]):
        if not path or any(SKIP_SECTIONS.search(h) for h in path):
            continue
        kind = _kind(path)
        if kind is None:
            continue
        # A game page's DLC subsections ("Features › Pokémon › The Teal Mask") are about that DLC.
        sec_dlc = next((d for h in path for d in game_ids(h)[1]), "") or (dlc[0] if dlc else "")
        status = "new" if any(re.search(r"(?i)\bnew\b|debut", h) for h in path) else \
            "returning" if any(re.search(r"(?i)returning", h) for h in path) else ""
        sub = path[-1] if kind == "item" and len(path) > 1 and not KINDS[3][1].fullmatch(path[-1]) else ""  # "key items"
        found: list[tuple[str, str, str]] = []  # (kind, name, detail)
        for m in CALL.finditer(text):
            name, args = m.group(1).lower(), [a.strip() for a in m.group(2).split("|")]
            pos = [a for a in args if "=" not in a]
            named = dict(a.split("=", 1) for a in args if "=" in a)
            if name == "rdex" and len(pos) >= 3:
                form = named.get("form", "").lstrip("-")
                found.append(("pokemon", pos[2], "; ".join(x for x in (status, form, f"regional #{pos[0]}") if x)))
            elif name == "moveentrytm" and len(pos) >= 2:
                continue  # a TM-compatibility list (who learns a TM), not content the page adds
            elif name == "tm" and len(pos) >= 2:
                found.append(("move", pos[1], f"TM{pos[0]}"))
            elif TEMPLATE_KIND.get(name) and pos:
                found.append((TEMPLATE_KIND[name], pos[0], status if name == "p" else sub if name == "i" else ""))
        if kind in ("item", "character"):
            for m in LINK.finditer(text):
                target = m.group(1).strip()
                if not re.match(r"(?i)(file|image|category)$", target.split(":")[0]):
                    found.append((kind, re.sub(r" \((?:item|game)\)$", "", target), sub if kind == "item" else ""))
        for k, name, detail in found:
            if k != kind:  # an item list names its Pokémon too ("Pichu Fur"): keep the section's own kind
                continue
            key = (k, name, sec_dlc)
            if key in seen or not name:
                continue
            seen.add(key)
            for g in games or [""]:
                rows.append([g, sec_dlc, title, " › ".join(path), k, name, detail])
    return rows


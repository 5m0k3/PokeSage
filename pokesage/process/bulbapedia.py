"""Bulbapedia pages that aren't entities -> one clean Markdown document per page.

Entities (Pokémon, moves, abilities, items, trainers, locations) are dossiers (pokesage/kb/dossiers.py).
This covers the rest:
  walkthrough   604 pages, one per part, every main-series game     -> bulbapedia/walkthrough/<game>/
  mechanics     game mechanics, terminology, battle rules            -> bulbapedia/mechanics/
  game_overview game pages (Legends: Z-A features, ...)              -> bulbapedia/game/
  npc           useful NPCs (Move Reminder, Name Rater, ...)         -> bulbapedia/npc/
  concept       generic "location" pages that aren't places (Cave, Ledge, tile types) -> bulbapedia/mechanics/
  reference     kept "List of ..." location pages (List of routes)  -> bulbapedia/reference/
  glitch        glitch pages (MissingNo., the Mew glitch, item duplication) -> bulbapedia/glitch/

Same rules as the dossiers: sections kept by heading (all except other media, names, galleries,
navigation), templates rendered (wild-encounter, trainer, item and shop tables expanded from their
own source, pokesage/kb/tables.py), one number style. Skipped, with the reason logged:
spin-off-only mechanics (GO, Pinball, Masters, ...), Super Smash Bros. stages, and stubs.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from pokesage.kb import locations
from pokesage.kb.numbers import standardize_numbers
from pokesage.kb.tables import WikiTables
from pokesage.kb import overview
from pokesage.kb.wikitext import HEADING_RE, heading_title, select_sections, to_markdown

from .scope import OUT_OF_SCOPE_GAMES
from .common import audit, finish, fresh_dir, latest_snapshot, log, unique_path, write_csv, write_doc

DROP_H2 = {"in the manga", "in animation", "in the spin-off games", "in the tcg", "names", "in other languages",
           "related articles", "references", "gallery", "music", "see also", "external links", "name origin",
           "merchandise", "artwork", "sprites", "in pokémon go", "in pokémon masters ex", "in pokémon sleep",
           "in other games", "in the anime", "in the pokémon adventures manga", "in the novel", "in the novels",
           "origin", "in pokémon books", "in the side series games",
           # game pages (added 2026-10-26): sales figures, credits and patch notes, not game facts
           "reception", "sales", "staff", "version history", "beta elements", "logos"}
DROP_SUB = {"in the manga", "in animation", "in the tcg", "gallery", "in other languages", "names", "sprites", "music",
            "in the spin-off games", "in the novel", "in the novels", "origin", "in pokémon books", "in the side series games"}
OUT_DIR = {"walkthrough": "walkthrough", "mechanics": "mechanics", "game_overview": "game", "npc": "npc",
           "concept": "mechanics", "reference": "reference", "glitch": "glitch", "trainer_class": "trainer_class"}


GROUP_ORDER = ["walkthrough", "mechanics", "npc", "trainer_class", "game_overview"]  # when a page is in several groups
FAMOUS_GLITCH = re.compile(r"MissingNo|^'M\b|Bad Egg|Glitch Egg|^List of")


def skip_reason(page: dict) -> str:
    cats = page.get("categories", [])
    title = page["title"]
    if any("glitch" in c.lower() for c in cats) or "glitch" in title.lower():
        # One page per glitch "species" ("4(h4?", "ゥ (C1)"): garbage names and broken markup, nothing players
        # search for. The glitches themselves, their lists and the famous ones (MissingNo., 'M) are kept.
        if any(c.endswith("-type glitch Pokémon") for c in cats) and not FAMOUS_GLITCH.search(title):
            return "glitch Pokémon entry"
        return "glitch"
    if re.search(r"\((stage|anime|manga|TCG)\)$", title, re.I) or any("Super Smash Bros" in c for c in cats):
        return "other media"
    # A spin-off title qualifier ("Raid Battle (GO)") drops a page; one naming a covered game ("(Let's Go, ...)") doesn't.
    if re.search(r"in Pokémon (UNITE|GO|Masters EX|Sleep)$", title) or \
            (locations.SPINOFF_TITLE.search(title) and not locations.IN_GAME.search(title)):
        return "spin-off only"
    # Then ranked like the location filter (pokesage/kb/locations.py): an in-scope game category keeps a page,
    # otherwise a spin-off category drops it ("Game mechanics" alone decides nothing).
    if set(page.get("games") or ["misc"]) <= OUT_OF_SCOPE_GAMES or locations.orre_only(cats):
        return "Colosseum/XD (out of scope)"
    if any(locations.IN_GAME.search(c) and not locations.SPINOFF.search(c) for c in cats):
        return ""
    if "champions" in (page.get("games") or []):  # Bulbapedia files Champions as a spin-off; it's in scope (eval, D5)
        return ""
    if any(locations.SPINOFF.search(c) for c in cats):
        return "spin-off only"
    return ""


def convert(page: dict, tables: WikiTables) -> str:
    w = page["wikitext"]
    keep = {heading_title(m.group(2)) for m in HEADING_RE.finditer(w) if len(m.group(1)) == 2} - DROP_H2
    kept = select_sections(w, keep, DROP_SUB, lead=True)
    md = tables.finish(to_markdown(tables.prepare(kept), page_title=page["title"]))
    return standardize_numbers(md)


def main() -> dict:
    raw = latest_snapshot("bulbapedia")
    out = fresh_dir("bulbapedia")
    pages = [json.loads(l) for l in open(raw / "pages.jsonl", encoding="utf-8")]
    tables = WikiTables({p["title"]: p["wikitext"] for p in pages if "template" in p["groups"]})
    stats: Counter = Counter()
    skipped: list[list[str]] = []
    used: set = set()
    for p in pages:
        # A mechanics page also in a game's category (Paradox Pokémon) stays a mechanic: its path doesn't move.
        group = next((g for g in GROUP_ORDER if g in p["groups"]), None)
        if not group and "location" in p["groups"]:
            # Generic pages the "Locations" category walk picked up (Cave, Ledge, tile types) and kept list pages
            # aren't places, so they get no location dossier (pokesage/kb/locations.py); they are written here.
            decision = locations.classify(p)[0]
            group = decision if decision in ("concept", "reference") else None
        if not group:
            continue
        why = skip_reason(p)
        if why == "glitch":  # tricks players look for (MissingNo., the Mew glitch): kept in their own folder
            group = "glitch"
        elif why:
            skipped.append([group, p["title"], why])
            continue
        md = convert(p, tables)
        if len(md) < 300:
            skipped.append([group, p["title"], "stub or empty after filtering"])
            continue
        folder = out / OUT_DIR[group]
        if group == "walkthrough":
            folder = folder / ((p.get("games") or ["misc"])[0])
        path = unique_path(folder, p["title"].removeprefix("Walkthrough:").removesuffix(" (Trainer class)"), used)
        stats[f"{group}:tokens"] += write_doc(path, {
            "source": "bulbapedia", "title": p["title"], "url": p["url"], "revid": p["revid"], "type": group,
            "games": p.get("games", []), "gens": p.get("gens", []), "snapshot": raw.name}, f"# {p['title']}\n\n{md}")
        stats[f"{group}:docs"] += 1
    # What each game and DLC page lists (kb/overview.py): the merge's structured/games/game_contents.csv.
    rows = [r for p in pages if "template" not in p["groups"] for r in overview.contents(p)]
    stats["game_contents_rows"] = write_csv(out / "tables" / "game_contents.csv",
                                            ["game", "dlc", "page", "section", "kind", "name", "detail"], rows)
    write_csv(out / "excluded.csv", ["group", "title", "reason"], skipped)
    stats.update(Counter(f"skipped:{r[2]}" for r in skipped))
    result = {**stats, "audit": audit(out)}
    log.info("bulbapedia: %s", {k: v for k, v in result.items() if k != "audit"})
    finish(out, "bulbapedia", raw, result)
    return result

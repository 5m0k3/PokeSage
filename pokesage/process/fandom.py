"""Fandom (pokemon.fandom.com) -> a narrow set of clean documents (decision D2 in docs/processing-plan.md).

Bulbapedia covers nearly everything Fandom does, in more depth, so only what Fandom adds is kept:
  species       the Biology section (physiology, behaviour, habitat) of each Pokémon page: an
                independent second description, useful as a paraphrase for fine-tuning   -> fandom/species/
  unique pages  locations, items, mechanics and moves that Bulbapedia has no page for (title match),
                minus stubs, "List of ..." pages and spin-off pages                     -> fandom/<group>/
  walkthroughs  every walkthrough part and game overview (a third voice for some games)  -> fandom/walkthrough/

Skipped pages are listed in excluded.csv with the reason (stub, covered by Bulbapedia, spin-off, list).
"""

from __future__ import annotations

import calendar
import json
import re
from collections import Counter

import mwparserfromhell

from pokesage.kb.expand import tidy_tables
from pokesage.kb.numbers import standardize_numbers
from pokesage.kb.wikitext import HEADING_RE, TYPES, heading_title, select_sections, to_markdown

from .common import audit, finish, fresh_dir, latest_snapshot, log, unique_path, write_csv, write_doc

DROP_H2 = {"appearances", "anime", "manga", "in the anime", "in the manga", "gallery", "sprites", "references", "reception",
           "in other languages", "names", "name origin", "origin", "etymology", "learnset", "stats", "game data",
           "game info", "evolution", "pokédex entries", "see also", "external links", "in the tcg", "trading card game",
           "pokémon go", "in super smash bros.", "navigation",
           "in spinoff games", "in spin-off games", "in the spin-off games"}
DROP_SUB = {"anime", "manga", "gallery", "sprites", "origin", "etymology", "in super smash bros.", "reception",
            "in spinoff games", "in spin-off games", "in the spin-off games"}
BIOLOGY = {"biology", "trivia"}  # species pages: the rest is covered by the dossiers
SPINOFF = re.compile(r"\((?:Mystery Dungeon|Ranger|GO|Pinball|Conquest|Masters|anime|manga|TCG|PH\d+|[A-Z]{2}\d{3})\)$|"
                     r"Styler|Pokémon GO|Mystery Dungeon")


SPINOFF_CAT = re.compile(r"(?i)ranger|mystery dungeon|pokémon go|pinball|conquest|masters|rumble|snap|anime|manga|"
                         r"trading card|tcg|unite|café|sleep|quest|stadium|colosseum battle")
CORE_CAT = re.compile(r"(?i)red|blue|yellow|gold|silver|crystal|ruby|sapphire|emerald|diamond|pearl|platinum|black|white|"
                      r"x and y|sun|moon|sword|shield|scarlet|violet|legends|let's go|generation")


def norm(title: str) -> str:
    """Loose title key: "Burn (status condition)" = "Burn", "Effort values" = "Effort value"."""
    t = re.sub(r"\s*\([^)]*\)$", "", title.lower())
    return re.sub(r"[^a-z0-9]", "", t.replace("é", "e")).removesuffix("s")


def pre(wikitext: str) -> str:
    code = mwparserfromhell.parse(wikitext)
    for t in reversed(code.filter_templates(recursive=True)):
        key = str(t.name).strip().lower()
        pos = [str(p.value).strip() for p in t.params if not p.showkey]
        named = {str(p.name).strip().lower(): str(p.value).strip() for p in t.params if p.showkey}
        new = None
        if key.title() in TYPES and not pos:
            new = key.title()  # {{Psychic}}
        elif key == "mdy" and len(pos) >= 3 and pos[0].isdigit():
            new = f"{calendar.month_name[int(pos[0])]} {pos[1]}, {pos[2]}"
        elif key in ("nihongo", "ruby") and pos:
            new = pos[0]
        elif key == "trainerb" and len(pos) >= 3:
            new = f"{pos[1]} Lv. {pos[2]}"
        elif key == "unbulleted list":
            new = "; ".join(pos)
        elif key in ("main", "gallery box", "list of games", "stub", "clear", "col-2", "col-begin", "col-end") or key.startswith("roundy"):
            new = ""
        elif key.startswith("gamebox"):
            facts = [f"- **{k.capitalize()}:** {v}" for k, v in named.items() if v and k not in ("image", "caption")]
            new = "\n" + "\n".join(facts) + "\n"
        if new is not None:
            try:
                code.replace(t, new)
            except ValueError:
                pass
    return str(code)


# Fandom tables carry some columns only as icons: "PKMN Black 2 icon.png" (the game), "Spring BW.png" (season).
ICON_WORDS = [(re.compile(r"\[\[File:PKMN ([^|\]]+?) icon\.png[^\]]*\]\]", re.I), r" \1 "),
              (re.compile(r"\[\[File:(Spring|Summer|Autumn|Winter) BW\.png[^\]]*\]\]", re.I), r"\1")]


def convert(page: dict, keep: set[str] | None, title: str) -> str:
    w = page["wikitext"]
    if keep is None:
        keep = {heading_title(m.group(2)) for m in HEADING_RE.finditer(w) if len(m.group(1)) == 2} - DROP_H2
    kept = select_sections(w, keep, DROP_SUB, lead=keep is not BIOLOGY)
    for rx, words in ICON_WORDS:
        kept = rx.sub(words, kept)
    return standardize_numbers(tidy_tables(to_markdown(pre(kept), page_title=title)))


def main() -> dict:
    raw = latest_snapshot("fandom")
    out = fresh_dir("fandom")
    bulba = {norm(json.loads(l)["title"]) for l in open(latest_snapshot("bulbapedia") / "pages.jsonl", encoding="utf-8")}
    stats: Counter = Counter()
    skipped: list[list[str]] = []
    used: set = set()
    for line in open(raw / "pages.jsonl", encoding="utf-8"):
        p = json.loads(line)
        group, title = p["groups"][0], p["title"]
        why = ""
        if "{{stub" in p["wikitext"].lower():
            why = "stub"
        elif title.startswith("List of") or SPINOFF.search(title):
            why = "list or spin-off page"
        elif group not in ("species", "walkthrough", "game_overview") and norm(title) in bulba:
            why = "covered by Bulbapedia"
        elif group not in ("species", "walkthrough", "game_overview") and any(SPINOFF_CAT.search(c) for c in p.get("categories", [])) \
                and not any(CORE_CAT.search(c) for c in p.get("categories", []) if not SPINOFF_CAT.search(c)):
            why = "list or spin-off page"
        if why:
            skipped.append([group, title, why])
            continue
        if group == "species":
            md = convert(p, BIOLOGY, title)
            folder = "species"
        else:
            md = convert(p, None, title)
            folder = {"game_overview": "walkthrough"}.get(group, group)
        if len(md) < 300:
            skipped.append([group, title, "too short after filtering"])
            continue
        path = unique_path(out / folder, title.replace("/", " - "), used)
        role = "paraphrase" if group == "species" else "unique" if group not in ("walkthrough", "game_overview") else "walkthrough"
        stats[f"{folder}:tokens"] += write_doc(path, {
            "source": "fandom", "title": title, "url": p["url"], "revid": p["revid"], "type": group, "role": role,
            "games": p.get("games", []), "gens": p.get("gens", []), "snapshot": raw.name},
            f"# {title}\n\n" + (f"## Biology\n\n{md}" if group == "species" and not md.lstrip().startswith("#") else md))
        stats[f"{folder}:docs"] += 1
    write_csv(out / "excluded.csv", ["group", "title", "reason"], skipped)
    stats.update(Counter(f"skipped:{r[2]}" for r in skipped))
    result = {**stats, "audit": audit(out)}
    log.info("fandom: %s", {k: v for k, v in result.items() if k != "audit"})
    finish(out, "fandom", raw, result)
    return result

"""Which Bulbapedia "location" pages are real places in the games we cover.

The ingest's category walk for "Locations" also reached sub-categories such as Obstacles, Weather
conditions and Locations by type, and Bulbapedia files spin-off places (Pokémon Ranger's Almia,
Conquest's Ransei, Pokopia, ...) under the same tree. No single signal is reliable: spin-offs are
often tagged only with a bare game name ("Pokémon UNITE"), real in-game places carry stray manga or
trophy categories (Meteor Village, Lumiose Gym), and 365 pages have no region in their infobox.
So the evidence is ranked (`classify`), and every decision is written out for review.

  concept    a generic page (Fog, Cave, Ledge, tile types): written as a mechanics document instead
  reference  a "List of ..." page worth keeping (List of routes): a reference document
  drop       out of scope, or an index-number / other-language list
  location   a place in a covered game: gets a location dossier
"""

from __future__ import annotations

import re

import mwparserfromhell

from .wikitext import canon, render

# Games in the README coverage table (plus DLCs and HGSS's Pokéwalker), as Bulbapedia names them in categories.
IN_GAME = re.compile(r"Red, Blue and Yellow|Gold, Silver and Crystal|Ruby and Sapphire|Emerald|FireRed and LeafGreen|"
                     r"Diamond and Pearl|Platinum|HeartGold and SoulSilver|Black and White|"
                     r"Black 2 and White 2|X and Y|Omega Ruby|Sun and Moon|Ultra Sun|Let's Go|Sword and Shield|"
                     r"Isle of Armor|Crown Tundra|Brilliant Diamond|Legends: Arceus|Scarlet and Violet|Teal Mask|"
                     r"Indigo Disk|Legends: Z-A|Mega Dimension|Pokéwalker|^Pokémon (?:Red|Blue|Yellow|Gold|Silver|"
                     r"Crystal|Ruby|Sapphire|Emerald|FireRed|Diamond|Pearl|Platinum|HeartGold|Black|White|X|Sun|Moon|"
                     r"Ultra|Sword|Shield|Brilliant|Legends|Scarlet|Violet)\b", re.I)
SPINOFF = re.compile(r"(?i)\branger\b|almia|oblivia|fiore|\bsnap\b|lental|conquest|ransei|mystery dungeon|pinball|rumble|"
                     r"pokémon duel|pokémon sleep|pokémon masters|pasio|pokémon go\b|pokémon unite|pokémon champions|pokopia|dream radar|trozei|card gb|"
                     r"gb islands|\btcg\b|trading card|battle revolution|pokétopia|poképark|detective pikachu|ryme city|"
                     r"smash bros|pokémon quest|café mix|typing adventure|pokémon channel|pokkén|carmonte|picross|"
                     r"pokémon stadium|pokémon puzzle|pokémon dash|pokémon shuffle|channel locations|pokémon friends")
MEDIA = re.compile(r"(?i)manga|anime|animated|adventures|electric tale|trophies|pokémon pocket monsters|movie")
IN_REGION = {"kanto", "johto", "hoenn", "sinnoh", "unova", "kalos", "alola", "galar", "hisui", "paldea", "kitakami",
             "blueberry academy", "sevii", "sevii islands", "lumiose city", "hyperspace lumiose", "ultra space"}
CONCEPT_CATS = {"Locations by type", "Obstacles", "Special tiles", "Weather conditions", "Game mechanics", "Terminology",
                "Methods of obtaining Pokémon", "Pokémon world", "Roaming Pokémon"}
DROP_LISTS = re.compile(r"^List of (?:locations (?:by index number|in other languages)|animated series|manga)", re.I)
SPINOFF_TITLE = re.compile(r"\((?:[^)]*(?:Ranger|Snap|Conquest|Mystery Dungeon|Rumble|Pinball|Duel|Sleep|Masters|"
                           r"Detective Pikachu|PokéPark|Battle Revolution|Stadium|TCG|GO|Trozei|Quest|UNITE|anime|manga|PMTA)[^)]*)\)$", re.I)


# Colosseum and XD are out of scope (README): pages filed only under them, Orre or their Shadow moves.
ORRE_CATS = re.compile(r"^(?:Pokémon (?:Colosseum|XD)(?: walkthrough)?|(?:Colosseum|XD|Orre) (?:locations|characters|Legendary Pokémon)"
                       r"|Shadow moves|Cipher)$")


def orre_only(cats: list[str]) -> bool:
    """Filed under Colosseum/XD/Orre and under no covered game or region (Herb Shop, also in Hoenn, stays)."""
    in_scope = any((IN_GAME.search(c) and not SPINOFF.search(c)) or c.removesuffix(" locations").lower() in IN_REGION for c in cats)
    return not in_scope and any(ORRE_CATS.match(c) for c in cats)


def _lead(wikitext: str) -> str:
    m = re.search(r"(?m)^==", wikitext)
    return wikitext[: m.start()] if m else wikitext


LOCATION_BOXES = {"infoboxlocation", "routeinfobox", "towninfobox", "gyminfobox", "locationinfobox"}


def infobox_region(wikitext: str) -> tuple[bool, str]:
    """(has a location infobox, its region in lower case)."""
    for t in mwparserfromhell.parse(_lead(wikitext)).filter_templates(recursive=True):
        c = canon(str(t.name))
        if c in LOCATION_BOXES:  # not any infobox: Fog has a WeatherInfobox
            region = render(t.get("region").value).strip().lower() if t.has("region") else ""
            return True, region.strip("[] ")
    return False, ""


def classify(page: dict) -> tuple[str, str, str]:
    """(decision, rule, evidence) for one page of the location group. See the module docstring."""
    title, cats = page["title"], page.get("categories", [])
    has_box, region = infobox_region(page["wikitext"])
    loc_cat = any(c == "Locations" or c.endswith(" locations") for c in cats)
    if DROP_LISTS.search(title):
        return "drop", "index or language list", title
    if title.startswith("List of"):
        return "reference", "list page", title
    if any("glitch" in c.lower() for c in cats) or "glitch" in title.lower():
        return "drop", "glitch", ""
    if orre_only(cats):
        return "drop", "Colosseum/XD (out of scope)", next(c for c in cats if ORRE_CATS.match(c))
    games = [c for c in cats if IN_GAME.search(c) and not SPINOFF.search(c)]
    spin = [c for c in cats if SPINOFF.search(c)] + ([title] if SPINOFF_TITLE.search(title) else [])
    regions = [c for c in cats if c.removesuffix(" locations").lower() in IN_REGION]
    # A generic page (Fog, Cave, Honey Tree, "Pokémon world"): no place infobox, no game or region of its own.
    if not has_box and not games and not regions and not spin and set(cats) & CONCEPT_CATS:
        return "concept", "not a place", "; ".join(sorted(set(cats) & CONCEPT_CATS))
    if games:
        return "location", "in-scope game", games[0]
    if spin:
        return "drop", "spin-off game", spin[0]
    if regions or region in IN_REGION:
        return "location", "in-scope region", regions[0] if regions else region
    if (region and region not in ("no", "none", "unknown") and not region.startswith("region")) or SPINOFF.search(region):
        return "drop", "out-of-scope region", region
    if any(MEDIA.search(c) for c in cats):
        return "drop", "other media only", next(c for c in cats if MEDIA.search(c))
    # No metadata either way: let the opening text decide (game and region names vs spin-off names).
    text = render(_lead(page["wikitext"]))[:2000]
    ins = len(IN_GAME.findall(text)) + sum(text.count(r.title()) for r in IN_REGION)
    outs = len(SPINOFF.findall(text))
    if ins > outs:
        return "location", "text (in-scope names)", f"{ins} vs {outs}"
    return "drop", "no in-scope evidence (review)", f"{ins} vs {outs}"


SPINOFF_HEADING = re.compile(r"(?i)^(?:in )?(?:the )?pokémon (?:ranger|snap|conquest|mystery dungeon|pinball|rumble|duel|sleep|"
                             r"masters|go|unite|champions|pokopia|trozei|battle revolution|poképark|quest|stadium|"
                             r"trading card game|card gb|dream radar|shuffle)\b|^in the (?:anime|manga|tcg)\b")


def spinoff_heading(title: str) -> bool:
    """A section about a spin-off inside a kept page: "In Pokémon Ranger", "Pokémon Mystery Dungeon"."""
    return bool(SPINOFF_HEADING.search(title))

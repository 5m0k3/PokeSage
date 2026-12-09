"""Entity dossiers: one dense Markdown "one-pager" per Pokémon, trainer, move, ability, item.

    python -m pokesage.kb.dossiers                # all kinds
    python -m pokesage.kb.dossiers pokemon move   # just these

Why: the facts about Charizard are spread over 15 PokeAPI tables, 9 Showdown
files, Smogon JSON and a 100 KB wiki page. A retriever (Phase 5) or a
fine-tuning data builder (Phase 6) works much better on one compact document
per entity. This is "entity-centric denormalisation": the same facts, copied
into one place per entity, on purpose.

Each dossier combines:
  - Bulbapedia's encyclopedia sections, filtered by heading (its pages follow
    strict templates, so "keep Biology, drop In animation" is reliable), and
    rendered from wikitext to Markdown (pokesage/kb/wikitext.py)
  - a structured header from Showdown: types, abilities, base stats per
    generation, tiers (numbers come from data, never from prose)
  - for Pokémon, Smogon's competitive analysis and sets

Input: the latest raw snapshot of each source (read only, never modified).
Output: data/processed/dossiers/<kind>/<name>.md + index.jsonl + manifest.json.
Learnsets are deliberately left out (~8k tokens of tables per Pokémon); they
belong to the SQL tools in Phase 2.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from collections import Counter
from typing import Any, Iterator

from pokesage.ingest.common import DATA_DIR, log, setup_logging, write_manifest
from pokesage.ingest.spotcheck import latest_snapshot

import mwparserfromhell

from . import wikitext as wt
from . import formulas, locations, movedata
from .aliases import Aliases
from .evolution import Evolutions
from .games import game_ids
from .numbers import standardize_numbers
from .tables import WikiTables
from .wikitext import EVO, HEADING_RE, STAT_TEMPLATES, STRAY_TAG, canon, heading_title, render, select_sections, to_markdown

# Self-contained on purpose: a retrieval chunk holding only this section must still be correct.
TYPE_NOTE = ("*These matchups are for Generation IX. Earlier games differ: Generation II added the Dark and Steel types, "
             "and Generation VI added Fairy and removed Steel's resistance to Ghost and Dark. Some Pokémon also had "
             "different types in earlier generations (for example, Clefairy was Normal until Generation V). For an "
             "earlier game, use that generation's types and type chart.*")

OUT = DATA_DIR / "merged" / "unstructured" / "dossiers"  # dossiers live in the merged corpus (pokesage/merge)

# What to keep per kind. Section names are lower-cased H2 titles; `drop` removes
# subsections (any depth) inside the kept ones.
SPECS: dict[str, dict[str, Any]] = {
    "pokemon": {
        "group": "species",
        "title": re.compile(r"^(.+) \(Pokémon\)$"),
        "keep": {"biology", "game data", "trivia"},
        "drop": {"npc appearances", "pokédex entries", "in side games", "learnset",
                 "side game data", "sprites", "other sprites", "pokéathlon stats", "wild area news",
                 "poké portal news", "in events", "origin", "name origin", "concept and development",
                 "merchandise"},
    },
    "trainer": {
        "group": "trainer",
        # Skip spin-off/anime versions such as "Allister (Masters)"; keep "Red (game)".
        "title": re.compile(r"^([^()]+?)(?: \(game\))?$"),
        "keep": {"in the core series games", "trivia"},
        "require": {"in the core series games"},  # Trivia alone (anime-only characters) isn't enough
        # FireRed/LeafGreen Fame Checker rumours and PokéNav call transcripts: game UI flavour, not facts
        "drop": {"fame checker", "trainer's eyes/match call", "trainer's eyes/match call/trainer's eye",
                 "trainer's eyes", "match call"},
    },
    # Story characters who don't battle, or whose page isn't in a trainer category (Professor Turo, Rose, Briar,
    # the Legends: Arceus cast, "Ogerpon (game)"). Same page layout as trainers, so the same rules (added 2026-10-26).
    "character": {
        "group": "character",
        "title": re.compile(r"^([^()]+?)(?: \(game\))?$"),
        # Some pages say "In the games" or "History" (Aaron's Beautifly, the Ancient hero): accepted when the page is
        # in a core game's character category ("Brilliant Diamond and Shining Pearl characters"), see build_one.
        "keep": {"in the core series games", "in the games", "history", "trivia"},
        "require": {"in the core series games", "in the games", "history"},
        "drop": {"fame checker", "trainer's eyes/match call", "trainer's eyes", "match call", "quotes"},
        # already another kind of dossier: a trainer (Kieran, Nemona), an item (Rotom Phone), a place, a species
        "skip_groups": {"trainer", "item", "location", "species"},
    },
    "move": {
        "group": "move",
        "title": re.compile(r"^(.+) \(move\)$"),
        "keep": {"effect", "description", "trivia"},
        "drop": set(),
    },
    "ability": {
        "group": "ability",
        "title": re.compile(r"^(.+) \(Ability\)$"),
        "keep": {"description", "effect", "trivia"},
        "drop": set(),
    },
    "item": {
        "group": "item",
        "title": re.compile(r"^([^()]+?)(?: \(item\))?$"),
        "keep": {"in the core series games", "trivia"},
        # Distribution = event giveaways (dates, codes); "As a held item" = the same list for held items
        "drop": {"gallery", "distribution", "as a held item"},
    },
    "location": {
        "group": "location",
        "title": re.compile(r"^(.+)$"),
        # Location pages vary too much for a keep-list (Layout, Obstacles, Special encounters, Wild zones, ...),
        # so every H2 is kept except these: other media, names, navigation, galleries, music, spin-off games.
        "keep": None,
        "drop_h2": {"in the manga", "in animation", "in the spin-off games", "in the tcg", "names", "in other languages",
                    "related articles", "references", "gallery", "music", "see also", "external links", "name origin",
                    "merchandise", "etymology and design concept", "artwork", "preview", "trainer tips", "sleep styles",
                    "pokémon pinchers", "team dim sun", "go-rock squad", "armies", "duelists", "members and decks",
                    "in the pokémon masters ex", "in pokémon sleep", "in pokémon go", "origin"},
        "drop": {"in the manga", "in animation", "in the tcg", "gallery", "in other languages", "names", "music", "origin"},
        "skip_categories": {"Animated series-exclusive locations", "Manga-exclusive locations", "TCG-exclusive locations"},
        "skip_title": re.compile(r"\((?:stage|anime|manga|TCG|Masters|Pinball|Ranger|Mystery Dungeon|GO)\)$", re.I),
    },
}
KINDS = [*SPECS, "formula"]  # formula dossiers come from pokesage/kb/formulas.py
REGIONS = ["Kanto", "Johto", "Hoenn", "Sinnoh", "Unova", "Kalos", "Alola", "Galar", "Hisui", "Paldea", "Kitakami",
           "Blueberry Academy", "Orre", "Lumiose City"]
# Key items like the Gear or Sun Shard have no Orre category, only this sentence in the lead.
ORRE_EXCLUSIVE = re.compile(r"exclusive to\W*(?:g\|)?(?:Pokémon )?(?:Colosseum|XD)\b")  # "{{g|Colosseum}}"

# Smogon formats, most authoritative first: the dossier carries the full analysis
# for the first one present and a one-line build for every other format.
FORMAT_ORDER = ["ou", "ubers", "uu", "ru", "nu", "pu", "zu", "lc", "doublesou", "nationaldex", "monotype", "1v1"]
STATS = ["hp", "atk", "def", "spa", "spd", "spe"]


def to_id(name: str) -> str:
    """Showdown's id scheme: 'Ice Beam' -> 'icebeam', 'Farfetch’d' -> 'farfetchd'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


# One file-name rule for every processor (accents folded to ASCII: "Énergie" -> "energie").
from pokesage.process.common import slug  # noqa: E402
from pokesage.process.scope import english_only  # noqa: E402
from pokesage.merge import review  # noqa: E402


def strip_html(text: str) -> str:
    text = re.sub(r"</p>\s*<p>", "\n\n", text)
    text = re.sub(r"\s*<li>\s*", "\n- ", text)  # list items on their own lines, not joined into one 9k-char line
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip()


# --------------------------------------------------------------- structured data
class Structured:
    """Showdown (per generation) and Smogon data, indexed for lookups."""

    def __init__(self) -> None:
        self.showdown_dir = latest_snapshot("showdown")
        self.smogon_dir = latest_snapshot("smogon")
        sd = json.loads((self.showdown_dir / "manifest.json").read_text())
        sm = json.loads((self.smogon_dir / "manifest.json").read_text())
        self.versions = {"showdown": f"{self.showdown_dir.name} (@pkmn/dex {sd['upstream']['npm_packages'].get('@pkmn/dex')})",
                         "smogon": f"{self.smogon_dir.name} (commit {sm['upstream']['commit'][:10]})"}
        self.species: dict[int, dict[int, dict]] = {}  # gen -> national dex number -> base-forme record
        self.by_id: dict[str, dict[int, dict[str, dict]]] = {"moves": {}, "abilities": {}, "items": {}}
        for g in range(1, 10):
            gdir = self.showdown_dir / f"gen{g}"
            self.species[g] = {s["num"]: s for s in json.loads((gdir / "species.json").read_text()) if not s.get("forme")}
            for kind in self.by_id:
                self.by_id[kind][g] = {x["id"]: x for x in json.loads((gdir / f"{kind}.json").read_text())}
        self.pokeapi_dir = latest_snapshot("pokeapi")
        pa = json.loads((self.pokeapi_dir / "manifest.json").read_text())
        self.versions["pokeapi"] = f"{self.pokeapi_dir.name} (commit {pa['upstream']['commit'][:10]})"
        self.evolutions = Evolutions(self.pokeapi_dir / "csv")
        self.analyses = {g: self._json(f"analyses/gen{g}.json") for g in range(1, 10)}
        # Bulbapedia templates the move dossiers read: the infobox's own rules and the variation navboxes.
        self.move_rules: movedata.MoveInfoboxRules | None = None
        self.navboxes: dict[str, str] = {}
        templates = {}
        for page in iter_pages("template"):
            templates[page["title"]] = page["wikitext"]
            if page["title"] == "Template:MoveInfobox":
                self.move_rules = movedata.MoveInfoboxRules(page["wikitext"])
            else:
                self.navboxes[canon(page["title"].removeprefix("Template:"))] = page["wikitext"]
        self.sets = {g: self._json(f"sets/gen{g}.json") for g in range(1, 10)}
        self.tables = WikiTables(templates)  # wild-encounter, trainer, item and shop tables (location dossiers)
        self.pokedex = pokedex_entries(self.pokeapi_dir / "csv")
        self.aliases = Aliases(self.showdown_dir, self.pokeapi_dir / "csv")  # "Also known as" (kb/aliases.py)

    def _json(self, rel: str) -> dict:
        p = self.smogon_dir / rel
        return json.loads(p.read_text()) if p.exists() else {}

    def latest(self, kind: str, key: str) -> tuple[int, dict] | None:
        for g in range(9, 0, -1):
            rec = self.species[g].get(key) if kind == "species" else self.by_id[kind][g].get(key)
            if rec:
                return g, rec
        return None


def pokedex_entries(csv_dir) -> dict[int, list[str]]:
    """National Dex number -> '- **Red, Blue:** text' lines, games with identical text grouped, in game order."""
    import csv

    def rows(name):
        with open(csv_dir / f"{name}.csv", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    vname = {r["version_id"]: r["name"] for r in rows("version_names") if r["local_language_id"] == "9"}
    order = {r["id"]: (int(r["version_group_id"]), int(r["id"])) for r in rows("versions")}
    vg_order = {r["id"]: int(r["order"]) for r in rows("version_groups")}
    out: dict[int, dict[str, list[str]]] = {}
    for r in sorted((r for r in rows("pokemon_species_flavor_text") if r["language_id"] == "9"),
                    key=lambda r: (vg_order.get(str(order[r["version_id"]][0]), 0), order[r["version_id"]][1])):
        t = r["flavor_text"].replace("\xad\n", "").replace("\xad", "").replace("-\n", "-")
        t = " ".join(t.replace("\x0c", " ").split())
        out.setdefault(int(r["species_id"]), {}).setdefault(t, []).append(vname.get(r["version_id"], r["version_id"]))
    return {k: [f"- **{', '.join(dict.fromkeys(games))}:** {t}" for t, games in v.items()] for k, v in out.items()}


def history(rows: list[tuple[int, Any]]) -> list[tuple[str, Any]]:
    """[(1, a), (2, a), (3, b)] -> [('Gen 1–2', a), ('Gen 3', b)]: collapse runs of equal values."""
    out: list[list[Any]] = []
    for g, v in rows:
        if out and out[-1][2] == v and out[-1][1] == g - 1:
            out[-1][1] = g
        else:
            out.append([g, g, v])
    return [(f"Gen {a}" if a == b else f"Gen {a}–{b}", v) for a, b, v in out]


def fling(wikitext: str) -> list[str]:
    """Fling power (and effect, for berries) from the item infobox."""
    for t in mwparserfromhell.parse(lead(wikitext)).filter_templates(recursive=True):
        c = canon(str(t.name))
        if c in ("iteminfobox/fling", "iteminfobox/flingeffect"):
            pos = [" ".join(render(p.value).split()) for p in t.params if not p.showkey]
            if pos and pos[0]:
                effect = f" · **Fling effect:** {pos[1]}" if len(pos) > 1 and pos[1] and pos[1].lower() != "none" else ""
                return [f"- **Fling power:** {pos[0]}{effect}"]
    return []


def lead(wikitext: str) -> str:
    """Text before the first heading, where the infobox lives. Parsing only this (not a 100 KB page,
    recursively) is what keeps the build at seconds instead of minutes."""
    m = re.search(r"(?m)^==", wikitext)
    return wikitext[: m.start()] if m else wikitext


# Bulbapedia's gendercode: 255 = genderless, else the share of females in 256ths.
GENDER = {0: "100% male", 31: "87.5% male, 12.5% female", 63: "75% male, 25% female", 127: "50% male, 50% female",
          191: "25% male, 75% female", 223: "12.5% male, 87.5% female", 254: "100% female", 255: "genderless"}


def infobox_facts(wikitext: str) -> list[str]:
    """Gender ratio, catch rate, height and weight from the Pokémon Infobox, per form.

    The infobox numbers its forms: form1/height-m/weight-kg, form2/height-m2/weight-kg2, ...
    A form without its own value shares the first form's, so it isn't repeated.
    """
    box = next((t for t in mwparserfromhell.parse(lead(wikitext)).filter_templates(recursive=True)
                if canon(str(t.name)) == "pokémoninfobox"), None)
    if box is None:
        return []
    n = {str(p.name).strip(): render(p.value).strip() for p in box.params}
    count = int(m.group(0)) if (m := re.match(r"\d+", n.get("forme", ""))) else 1
    names = [n.get("form1") or n.get("name", "")] + [n.get(f"form{i}") or f"Form {i}" for i in range(2, count + 1)]

    def per_form(field: str, unit: str = "") -> str:
        vals = [(names[i], n.get(f"{field}{'' if i == 0 else i + 1}")) for i in range(len(names))]
        vals = [(f, v) for f, v in vals if v]
        if len({v for _, v in vals}) <= 1:  # one value for every form
            return f"{vals[0][1]}{unit}" if vals else ""
        return "; ".join(f"{f}: {v}{unit}" for f, v in vals)

    lines = []
    if code := n.get("gendercode", ""):
        lines.append(f"- **Gender ratio:** {GENDER.get(int(code), f'gendercode {code}') if code.isdigit() else code}")
    if catch := per_form("catchrate"):
        lines.append(f"- **Catch rate:** {catch}")
    if h := per_form("height-m", " m"):
        lines.append(f"- **Height:** {h}")
    if w := per_form("weight-kg", " kg"):
        lines.append(f"- **Weight:** {w}")
    if count > 1:
        lines.insert(0, f"- **Forms:** {', '.join(names)}")
    return lines


# Trainer infobox fields, in the order they're shown. Values come from Character Infobox
# (personal details), /Game (games, class) and /Team (one per role), or the older CharInfobox.
PROFILE = [("Age", "age"), ("Gender", "gender"), ("Height", "height"), ("Eye color", "eyes"), ("Hair color", "hair"),
           ("Hometown", "hometown"), ("Region", "region"), ("Relatives", "relatives"), ("Trainer class", "trainerclass"),
           ("Generation", "generation"), ("Games", "games")]
FLAG = {"yes", "no", ""}
# Profile entries the page itself tags as manga/anime/other media, e.g. "Celestic Town (Pokémon Adventures)".
MEDIA = re.compile(r"\((?:[^()]*\b(?:Adventures|PTS|anime|Animated series|manga|Origins|Generations|Evolutions|Journeys|"
                   r"the Series|Masters|Twilight Wings)\b|[A-Z]{1,3}\d{3}\b)[^()]*\)", re.I)


def trainer_profile(wikitext: str) -> list[str]:
    """The side table of a trainer page as '- **Tag:** value' lines (only tags that have a value)."""
    def clean(v: str) -> str:
        v = re.sub(r"(?s)<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", v)  # footnotes, even ones holding markup
        parts = [STRAY_TAG.sub("", x).strip(" ,") for x in render(v).splitlines() if x.strip(" ,")]
        return "; ".join(x for x in parts if not MEDIA.search(x))  # keep game facts only

    boxes = {"main": [], "game": [], "team": []}
    # recursive=True: an unclosed '' in a hatnote ("''Maxi redirects here...") makes the parser wrap the
    # rest of the page, infobox included, in an italic tag (Steven Stone, Crasher Wake).
    for t in mwparserfromhell.parse(lead(wikitext)).filter_templates(recursive=True):
        kind = {"characterinfobox": "main", "charinfobox": "main", "characterinfobox/game": "game",
                "characterinfobox/team": "team"}.get(canon(str(t.name)))
        if kind:
            boxes[kind].append({str(p.name).strip(): clean(str(p.value)) for p in t.params})
    if not any(boxes.values()):
        return []
    merged: dict[str, list[str]] = {}
    for b in boxes["main"] + boxes["game"]:
        for k, v in b.items():
            k = "generation" if k == "gen" else k
            if v and v.lower() not in FLAG and v not in merged.setdefault(k, []):
                merged[k].append(v)
    lines = [f"- **{label}:** {'; '.join(merged[k])}" for label, k in PROFILE if merged.get(k)]

    # One /Team template per role (Giovanni: Team Rocket Boss, Viridian Gym Leader, ...): keep each rank with its team.
    teams = [b for b in boxes["team"] if b.get("member") or b.get("rank")]
    old = boxes["main"][0] if boxes["main"] else {}
    if not teams and old.get("team", "").lower() not in FLAG:
        teams = [{"member": old["team"]}]
    if teams:
        lines.append(f"- **Member of:** {'; '.join(dict.fromkeys(b['member'] for b in teams if b.get('member')))}")
        ranks = [f"{b['rank']} ({b['member']})" if len(teams) > 1 and b.get("member") else b["rank"] for b in teams if b.get("rank")]
        if ranks:
            lines.append(f"- **Rank:** {'; '.join(ranks)}")
    leader = [b["domain"] for b in teams if b.get("domain")] or ([old["leader"]] if old.get("leader", "").lower() not in FLAG else [])
    if leader:
        lines.append(f"- **Leader of:** {'; '.join(leader)}")
    badges = [b["reward"] for b in teams if b.get("reward") and b.get("rewardtype", "badge").lower() in ("badge", "")]
    if badges:
        lines.append(f"- **Badge:** {'; '.join(badges)}")
    spec = [b["specialty"] for b in teams if b.get("specialty")] or \
           ([old["type"]] if old.get("specialist", "").lower() == "yes" and old.get("type") else [])
    if spec:
        lines.append(f"- **Specializes in:** {'; '.join(spec)}")
    return lines


LOCATION_BOXES = {"infoboxlocation", "routeinfobox", "towninfobox", "gyminfobox"}  # not the anime location box
LOCATION_FIELDS = [("Region", ("region",)), ("Introduced in", ("generation",)), ("Route number", ("number",)),
                   ("Location", ("location",)), ("Terrain", ("type",)), ("Town Map description", ("mapdesc",)),
                   ("Slogan", ("slogan",)), ("Gym", ("gym",)), ("Gym Leader", ("leader",)), ("Badge", ("badge",))]


def location_profile(wikitext: str) -> list[str]:
    """The location side table: region, generation, neighbours, Town Map text, Gym (only fields that are set)."""
    vals: dict[str, str] = {}
    for t in mwparserfromhell.parse(lead(wikitext)).filter_templates(recursive=True):
        c = canon(str(t.name))
        if c not in LOCATION_BOXES:
            continue
        for p in t.params:
            k = str(p.name).strip()
            raw = re.split(r"\{\||\n\s*(?:[|!]|\{\{!\}\})", str(p.value))[0]  # a table nested in an infobox field (Team Star bases) isn't a value
            v = "; ".join(x.strip(" ,") for x in render(re.sub(r"(?s)<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", raw)).splitlines()
                          if x.strip(" ,"))
            if v and v.lower() not in FLAG and k not in vals:
                vals[k] = STRAY_TAG.sub("", v)
        if c == "gyminfobox" and vals.get("type"):
            vals["gymtype"] = vals.pop("type")
    lines = []
    for label, keys in LOCATION_FIELDS:
        v = next((vals[k] for k in keys if vals.get(k)), "")
        if label == "Introduced in" and v.isdigit():
            v = f"Generation {v}"
        if v:
            lines.append(f"- **{label}:** {v}")
    if vals.get("gymtype"):
        lines.append(f"- **Gym type:** {vals['gymtype']}")
    near = [f"{d}: {vals[d]}" for d in ("north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest",
                                         "surf", "up", "down") if vals.get(d)]
    if near:
        lines.append(f"- **Connects to:** {'; '.join(near)}")
    return lines


DEX_GAMES = {7: "Sun, Moon, Ultra Sun and Ultra Moon", 8: "Sword and Shield", 9: "Scarlet and Violet"}
# Trivia about the anime or manga is out of scope (their sections are dropped too), and a child bullet under it
# reads as game trivia once it stands alone ("She is also the only one to use..." under an Ash bullet).
MEDIA_TRIVIA = re.compile(r"\b(?:Ash|anime|animated series|episodes?|Pokémon Adventures|manga)\b")


def drop_media_trivia(body: str) -> str:
    """Remove anime/manga bullets, with every bullet nested under them, from the Trivia section."""
    head = body.find("\n## Trivia")
    if head < 0:
        return body
    end = body.find("\n## ", head + 1)
    end = len(body) if end < 0 else end
    out, skip = [], None  # skip: indent of the bullet being dropped
    for line in body[head:end].split("\n"):
        indent = len(line) - len(line.lstrip())
        if skip is not None and (indent > skip or not line.strip()):
            continue
        skip = indent if line.lstrip().startswith("- ") and MEDIA_TRIVIA.search(line) else None
        if skip is None:
            out.append(line)
    return body[:head] + "\n".join(out) + body[end:]


def pokemon_header(sd: Structured, ndex: int, wikitext: str = "") -> list[str]:
    found = sd.latest("species", ndex)
    if not found:
        return []
    g, s = found
    abil = ", ".join(f"{v} (hidden)" if k == "H" else v for k, v in s.get("abilities", {}).items())
    evo = " · ".join(x for x in (f"**Evolves from:** {s['prevo']}" if s.get("prevo") else "",
                                 f"**Evolves into:** {', '.join(s['evos'])}" if s.get("evos") else "") if x)
    lines = [f"- **National Dex:** #{ndex:04d} · **Types:** {'/'.join(s['types'])} · **Abilities:** {abil}"]
    lines += infobox_facts(wikitext)
    if evo:
        lines.append(f"- {evo}")
    tiers = " · ".join(f"{label} {s[k]}" for k, label in (("tier", "Singles"), ("doublesTier", "Doubles"), ("natDexTier", "National Dex")) if s.get(k))
    if tiers:
        lines.append(f"- **Smogon tiers (Gen {g}):** {tiers}")
    rows = [(gen, (tuple(sd.species[gen][ndex]["types"]), tuple(sd.species[gen][ndex]["baseStats"][k] for k in STATS)))
            for gen in range(1, 10) if ndex in sd.species[gen]]
    lines.append("- **Base stats and types by generation** (HP/Atk/Def/SpA/SpD/Spe; Gen 1 SpA = SpD = Special):")
    lines += [f"  - {span}: {'/'.join(types)}, {'/'.join(map(str, stats))} (total {sum(stats)})" for span, (types, stats) in history(rows)]
    missing = [gen for gen in range(s.get("gen", 1), 10) if ndex not in sd.species[gen]]
    if missing:  # Showdown's per-gen dex is one game pair's: Gen 8 = Sword/Shield, so BDSP-only Pokémon still exist
        lines.append("  - Not in " + ", ".join(f"{DEX_GAMES[g]} (Gen {g})" if g in DEX_GAMES else f"the main games of Gen {g}"
                                               for g in missing))
    return lines


def battle_header(sd: Structured, kind: str, name: str) -> list[str]:
    key = to_id(name)
    found = sd.latest(kind, key)
    if not found:
        return []
    g, x = found
    lines = []
    if kind == "moves":
        lines.append(f"- **Type:** {x['type']} · **Category:** {x['category']} · **Power:** {x['basePower'] or '—'} · "
                     f"**Accuracy:** {'—' if x['accuracy'] is True else x['accuracy']} · **PP:** {x['pp']} · **Priority:** {x['priority']}")
        rows = [(gen, (m["type"], m["category"], m["basePower"], m["accuracy"], m["pp"]))
                for gen in range(1, 10) if (m := sd.by_id["moves"][gen].get(key))]
        hist = history(rows)
        if len(hist) > 1:
            lines.append("- **Changes by generation** (type, category, power, accuracy, PP):")
            lines += [f"  - {span}: {', '.join('—' if v is True else str(v) for v in vals)}" for span, vals in hist]
    desc = x.get("desc") or x.get("shortDesc")
    if desc:
        lines.append(f"- **In battle (Showdown, Gen {g}):** {desc}")
    return lines


def alt(v: Any) -> str:
    """Smogon lists alternatives as a list: ["Life Orb", "Expert Belt"] -> "Life Orb | Expert Belt"."""
    return " | ".join(map(str, v)) if isinstance(v, list) else str(v)


def smogon_section(sd: Structured, name: str) -> list[str]:
    for g in range(9, 0, -1):
        analyses, sets = sd.analyses[g].get(name), sd.sets[g].get(name)
        if not (analyses or sets):
            continue
        formats = sorted(set(analyses or {}) | set(sets or {}), key=lambda f: (FORMAT_ORDER.index(f) if f in FORMAT_ORDER else 99, f))
        main = formats[0]
        out = [f"## Competitive strategy (Smogon, Gen {g})", "", f"### {main.upper()} analysis"]
        for set_name, body in (analyses or {}).get(main, {}).get("sets", {}).items():
            out += ["", f"**{set_name}**", "", strip_html(body.get("description", ""))]
        out += ["", "### Recommended sets"]
        for f in formats:
            for set_name, st in (sets or {}).get(f, {}).items():
                # Any field can be a list of alternatives (356 sets list several EV spreads).
                moves = " / ".join(alt(m) for m in st.get("moves", []))
                evs = st.get("evs") or {}
                evs = " | ".join("/".join(f"{v} {k}" for k, v in e.items()) for e in (evs if isinstance(evs, list) else [evs]))
                bits = [f"Item: {alt(st['item'])}" if st.get("item") else "", f"Nature: {alt(st['nature'])}" if st.get("nature") else "",
                        f"EVs: {evs}" if evs else "", f"Tera: {alt(st['teratypes'])}" if st.get("teratypes") else ""]
                out.append(f"- **{f.upper()} · {set_name}:** {moves} · " + " · ".join(b for b in bits if b))
        return out
    return []


# --------------------------------------------------------------- build
def place_family(body: str, kept: str, sd: Structured, wikitext: str) -> tuple[str, list[str]]:
    """Swap the first evolution-chart marker for the PokeAPI family list.

    Returns the new body and the Pokémon named in the removed charts that the
    generated list doesn't mention (should be none: that's the no-data-lost check).
    """
    nd = re.search(r"\|ndex=(\d+)", wikitext)
    if not nd:
        return body, []
    family = sd.evolutions.family(str(int(nd.group(1))))
    block = ("Evolution family (from PokeAPI's evolution data; a method listed per game where it differs):\n\n"
             + "\n".join(family))
    # Under Game data's evolution heading: the LAST "### Evolution data" or "### Evolution" (pages
    # use both names; Biology can have its own "### Evolution" too). Other chart markers go.
    heads = list(re.finditer(r"(?m)^### Evolution(?: data)?$", body))
    if heads:
        cut = heads[-1].end()
        before, after = body[:cut], body[cut:]
        after = after.replace(EVO, block, 1) if EVO in after else f"\n\n{block}\n{after}"
        body = before.replace(EVO, "") + after
    elif EVO in body:
        body = body.replace(EVO, block, 1)
    else:
        body = re.sub(r"(?m)^## Trivia", f"### Evolution data\n\n{block}\n\n## Trivia", body, count=1) \
            if "## Trivia" in body else f"{body}\n\n### Evolution data\n\n{block}"
    charted = {render(p.value).strip() for t in mwparserfromhell.parse(kept).filter_templates()
               if canon(str(t.name)).startswith("evobox") and canon(str(t.name)) != "evobox/formes"
               for p in t.params if re.fullmatch(r"name\d+\w?", str(p.name).strip())}
    norm = lambda x: x.lower().replace("’", "'")  # noqa: E731  PokeAPI: Farfetch’d, Bulbapedia: Farfetch'd
    text = norm(block)
    return body, sorted(n for n in charted if n and norm(n) not in text)


def iter_pages(group: str) -> Iterator[dict[str, Any]]:
    snap = latest_snapshot("bulbapedia")
    with open(snap / "pages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if group in r["groups"]:
                yield {**r, "snapshot": snap.name}


def build_one(kind: str, page: dict[str, Any], sd: Structured) -> tuple[str, str, dict[str, Any]] | None:
    spec = SPECS[kind]
    m = spec["title"].match(page["title"])
    if not m or spec.get("skip_groups", set()) & set(page.get("groups", [])):
        return None
    if kind == "character" and not any(game_ids(c.removesuffix(" characters"))[0]
                                       for c in page.get("categories", []) if c.endswith(" characters")):
        return None  # anime, manga and spin-off characters: no core game's character category
    name = m.group(1).strip()
    if set(page.get("categories", [])) & spec.get("skip_categories", set()) or \
            (spec.get("skip_title") and spec["skip_title"].search(page["title"])):
        return None
    if kind not in ("pokemon", "location") and (locations.orre_only(page.get("categories", [])) or
                                                ORRE_EXCLUSIVE.search(page["wikitext"][:3000])):
        return None  # Colosseum/XD only (out of scope): Cipher bosses, Shadow moves. Places: locations.classify  # anime-only places, Super Smash Bros. stages, other media
    drop = spec["drop"]
    if kind == "location":
        decision = locations.classify(page)
        page["_decision"] = decision
        if decision[0] != "location":
            return None  # concept and list pages become Bulbapedia documents; spin-off places are dropped
        heads = [(len(m.group(1)), heading_title(m.group(2))) for m in HEADING_RE.finditer(page["wikitext"])]
        drop = drop | {h for _, h in heads if locations.spinoff_heading(h)}  # "In Pokémon Ranger" inside a kept page
    keep = spec["keep"]
    if keep is None:  # every H2 except the dropped ones
        keep = {heading_title(m.group(2)) for m in HEADING_RE.finditer(page["wikitext"]) if len(m.group(1)) == 2} - spec["drop_h2"] - drop
    if spec["keep"] is not None and not select_sections(page["wikitext"], spec.get("require", keep)).strip():
        return None  # none of the kept sections exist: e.g. anime-only characters like Ash Ketchum
    kept = select_sections(page["wikitext"], keep, drop, lead=True)
    # Every kind: data-table and game-name templates expand from their own source (move lists on ability
    # pages, TM tables on item pages, {{game2|Gold|Silver|Crystal}} everywhere), see kb/tables.py.
    kept = sd.tables.prepare(kept)
    body = drop_media_trivia(sd.tables.finish(to_markdown(kept, page_title=page["title"])))
    if len(body) < 200:  # a stub or a list page: nothing worth a dossier
        return None
    evo_missing: list[str] = []
    if kind == "pokemon":
        body = re.sub(r"(?m)^(#+ Type effectiveness)\n", lambda m: f"{m.group(1)}\n\n{TYPE_NOTE}\n", body, count=1)
        body, evo_missing = place_family(body, kept, sd, page["wikitext"])
    body = re.sub(rf"\n*{EVO}\n*", "\n\n", body).strip()  # any leftover chart marker (other kinds, duplicates)

    header: list[str] = []
    extra: list[str] = []
    meta: dict[str, Any] = {"kind": kind, "name": name}
    if kind == "pokemon":
        meta["evolution_names_missing"] = evo_missing
    if kind == "pokemon":
        nd = re.search(r"\|ndex=(\d+)", page["wikitext"])
        if nd:
            meta["ndex"] = int(nd.group(1))
            header = pokemon_header(sd, meta["ndex"], page["wikitext"])
            meta["aliases"], known = sd.aliases.for_species(meta["ndex"], name)
            if header and known:  # right under the Forms line
                at = next((i + 1 for i, l in enumerate(header) if l.startswith("- **Forms:**")), 1)
                header.insert(at, f"- **Also known as:** {known}")
            found = sd.latest("species", meta["ndex"])
            extra = smogon_section(sd, found[1]["name"]) if found else []
    elif kind in ("move", "ability", "item"):
        header = battle_header(sd, {"move": "moves", "ability": "abilities", "item": "items"}[kind], name)
    if kind == "item":
        header += fling(page["wikitext"])
    if kind == "move":
        n = movedata.infobox(lead(page["wikitext"]))
        side = movedata.side_tables(n, sd.move_rules)
        extra = movedata.variations(page["wikitext"], sd.navboxes)  # goes at the very bottom

    sources = [f"Bulbapedia [{page['title']}]({page['url']}) revision {page['revid']} (snapshot {page['snapshot']})"]
    if header:
        sources.append(f"Showdown {sd.versions['showdown']}")
    profile = trainer_profile(page["wikitext"]) if kind in ("trainer", "character") else \
        location_profile(page["wikitext"]) if kind == "location" else []
    if profile:
        # Right under the intro: the lead runs until the first "## " heading.
        cut = body.find("\n## ")
        block = "## Profile\n\n" + "\n".join(profile)
        body = f"{body[:cut]}\n\n{block}\n{body[cut:]}" if cut >= 0 else f"{body}\n\n{block}"
        meta["profile_fields"] = len(profile)
    if kind == "pokemon":
        sources.append(f"PokeAPI {sd.versions['pokeapi']} (evolution family, Pokédex entries)")
        entries = sd.pokedex.get(meta.get("ndex", 0), [])
        if entries:  # PokeAPI has every game's entry; Bulbapedia's own Pokédex section is dropped above
            block = "## Pokédex entries\n\n" + "\n".join(entries)
            cut = body.find("\n## Trivia")
            body = f"{body[:cut]}\n\n{block}\n{body[cut:]}" if cut >= 0 else f"{body}\n\n{block}"
            meta["pokedex_entries"] = len(entries)
    if extra and kind == "pokemon":  # for moves, `extra` is the Variations navbox (Bulbapedia), not Smogon
        sources.append(f"Smogon {sd.versions['smogon']}")
    front = ["---", f"kind: {kind}", f"name: {json.dumps(name, ensure_ascii=False)}"]
    front += [f"ndex: {meta['ndex']}"] if "ndex" in meta else []
    front += ["aliases:"] + [f"  - {json.dumps(a, ensure_ascii=False)}" for a in meta["aliases"]] if meta.get("aliases") else []
    if kind == "location":  # region and game tags from the page's categories ("Kanto locations", "Emerald locations")
        cats = [c.removesuffix(" locations") for c in page.get("categories", []) if c.endswith(" locations")]
        meta["regions"] = [c for c in cats if c in REGIONS]
        meta["games"] = [c for c in cats if c not in REGIONS and not re.search(r"(?i)series|exclusive|legendary|city locations$", c)]
        front += [f"regions: {json.dumps(meta['regions'], ensure_ascii=False)}", f"games: {json.dumps(meta['games'], ensure_ascii=False)}"]
    if kind == "character":  # its games from categories like "Scarlet and Violet characters"
        meta["games"] = [c.removesuffix(" characters") for c in page.get("categories", []) if c.endswith(" characters")]
        front += [f"games: {json.dumps(meta['games'], ensure_ascii=False)}"]
    front += ["sources:"] + [f"  - {json.dumps(s, ensure_ascii=False)}" for s in sources] + ["---", ""]
    parts = front + [f"# {name}", ""]
    if header:
        parts += ["## At a glance", ""] + header + [""]
    if kind == "move":
        parts += side  # the infobox side tables: Battle properties, Range, Availability
    parts += [body, ""]
    if extra:
        parts += extra + [""]
    # One number style everywhere (fractions -> %, multipliers -> ×), front matter excluded.
    front_len = len(front)
    # Then English only, Colosseum/XD sections removed (pokesage/process/scope.py).
    text = "\n".join(parts[:front_len] + english_only(standardize_numbers("\n".join(parts[front_len:]))).split("\n")).rstrip() + "\n"
    meta.update({"title": page["title"], "revid": page["revid"], "chars": len(text), "tokens_est": len(text) // 4,
                 "has_structured": bool(header), "has_smogon": bool(extra) and kind == "pokemon"})
    if kind == "pokemon":
        # Guard against the "BaseStats" bug: every stats template in the source must come out as a line.
        meta["stat_blocks_in"] = sum(canon(str(t.name)) in STAT_TEMPLATES for t in mwparserfromhell.parse(kept).filter_templates())
        meta["stat_blocks_out"] = body.count("Base stats: ")
    return name, text, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokesage.kb.dossiers", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kinds", nargs="*", help=f"any of {', '.join(KINDS)} (default: all)")
    args = ap.parse_args(argv)
    if bad := set(args.kinds) - set(KINDS):  # not argparse `choices`: it rejects an empty nargs="*" on 3.11
        ap.error(f"unknown kinds {sorted(bad)}")
    setup_logging()
    kinds = sorted(args.kinds or KINDS, key=KINDS.index)  # formula last: it reads the move/item/location dossiers
    sd = Structured()
    log.info("dossiers: Showdown aliases %d kept, %d dropped as Japanese romaji", sd.aliases.kept, sd.aliases.dropped)

    OUT.mkdir(parents=True, exist_ok=True)
    old_index = OUT / "index.jsonl"
    # Rebuilding some kinds keeps the other kinds' index rows.
    index: list[dict[str, Any]] = [r for r in map(json.loads, old_index.read_text().splitlines())
                                   if r["kind"] not in kinds] if old_index.exists() else []
    stats: Counter[str] = Counter()
    decisions: list[list[str]] = []
    review_rules = [r for r in review.load_rules() if r["match"].startswith("dossiers/")]
    for kind in kinds:
        out_dir = OUT / kind
        shutil.rmtree(out_dir, ignore_errors=True)  # derived data: rebuilt from scratch every time
        out_dir.mkdir(parents=True)
        if kind == "formula":  # distilled from mechanics pages and other dossiers, not one page each (kb/formulas.py)
            rows = formulas.build(out_dir)
            index += rows
            stats["formula:written"] = len(rows)
            stats["formula:tokens"] = sum(r["tokens_est"] for r in rows)
            log.info("dossiers: formula   %5d written", len(rows))
            continue
        used: set[str] = set()
        for page in iter_pages(SPECS[kind]["group"]):
            built = build_one(kind, page, sd)
            if kind == "location":
                d = page.get("_decision") or ("drop", "other media (anime/manga-only, Smash stage)", "")
                if d[0] == "location" and not built:
                    d = ("drop", "too short after filtering", d[2])
                decisions.append([page["title"], d[0], d[1], d[2]])
            if not built:
                stats[f"{kind}:skipped"] += 1
                continue
            name, text, meta = built
            fname = slug(name) or str(page["pageid"])
            if fname in used:  # two pages with the same display name
                stats["slug_collisions"] += 1
                log.warning("dossiers: two %s pages map to %s.md (%s); suffixing the page id", kind, fname, page["title"])
                fname = f"{fname}-{page['pageid']}"
            used.add(fname)
            # Your manual review (configs/merge_review.yaml) also covers dossiers: TV Mauville's transcripts.
            head, sep, body = text.partition("\n---\n")
            reviewed = review.apply(review_rules, f"dossiers/{kind}/{fname}.md", body)
            if reviewed.path is None:
                stats[f"{kind}:dropped_in_review"] += 1
                continue
            if reviewed.body != body:
                text = head + sep + reviewed.body
                meta.update({"chars": len(text), "tokens_est": len(text) // 4})
                stats[f"{kind}:changed_in_review"] += 1
            (out_dir / f"{fname}.md").write_text(text, encoding="utf-8")
            index.append({**meta, "path": f"{kind}/{fname}.md"})
            stats[f"{kind}:written"] += 1
            stats[f"{kind}:tokens"] += meta["tokens_est"]
        n = stats[f"{kind}:written"]
        log.info("dossiers: %-8s %5d written, %4d skipped, ~%d tokens each on average",
                 kind, n, stats[f"{kind}:skipped"], stats[f"{kind}:tokens"] // max(n, 1))

    if decisions:  # every location page's scope decision, for review (pokesage/kb/locations.py)
        import csv
        with open(OUT / "location_decisions.csv", "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([["title", "decision", "rule", "evidence"]] + sorted(decisions))
        log.info("dossiers: location decisions %s", Counter((r[1], r[2]) for r in decisions).most_common())
    with open(OUT / "index.jsonl", "w", encoding="utf-8") as fh:
        for row in index:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    mismatch = [r["name"] for r in index if r.get("stat_blocks_in", 0) != r.get("stat_blocks_out", 0)]
    evo_missing = {r["name"]: r["evolution_names_missing"] for r in index if r.get("evolution_names_missing")}
    if evo_missing:
        log.warning("dossiers: %d Pokémon name species in charts that the evolution list lacks: %s",
                    len(evo_missing), dict(list(evo_missing.items())[:15]))
    if mismatch:
        log.warning("dossiers: %d Pokémon lost base-stat blocks: %s", len(mismatch), mismatch[:20])
    log.info("dossiers: most-dropped templates with named data (check none of these carry facts): %s",
             wt.DROPPED.most_common(12))
    bulba = latest_snapshot("bulbapedia")
    write_manifest(OUT, source="dossiers", snapshot=bulba.name, licence="",
                   upstream={"bulbapedia": bulba.name, **sd.versions}, config={"kinds": kinds},
                   stats={**dict(stats), "stat_block_mismatches": mismatch, "evolution_names_missing": evo_missing,
                          "dropped_templates_top": dict(wt.DROPPED.most_common(60)),
                          "generic_rendered_top": dict(wt.GENERIC.most_common(60))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

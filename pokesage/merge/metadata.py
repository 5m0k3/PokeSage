"""The last step of every merge: the same metadata fields on every document and every table, for RAG
metadata filtering and for choosing fine-tuning data.

Documents (data/merged/unstructured/**/*.md, the dossiers and Smogon files included): the front matter is
rewritten (the body never is) and index.jsonl gets the same fields. Tables: structured/catalog.csv.

  doc_type  pokemon | move | ability | item | location | trainer | character | mechanic | game_feature |
            walkthrough | strategy | team | trick | glitch | npc | trainer_class | reference | supplement
  entity    the thing a dossier or Smogon analysis is about (its name in entities.csv)
  games     game ids (kb/games.py), or ["all"] / ["unknown"];  dlc: DLC ids, when any
  gens      "1".."9" as strings, or ["all"] / ["unknown"];   regions: kanto ... paldea, or all / unknown
  use       both | rag | finetune | eval | exclude;          rag_as: chunks | table | tool | none

How games and gens are found, most exact first: the folder (games/, walkthroughs/), the structured tables
(Pokémon, move, ability and item dossiers), the Smogon format (gen4ou), the dossier's own field (locations),
the parent page (supplements), then what the text names ("Sword and Shield", "Generation IV onward").
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from fnmatch import fnmatch
from typing import Any

from pokesage.kb.games import ALL_GAMES, DLC, FRESH_GAMES, fill, finish, game_ids, games_of_gens, mentions, region_ids, smogon_games, dlc_mentions
from pokesage.process.common import front_matter, log, write_csv

from . import review
from .structured import OUT as STRUCTURED
from .unstructured import OUT, parse, table_share, use_of

USES = ("both", "rag", "finetune", "eval", "exclude")
RAG_AS = ("chunks", "table", "tool", "none")
DOC_TYPES = {"mechanics": "mechanic", "games": "game_feature", "walkthroughs": "walkthrough",
             "characters/trainer-classes": "trainer_class", "characters": "npc",
             "reference": "reference", "tricks/glitches": "glitch", "tricks/secrets": "trick", "supplements": "supplement",
             "strategy/smogon/teams": "team", "strategy": "strategy"}
STANDARD = ["title", "doc_type", "entity", "source", "url", "games", "dlc", "gens", "regions", "format", "topics",
            "use", "rag_as"]  # first in every front matter, in this order
RENAMED = {"kind": "doc_type", "type": None, "name": "title"}  # old builder fields; None: replaced by doc_type


def doc_type(rel: str) -> str:
    parts = rel.split("/")
    if parts[0] == "dossiers":
        return parts[1]
    return next(v for k, v in DOC_TYPES.items() if rel.startswith(k + "/") or rel == k)


def rag_as(use: str, body: str) -> str:
    return "none" if use == "exclude" else "table" if table_share(body) > 0.6 else "chunks"


def excluded(rules: list[dict[str, Any]], rel: str) -> bool:
    rule = next((r for r in rules if fnmatch(rel, r["match"])), None)
    return bool(rule and rule["action"] == "exclude")


# ------------------------------------------------------------------ what the tables say about each entity
def _rows(name: str):
    csv.field_size_limit(sys.maxsize)
    p = STRUCTURED / name
    if not p.exists():
        return
    with open(p, encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def _split(v: str) -> list[str]:
    return [x.strip() for x in v.split(";") if x.strip()]


class Tables:
    """gens and games per Pokémon (ndex), move, ability and item (Showdown id), read once from structured/."""

    def __init__(self) -> None:
        self.gens: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.games: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.dossier: dict[str, dict[str, str]] = {r["dossier"]: r for r in _rows("entities.csv") if r["dossier"]}
        for r in _rows("pokemon/pokemon_by_gen.csv"):
            self.gens[("pokemon", r["ndex"])].add(r["gen"])
        for f in ("pokemon/learnsets_by_game.csv", "pokemon/encounters.csv"):
            for r in _rows(f):
                self.games[("pokemon", r["ndex"])].update(_split(r["games"]))
        for kind, f in (("move", "battle/moves_by_gen.csv"), ("ability", "battle/abilities_by_gen.csv"),
                        ("item", "battle/items_by_gen.csv")):
            for r in _rows(f):
                self.gens[(kind, r["id"])].add(r["gen"])
        # The DLC pages' own lists: every dossier they name gets that game and DLC (structured/games/game_contents.csv).
        self.dlc: dict[str, list[str]] = defaultdict(list)
        self.dlc_new: dict[str, list[str]] = defaultdict(list)
        self.listed_games: dict[str, set[str]] = defaultdict(set)
        for r in _rows("games/game_contents.csv"):
            if r["dossier"]:
                rel = r["dossier"]
                self.listed_games[rel].update(_split(r["games"]))
                if r["dlc"] and r["dlc"] not in self.dlc[rel]:
                    self.dlc[rel].append(r["dlc"])
                if r["dlc"] and r["detail"].startswith("new") and r["dlc"] not in self.dlc_new[rel]:
                    self.dlc_new[rel].append(r["dlc"])  # introduced by the DLC, not just returning in it
        # every name of every form (several entity rows share one dossier: Ogerpon, Ogerpon-Wellspring, ...)
        self.pokemon_dossier = {r["name"].lower(): r["dossier"] for r in _rows("entities.csv")
                                if r["kind"] == "pokemon" and r["dossier"]}
        move_ids = {r["pokeapi_id"]: r["showdown_id"] for r in self.dossier.values() if r["kind"] == "move"}
        for r in _rows("battle/moves_by_game.csv"):
            if r["move_id"] in move_ids:
                self.games[("move", move_ids[r["move_id"]])].update(_split(r["games"]))

    def lookup(self, kind: str, rel: str, fields: dict[str, Any]) -> tuple[list[str], list[str]] | None:
        e = self.dossier.get(rel)
        if kind not in ("pokemon", "move", "ability", "item") or not e:
            return None
        key = (kind, e["ndex"] if kind == "pokemon" else e["showdown_id"])
        gens = self.gens.get(key)
        if not gens:
            return None
        games = sorted(self.games.get(key) or games_of_gens(gens), key=ALL_GAMES.index)
        return games, sorted(gens, key=int)


# ------------------------------------------------------------------ one document
def derive(rel: str, fields: dict[str, Any], body: str, tables: Tables, parents: dict[str, dict[str, Any]]) -> dict[str, Any]:
    kind = doc_type(rel)
    parts = rel.split("/")
    games: list[str] = []
    gens: list[str] = []
    dlc: list[str] = []
    regions: list[str] | None = None
    said_games, said_gens = mentions(body)
    if parts[0] in ("games", "walkthroughs") and len(parts) > 2:
        games, dlc = game_ids(parts[1])
        if not games:  # walkthroughs/misc: the text decides
            games, gens = fill(said_games, said_gens), said_gens
    elif parts[0] == "strategy":
        fmt = str(fields.get("format") or "")
        games, gens = smogon_games("champions" if "champions" in parts else fmt)
    elif (hit := tables.lookup(kind, rel, fields)) is not None:
        games, gens = hit
        # The tables stop at PokeAPI's games; Legends: Z-A and Champions come from the text.
        games += [g for g in said_games if g in FRESH_GAMES]
    # The source's own field (Bulbapedia's Z-A lists, location infoboxes). Other dossiers are never rebuilt by the
    # merge, so their `games` is what this pass wrote last time: derived again instead.
    elif fields.get("games") and game_ids(fields["games"])[0] and (parts[0] != "dossiers" or kind in ("location", "character")):
        games, dlc = game_ids(fields["games"])
        gens = [g for g in fields.get("gens") or [] if str(g).isdigit()]
        if kind == "location":
            regions = region_ids(fields.get("regions"))
    elif kind == "supplement" and fields.get("supplements") in parents:
        p = parents[fields["supplements"]]
        games, gens, dlc = list(p["games"]) + said_games, list(p["gens"]) + said_gens, list(p.get("dlc") or [])
        games = [g for g in games if g not in ("all", "unknown")]
        gens = [g for g in gens if g not in ("all", "unknown")]
    if not games and not gens:
        games, gens = fill(said_games, said_gens), said_gens
    games = list(games) + [g for g in tables.listed_games.get(rel, ()) if g not in games]
    out = finish(games, gens, regions)
    # DLCs: the folder or title, then the DLC pages' own lists (game_contents.csv), then what the text is about.
    if kind == "strategy":
        # An analysis names many Pokémon as teammates and threats (Raging Bolt everywhere in Gen 9), and most Pokémon
        # return in some DLC: only a DLC that introduced the analysed species counts (Ogerpon-Wellspring -> the-teal-mask).
        species = str(fields.get("pokemon") or fields.get("entity") or "").split("-")[0].lower()
        own = tables.dlc_new.get(tables.pokemon_dossier.get(species, ""), [])
        dlc = list(dict.fromkeys(dlc + [d for d in own if DLC[d] in out["games"]]))  # Mega Garchomp (Z-A) isn't Gen 9 OU's
    else:
        dlc = list(dict.fromkeys(dlc + tables.dlc.get(rel, []) + dlc_mentions(body, out["games"])))
    entity = fields.get("pokemon") if kind == "strategy" else (fields.get("title") or fields.get("name")) \
        if parts[0] == "dossiers" else None
    return {"doc_type": kind, "entity": entity, **out, "dlc": dlc or None}


def standard(fields: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The standard fields first (STANDARD order), then the rest as they were; old names (kind, name, type) go."""
    merged = {k: v for k, v in fields.items() if k not in RENAMED and k not in new}
    title = fields.get("title") or fields.get("name")
    merged.update(new)
    merged["title"] = title
    head = {k: merged.pop(k) for k in STANDARD if k in merged}
    return {**head, **merged}


def build() -> dict[str, Any]:
    rules = review.load_rules()
    tables = Tables()
    index = {r["path"]: r for r in map(json.loads, (OUT / "index.jsonl").read_text(encoding="utf-8").splitlines())}
    done: dict[str, dict[str, Any]] = {}
    stats: Counter = Counter()
    # Supplements last: they inherit their parent page's games and gens.
    order = sorted(index, key=lambda rel: (rel.startswith("supplements/"), rel))
    for rel in order:
        row = index[rel]
        p = OUT / rel
        text = p.read_text(encoding="utf-8")
        fields, body = parse(text)
        meta = derive(rel, fields, body, tables, done)
        use = row.get("use") or use_of(fields, body)
        if excluded(rules, rel):
            use = "exclude"
        elif use == "exclude":  # a rule was removed since the last run
            use = use_of(fields, body)
        # Formula dossiers are cut at headings (one formula per chunk) even when their Variables tables dominate.
        meta.update(use=use, rag_as="chunks" if meta.get("doc_type") == "formula" else rag_as(use, body),
                    title=fields.get("title") or fields.get("name") or row["title"],
                    topics=row.get("topics") or fields.get("topics"))
        fields = standard(fields, meta)
        new_text = front_matter(fields) + body
        if new_text != text:
            p.write_text(new_text, encoding="utf-8")
        done[rel] = fields
        index[rel] = {"path": rel, "source": row.get("source", ""), "rank": row.get("rank"), "title": fields["title"],
                      **{k: fields.get(k) for k in ("doc_type", "entity", "games", "dlc", "gens", "regions", "format",
                                                    "topics", "use", "rag_as")},
                      "supplements": row.get("supplements", ""), "tables": row.get("tables", []),
                      "tokens_est": len(new_text) // 4}
        top = "/".join(rel.split("/")[:2]) if rel.split("/")[0] in ("dossiers", "strategy") else rel.split("/")[0]
        stats[f"use:{use}"] += 1
        stats[f"use_by_folder:{top}:{use}"] += 1
        stats[f"rag_as:{fields['rag_as']}"] += 1
        for d in fields.get("dlc") or []:
            stats[f"dlc:{d}"] += 1
        for f in ("games", "gens", "regions"):
            if fields[f] == ["unknown"]:
                stats[f"unknown_{f}:{top}"] += 1
            if fields[f] == ["all"]:
                stats[f"all_{f}:{top}"] += 1
    with open(OUT / "index.jsonl", "w", encoding="utf-8") as fh:
        for rel in sorted(index):
            fh.write(json.dumps(index[rel], ensure_ascii=False) + "\n")
    tokens: Counter = Counter()
    for r in index.values():
        tokens[r["path"].split("/")[0]] += r["tokens_est"]
    stats_out: dict[str, Any] = dict(stats)
    stats_out["tokens_by_folder"] = dict(tokens)
    stats_out["catalog"] = catalog(rules)
    log.info("merge metadata: %s", {k: v for k, v in stats.items() if not k.startswith("use_by_folder")})
    return stats_out


# ------------------------------------------------------------------ the tables
# file (glob under structured/) -> use, rag_as, what it answers. First match wins.
CATALOG = [
    ("games/game_contents.csv", "rag", "What each game and DLC page adds: Pokémon, moves, abilities, items, characters"),
    ("pokemon/pokemon_by_gen.csv", "both", "Types, base stats, abilities and tiers per generation and form"),
    ("pokemon/species.csv", "both", "Species facts: genus, catch rate, egg cycles, growth rate"),
    ("pokemon/evolutions.csv", "both", "How and where each evolution happens"),
    ("pokemon/learnsets.csv", "both", "Moves learned per generation, and how"),
    ("pokemon/dex_numbers.csv", "both", "Regional Pokédex numbers"),
    ("pokemon/learnsets_by_game.csv", "rag", "Moves learned per game, with levels"),
    ("pokemon/encounters.csv", "rag", "Where to catch each Pokémon, per game"),
    ("pokemon/wild_held_items.csv", "rag", "Items wild Pokémon hold, per game"),
    ("battle/moves_by_gen.csv", "both", "Move power, accuracy, PP, type, category, effect per generation"),
    ("battle/abilities_by_gen.csv", "both", "What each ability does per generation"),
    ("battle/items_by_gen.csv", "both", "Held and battle item effects per generation"),
    ("battle/type_chart_by_gen.csv", "both", "Type matchups per generation"),
    ("battle/natures.csv", "both", "Nature stat changes and flavours"),
    ("battle/machines.csv", "both", "Which TM/HM/TR teaches which move, per game, and where it is"),
    ("battle/moves_by_game.csv", "rag", "Move data per game"),
    ("battle/items_pokeapi_only.csv", "rag", "Key items, balls, berries Showdown doesn't model"),
    ("game_text.csv", "both", "Pokédex entries and move/item/ability descriptions per game"),
    ("competitive/*.csv", "rag", "Smogon sets, usage, teammates, counters per format"),
    ("legends_za/*.csv", "eval", "Legends: Z-A tables (held out, decision D5)"),
    ("reference/games/legends-za/*", "eval", "Tables moved out of Legends: Z-A pages"),
    ("reference/*", "rag", "Tables moved out of documents"),
    ("entities.csv", "rag", "Every id of a thing, and its dossier (the join table)"),
    ("aliases.csv", "rag", "What players type -> the canonical name"),
    ("conflicts.csv", "exclude", "Audit log of Showdown/PokeAPI disagreements, not facts"),
]
FILTER_COLUMNS = ("games", "dlc", "gen", "introduced_gen", "format")


def catalog(rules: list[dict[str, Any]]) -> list[list[str]]:
    """structured/catalog.csv: one row per table with use, rag_as, games, gens and the columns to filter rows on."""
    out = []
    for p in sorted(STRUCTURED.rglob("*.csv")):
        rel = str(p.relative_to(STRUCTURED))
        if rel == "catalog.csv":
            continue
        use, what = next(((u, w) for g, u, w in CATALOG if fnmatch(rel, g)), ("rag", ""))
        if excluded(rules, f"structured/{rel}"):
            use = "exclude"
        with open(p, encoding="utf-8", newline="") as fh:
            r = csv.reader(fh)
            head = next(r, [])
            cols = {c: i for i, c in enumerate(head)}
            games: set[str] = set()
            gens: set[str] = set()
            n = 0
            for row in r:
                n += 1
                if "games" in cols and len(row) > cols["games"]:
                    games.update(_split(row[cols["games"]]))
                for c in ("gen",):
                    if c in cols and len(row) > cols[c] and row[cols[c]].isdigit():
                        gens.add(row[cols[c]])
        if rel.startswith(("legends_za/", "reference/games/legends-za/")):
            games.add("legends-za")
        elif rel.startswith("reference/games/"):
            games.update(game_ids(rel.split("/")[2])[0])
        if gens and not games:  # a per-generation table: every game of those generations
            games = set(games_of_gens(gens))
        if not games and not gens and rel.split("/")[0] not in ("reference", "legends_za"):
            gens = set(str(g) for g in range(1, 10))  # a table with no game dimension holds for every game
            games = set(ALL_GAMES)
        meta = finish(sorted(games, key=lambda g: ALL_GAMES.index(g) if g in ALL_GAMES else 99), gens)
        out.append([rel, use, "none" if use == "exclude" else "tool", "; ".join(meta["games"]), "; ".join(meta["gens"]),
                    "; ".join(c for c in FILTER_COLUMNS if c in cols), str(n), what])
    write_csv(STRUCTURED / "catalog.csv", ["path", "use", "rag_as", "games", "gens", "filter_columns", "rows", "what"], out)
    return out

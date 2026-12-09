"""data/processed/{showdown,pokeapi,smogon,serebii} -> data/merged/structured/.

Showdown is the base wherever it has the data: it tracks the current games and is battle-exact. PokeAPI
fills what Showdown lacks (heights, EV yields, species facts, per-game moves and learnsets, encounters,
evolution methods, Pokédex text). Where both have a value and they differ, Showdown's is used and the
pair goes to conflicts.csv. Every Pokémon row carries ndex (National Dex number) and pokemon_id
(PokeAPI's per-form id), so tables join to each other and to the documents (entities.csv).
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from pokesage.kb.aliases import is_japanese, japanese_ids, to_id, variants
from pokesage.kb.games import game_ids
from pokesage.process.common import MERGED, PROCESSED, latest_snapshot, log, write_csv

OUT = MERGED / "structured"
MIN_USAGE_PCT = 1.0
# Serebii Z-A tables whose distinguishing column was an image: the rows are indistinguishable copies.
ZA_DROP = {"transferonly.csv", "looks.csv"}


def rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


GEN_RENAME = {"generation": "introduced_gen", "first_gen": "introduced_gen"}  # one name for "first appeared in"


def standard_columns(data: list[dict[str, str]]) -> list[dict[str, str]]:
    """The same filter columns in every table: `games` holds game ids (kb/games.py, "sword-shield"), the source's
    own text moves to `game_names` ("Sword: The Isle of Armor"), a DLC goes to `dlc`; a single `game` column
    becomes the same three."""
    if not data or not ({"games", "game"} | set(GEN_RENAME)) & set(data[0]):
        return data
    cache: dict[str, tuple[str, str]] = {}
    out = []
    for r in data:
        n: dict[str, str] = {}
        for k, v in r.items():
            if k in ("games", "game"):
                if v not in cache:
                    g, d = game_ids(re.split(r"/|, (?=[A-Z])", v))
                    cache[v] = ("; ".join(g), "; ".join(d))
                n["games"], n["game_names"], n["dlc"] = cache[v][0], v, cache[v][1]
            else:
                n[GEN_RENAME.get(k, k)] = v
        out.append(n)
    return out


def format_gen(fmt: str) -> str:
    """Smogon format -> generation: "gen9ou" -> "9"; Champions formats are Gen 9 era."""
    m = re.match(r"gen([1-9])", fmt)
    return m.group(1) if m else "9" if fmt.startswith("champions") else ""


def write_rows(path: Path, data: list[dict[str, str]]) -> int:
    """Exact duplicate rows and columns empty in every row are left out (both carry no information)."""
    if not data:
        return 0
    data = standard_columns(data)
    cols = [k for k in data[0] if any(r[k] for r in data)]
    unique = dict.fromkeys(tuple(r[k] for k in cols) for r in data)
    return write_csv(path, cols, unique)


def collapse(data: list[dict[str, str]]) -> list[dict[str, str]]:
    """Identical rows -> one row with a count (encounters: Voltorb x12 at the Power Plant are 12 separate slots)."""
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for r in data:
        counts[tuple(r.values())] += 1
    keys = list(data[0]) if data else []
    return [{**dict(zip(keys, k)), "count": str(n)} for k, n in counts.items()]


def copy_usage_details(src: Path, dst: Path) -> int:
    """Smogon usage details, minus the long tail under 1% (a 0.3% Earthquake on Magikarp is noise). Counters keep
    every row: their number is a score, not a share. Streamed, the file has 2M rows."""
    n = 0
    with open(src, encoding="utf-8", newline="") as fi, open(dst, "w", encoding="utf-8", newline="") as fo:
        r, w = csv.reader(fi), csv.writer(fo)
        w.writerow(["gen", *next(r)])
        for row in r:
            if row[2] == "counters" or float(row[4] or 0) >= MIN_USAGE_PCT:
                w.writerow([format_gen(row[0]), *row])
                n += 1
    return n


class FormMap:
    """Showdown species/form name -> (ndex, pokemon_id, how it matched).

    exact:   PokeAPI identifier and Showdown id agree ("charizard-mega-x" / "charizardmegax")
    default: Showdown's base form, which PokeAPI names by its default form ("Deoxys" / "deoxys-normal")
    prefix:  one id extends the other ("pikachu-alola-cap" / "pikachualola", "meowstic-female" / "meowsticf")
    species: a cosmetic or type form PokeAPI has no row for (Arceus-Bug): the species' default form
    """

    def __init__(self, pokemon: list[dict[str, str]]):
        self.by_id = {norm(r["identifier"]): r for r in pokemon}
        self.by_ndex: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in pokemon:
            self.by_ndex[r["ndex"]].append(r)

    def match(self, showdown_id: str, ndex: str, forme: str) -> tuple[str, str]:
        sid = norm(showdown_id)
        if sid in self.by_id and self.by_id[sid]["ndex"] == ndex:
            return self.by_id[sid]["pokemon_id"], "exact"
        forms = self.by_ndex.get(ndex, [])
        if forme:
            for r in forms:
                pid = norm(r["identifier"])
                if r["is_default"] != "1" and (pid.startswith(sid) or sid.startswith(pid)):
                    return r["pokemon_id"], "prefix"
        default = next((r for r in forms if r["is_default"] == "1"), None)
        if not default:
            return "", "none"
        return default["pokemon_id"], "species" if forme else "default"  # base form under another name: "deoxys-normal"


def norm(name: str) -> str:
    """Comparable form id: "meowstic-female" and Showdown's "meowsticf" both -> "meowsticf"."""
    return to_id(name).replace("female", "f").replace("male", "m")


def build() -> dict[str, int]:
    sd, pa = PROCESSED / "showdown", PROCESSED / "pokeapi"
    OUT.mkdir(parents=True, exist_ok=True)
    for child in OUT.iterdir():  # reference/ is written by the unstructured merge (merge/review.py): kept
        if child.name != "reference":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    for sub in ("pokemon", "battle", "competitive", "legends_za", "games"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    stats: dict[str, int] = {}
    conflicts: list[list[str]] = [[r["kind"], r["name"], r["gen"], r["field"], r["showdown"], r["pokeapi"], "showdown"]
                                  for r in rows(sd / "crosscheck_pokeapi.csv")]

    # --- Pokémon per generation: Showdown, plus PokeAPI's height, base experience and EV yield
    pokemon = rows(pa / "pokemon.csv")
    forms = FormMap(pokemon)
    pk = {r["pokemon_id"]: r for r in pokemon}
    ev = {(r["pokemon_id"], r["gen"]): r["ev_yield"] for r in rows(pa / "stats_by_gen.csv")}
    species_rows = rows(sd / "species_by_gen.csv")
    name_ids: dict[str, tuple[str, str]] = {}  # Showdown name -> (ndex, pokemon_id), for the learnsets and entities
    out = []
    match_counts: dict[str, int] = defaultdict(int)
    for r in species_rows:
        pid, how = forms.match(r["id"], r["num"], r["forme"])
        if r["name"] not in name_ids:
            match_counts[how] += 1
        name_ids[r["name"]] = (r["num"], pid)
        p = pk.get(pid, {})
        out.append({"ndex": r["num"], "pokemon_id": pid, "pokemon_id_match": how, **r,
                    "height_m": p.get("height_m", "") if how != "species" else "",
                    "base_experience": p.get("base_experience", "") if how != "species" else "",
                    "ev_yield": ev.get((pid, r["gen"]), "") if how != "species" else ""})
    stats["pokemon_by_gen"] = write_rows(OUT / "pokemon" / "pokemon_by_gen.csv", out)
    stats.update({f"form_match_{k}": v for k, v in match_counts.items()})

    # --- Species facts and evolutions: PokeAPI only, evolutions checked against Showdown's prevo
    species = rows(pa / "species.csv")
    stats["species"] = write_rows(OUT / "pokemon" / "species.csv", species)
    latest_prevo = {}
    for r in species_rows:  # the last generation a species appears in wins
        if not r["forme"]:
            latest_prevo[r["num"]] = r["prevo"]
    for s in species:
        p = latest_prevo.get(s["ndex"])
        if p is not None and to_id(p) != to_id(s["evolves_from"]):
            conflicts.append(["evolution", s["name"], "", "evolves_from", p, s["evolves_from"], "showdown"])
    for name in ("evolutions", "encounters", "wild_held_items", "dex_numbers"):
        data = rows(pa / f"{name}.csv")
        stats[name] = write_rows(OUT / "pokemon" / f"{name}.csv", collapse(data) if name == "encounters" else data)

    # --- Learnsets: Showdown per generation (with ids added); PokeAPI per game alongside
    ls = rows(sd / "learnsets.csv")
    for r in ls:
        r["ndex"], r["pokemon_id"] = name_ids.get(r["pokemon"], ("", ""))
    stats["learnsets"] = write_rows(OUT / "pokemon" / "learnsets.csv",
                                    [{"ndex": r.pop("ndex"), "pokemon_id": r.pop("pokemon_id"), **r} for r in ls])
    by_game = rows(pa / "learnsets.csv")
    stats["learnsets_by_game"] = write_rows(OUT / "pokemon" / "learnsets_by_game.csv", by_game)
    # PokeAPI learns that Showdown doesn't list, default forms only (form names differ between the two).
    base_name = {ndex: n for n, (ndex, pid) in name_ids.items() if pid == ndex}
    have = {(r["pokemon"], to_id(r["move"]), r["gen"]) for r in ls}
    seen = set()
    for r in by_game:
        n = base_name.get(r["ndex"])
        key = (n, to_id(r["move"] or ""), r["gen"])
        if r["pokemon_id"] == r["ndex"] and n and key not in have and key not in seen:
            seen.add(key)
            conflicts.append(["learnset", n, r["gen"], "move", "", r["move"], "showdown (PokeAPI row kept in learnsets_by_game)"])

    # --- Moves, abilities, items, natures, type chart, machines
    stats["moves_by_gen"] = write_rows(OUT / "battle" / "moves_by_gen.csv",
                                       [{"pokeapi_move_id": r["num"], **r} for r in rows(sd / "moves_by_gen.csv")])
    stats["moves_by_game"] = write_rows(OUT / "battle" / "moves_by_game.csv", rows(pa / "moves_by_game.csv"))
    stats["abilities_by_gen"] = write_rows(OUT / "battle" / "abilities_by_gen.csv",
                                           [{"pokeapi_ability_id": r["num"], **r} for r in rows(sd / "abilities_by_gen.csv")])
    pa_items = {to_id(r["name"]): r for r in rows(pa / "items.csv")}
    items = []
    for r in rows(sd / "items_by_gen.csv"):
        p = pa_items.get(r["id"], {})
        items.append({"pokeapi_item_id": p.get("item_id", ""), **r, "category": p.get("category", ""),
                      "pocket": p.get("pocket", ""), "buy_price": p.get("buy_price", "")})
    stats["items_by_gen"] = write_rows(OUT / "battle" / "items_by_gen.csv", items)
    stats["items_pokeapi_only"] = write_rows(OUT / "battle" / "items_pokeapi_only.csv",  # key items, balls, berries Showdown skips
                                             [r for k, r in pa_items.items() if k not in {i["id"] for i in items}])
    flavours = {r["nature"]: r for r in rows(pa / "natures.csv")}
    stats["natures"] = write_rows(OUT / "battle" / "natures.csv",
                                  [{**r, "likes": flavours.get(r["nature"], {}).get("likes", ""),
                                    "dislikes": flavours.get(r["nature"], {}).get("dislikes", "")} for r in rows(sd / "natures.csv")])
    stats["type_chart_by_gen"] = write_rows(OUT / "battle" / "type_chart_by_gen.csv", rows(sd / "type_chart_by_gen.csv"))
    stats["machines"], stats["tm_locations_unmatched"] = machines(rows(pa / "machines.csv"))
    stats["game_text"] = write_rows(OUT / "game_text.csv", rows(pa / "flavor_text.csv"))  # Pokédex, move, item, ability text

    # --- Competitive (Smogon) and Legends: Z-A (Serebii): copied as they are
    stats["competitive_rows"] = 0
    for name in ("sets", "usage", "usage_details", "metagame_styles"):
        src, dst = PROCESSED / "smogon" / f"{name}.csv", OUT / "competitive" / f"{name}.csv"
        if name == "usage_details":
            n = copy_usage_details(src, dst)
        elif name == "sets":
            shutil.copy(src, dst)  # already has gen
            n = sum(1 for _ in open(dst, encoding="utf-8")) - 1
        else:
            n = write_rows(dst, [{"gen": format_gen(r["format"]), **r} for r in rows(src)])
        stats["competitive_rows"] += n
        stats[f"{name}_rows"] = n
    for f in sorted((PROCESSED / "serebii" / "tables").glob("legends_za_*.csv")):
        name = f.name.removeprefix("legends_za_")
        if name not in ZA_DROP:
            write_rows(OUT / "legends_za" / name, rows(f))
    stats["legends_za_tables"] = len(list((OUT / "legends_za").glob("*.csv")))

    stats["conflicts_learnset"] = sum(c[0] == "learnset" for c in conflicts)
    stats["conflicts"] = write_csv(OUT / "conflicts.csv", ["kind", "name", "gen", "field", "showdown", "pokeapi", "used"], conflicts)
    stats.update(entities_and_aliases(name_ids, items))
    stats.update(game_contents())
    log.info("merge structured: %s", stats)
    return stats


def game_contents() -> dict[str, int]:
    """What each game and DLC page lists (kb/overview.py), with each name matched to its entity and dossier.
    Names under "Characters" can be places too (Kitakami): the entity's own kind wins when the listed kind has none."""
    src = PROCESSED / "bulbapedia" / "tables" / "game_contents.csv"
    if not src.exists():
        return {}
    by_name: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for e in rows(OUT / "entities.csv"):
        by_name[e["name"].lower()].setdefault(e["kind"], e)
    out, matched = [], 0
    for r in rows(src):
        hits = by_name.get(r["name"].lower(), {})
        e = hits.get(r["kind"]) or (next(iter(hits.values())) if len(hits) == 1 else None)
        matched += e is not None
        out.append([r["game"], r["dlc"], r["page"], r["section"], e["kind"] if e else r["kind"], r["name"],
                    e["dossier"] if e else "", r["detail"]])
    n = write_csv(OUT / "games" / "game_contents.csv",
                  ["games", "dlc", "page", "section", "kind", "name", "dossier", "detail"], out)
    log.info("merge structured: game contents %d rows, %d matched to an entity", n, matched)
    return {"game_contents": n, "game_contents_matched": matched}


def machines(data: list[dict[str, str]]) -> tuple[int, int]:
    """PokeAPI's TM -> move table, plus where each TM is found (and S/V crafting materials) from Serebii's TM pages
    (process/serebii.tm_locations). Games are matched by name: "Red/Blue" and the folder "red-blue" -> "redblue".
    PokeAPI is incomplete for BDSP (17 of 100 TMs): TMs it lacks are added from Serebii (source "serebii")."""
    label = {to_id(r["games"]): (r["games"], r["gen"]) for r in data}
    by_key = {(to_id(r["games"]), tm_number(r["machine"])): r for r in data}
    for r in data:
        r.update(location="", craft_materials="", source="pokeapi")
    added = unmatched = 0
    for t in rows(PROCESSED / "serebii" / "tables" / "tm_locations.csv"):
        game, no = to_id(t["game"]), tm_number(t["machine"])
        # Z-A's DLC TMs are PokeAPI's "Mega Dimension" version group
        r = by_key.get((game, no)) or (by_key.get(("megadimension", no)) if game == "legendsza" else None)
        if r is None and game in label:
            r = {"games": label[game][0], "gen": label[game][1], "machine": t["machine"], "move": t["move"], "source": "serebii"}
            data.append(r)
            added += 1
        if r is None:
            unmatched += 1
            continue
        r["location"], r["craft_materials"] = t["location"], t["craft_materials"]
    log.info("merge structured: TM locations joined; %d TMs added from Serebii, %d unmatched", added, unmatched)
    return write_rows(OUT / "battle" / "machines.csv", data), unmatched


def tm_number(m: str) -> tuple[str, int] | str:
    """"TM01", "TM001" and "tm1" are the same machine."""
    hit = re.match(r"(?i)^(TM|HM|TR)\s*0*(\d+)$", m.strip())
    return (hit.group(1).upper(), int(hit.group(2))) if hit else m


def entities_and_aliases(name_ids: dict[str, tuple[str, str]], items: list[dict[str, str]]) -> dict[str, int]:
    """entities.csv: one row per thing, with every id and its dossier. aliases.csv: what players type for it."""
    sd = PROCESSED / "showdown"
    dossier: dict[tuple[str, str], tuple[str, str]] = {}  # (kind, ndex or id) -> (path, name)
    index = MERGED / "unstructured" / "dossiers" / "index.jsonl"
    if index.exists():
        for line in index.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            key = str(d.get("ndex", "")) if d["kind"] == "pokemon" else to_id(d["name"])
            dossier[(d["kind"], key)] = (f"dossiers/{d['path']}", d["name"])
    ent: list[list[str]] = []
    for name, (ndex, pid) in name_ids.items():
        ent.append(["pokemon", name, to_id(name), pid, ndex, pid, dossier.get(("pokemon", ndex), ("",))[0]])
    latest: dict[tuple[str, str], dict[str, str]] = {}
    for kind, file in (("move", "moves_by_gen"), ("ability", "abilities_by_gen")):
        for r in rows(sd / f"{file}.csv"):
            latest[(kind, r["id"])] = r
    for i in items:
        latest[("item", i["id"])] = i
    for (kind, sid), r in latest.items():
        pid = r.get("num", "") if kind != "item" else r.get("pokeapi_item_id", "")
        ent.append([kind, r["name"], sid, pid, "", "", dossier.get((kind, sid), ("",))[0]])
    for (kind, key), (path, name) in dossier.items():  # locations, trainers and characters have no table rows, only dossiers
        if kind in ("location", "trainer", "character"):
            ent.append([kind, name, key, "", "", "", path])
    n_ent = write_csv(OUT / "entities.csv", ["kind", "name", "showdown_id", "pokeapi_id", "ndex", "pokemon_id", "dossier"], ent)

    jp = japanese_ids(latest_snapshot("pokeapi") / "csv" / "pokemon_species_names.csv")
    al: dict[tuple[str, str], list[str]] = {}
    for r in rows(sd / "aliases.csv"):
        if r["kind"] in ("pokemon", "move", "item", "ability") and not (r["kind"] == "pokemon" and is_japanese(r["alias"], jp)):
            al.setdefault((r["alias"], r["name"]), [r["kind"], "showdown"])
    for kind, name, *_ in ent:
        if kind != "location":
            for v in variants(name):
                al.setdefault((v, name), [kind, "spelling"])
    n_al = write_csv(OUT / "aliases.csv", ["alias", "name", "kind", "source"],
                     sorted([a, n, k, s] for (a, n), (k, s) in al.items()))
    return {"entities": n_ent, "aliases": n_al}

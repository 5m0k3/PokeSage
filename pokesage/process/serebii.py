"""Serebii HTML pages -> one clean Markdown document per page, plus Legends: Z-A tables as CSV.

Per page:
  1. Repair the text encoding. The server says Latin-1, but some pages contain pasted UTF-8
     ("PokÃ©mon") and Windows-1252 punctuation (byte 0x92 = ’). Runs that are valid UTF-8 are
     re-decoded; leftover 0x80-0x9F bytes are read as Windows-1252.
  2. Keep only <main> (the page body). Menus, ads and banners sit outside it (~10k chars a page).
  3. HTML -> Markdown (pokesage/process/htmlmd.py), decoding icons: type icons -> "Fire",
     Pokémon sprites (/icon/025.png, pokemon/265-m.png) -> the Pokémon's name.

Output: data/processed/serebii/<game>/<page>.md, tables/*.csv, manifest.json.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from pokesage.kb.numbers import standardize_numbers

from .scope import OUT_OF_SCOPE_GAMES as OUT_OF_SCOPE
from .common import PROCESSED, audit, repair, finish, fresh_dir, latest_snapshot, log, write_csv, write_doc
from .htmlmd import Renderer, _grid, _own, _text, dedupe_columns, parse, to_markdown

# Site navigation (R6): "Click here for a list of all Routes", "check out our section here", "(See Below)".
SITE_NAV = re.compile(r"(?im)[ \t]*(?:\bclick here\b|\b(?:for more information[^.|\n]*, )?check out our\b[^.|\n]*\bhere\b)[^.|\n]*?(?:\.|(?=[ \t]*\|)|$)"
                      r"|\s*\((?:see (?:below|above))\)")
FORM = {"a": "Alolan ", "g": "Galarian ", "h": "Hisuian ", "p": "Paldean "}


class Icons:
    """Sprite path -> name. Only used for cells that have no text of their own."""

    def __init__(self) -> None:
        pa = latest_snapshot("pokeapi") / "csv"
        with open(pa / "pokemon_species_names.csv", encoding="utf-8") as fh:
            self.species = {int(r["pokemon_species_id"]): r["name"] for r in csv.DictReader(fh) if r["local_language_id"] == "9"}
        with open(pa / "pokemon.csv", encoding="utf-8") as fh:  # species with a regional form: (25, "a") for raichu-alola
            self.regional = {(int(r["species_id"]), r["identifier"].rsplit("-", 1)[1][0]) for r in csv.DictReader(fh)
                             if re.search(r"-(alola|galar|hisui|paldea)\b", r["identifier"])}
        with open(pa / "item_names.csv", encoding="utf-8") as fh:
            self.items = {re.sub(r"[^a-z0-9]", "", r["name"].lower()): r["name"] for r in csv.DictReader(fh) if r["local_language_id"] == "9"}

    def __call__(self, src: str) -> str:
        stem = src.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        if re.search(r"(pokemon|icon|sprites|evo)/", src):
            m = re.fullmatch(r"(\d{1,4})(?:-([a-z]+))?", stem)
            if m and int(m.group(1)) in self.species:
                form = m.group(2) or ""  # "741-p" is Pom-Pom Oricorio, not Paldean: only real regional forms get a prefix
                n = int(m.group(1))
                return (FORM.get(form, "") if (n, form[:1]) in self.regional else "") + self.species[n]
        if "itemdex/" in src:
            return self.items.get(re.sub(r"[^a-z0-9]", "", stem), "")
        return ""


def clean_title(title: str) -> str:
    return re.sub(r"\s*-\s*Serebii\.net\s*$|^Serebii\.net\s*-\s*", "", title).strip()


# Japanese script (kana, kanji, half-width kana): the use case is English. Serebii writes it as numeric entities.
JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]")


def drop_japanese(html: str) -> str:
    def entity(m: re.Match[str]) -> str:
        code = int(m.group(1)[1:], 16) if m.group(1)[0] in "xX" else int(m.group(1))
        return "" if JAPANESE.match(chr(code)) else m.group(0)
    return JAPANESE.sub("", re.sub(r"&#([xX][0-9a-fA-F]+|\d+);?", entity, html))  # ";" is optional, as in browsers


def main_html(html: str) -> str:
    i, j = html.find("<main>"), html.find("</main>")
    if i >= 0:
        html = html[i:j + 7 if j > i else len(html)]
    else:
        i = html.find('id="content"')  # 7 Colosseum pages have no <main>
        i = html.rfind("<div", 0, i) if i >= 0 else 0
        end = html.find('<div id="footer"', i)
        html = html[i:end if end > 0 else len(html)]
    # The right sidebar (game names, section links) sits inside <main>; pages without </main> also reach the site footer.
    html = re.sub(r"(?is)<(aside|footer)\b.*?</\1>", "", html)
    return drop_japanese(html)


HEADER_CLASSES = {"fooevo", "foo", "footype", "fooleft"}


def _cells(tr) -> list:
    return [td for td in tr.children if hasattr(td, "tag") and td.tag in ("td", "th")]


def _is_head(td) -> bool:
    return td.tag == "th" or td.attrs.get("class", "") in HEADER_CLASSES


def _is_data(t) -> bool:
    """A table of things: its first row is header cells (Serebii's 'fooevo' class or <th>)."""
    rows = _own(t, "tr")
    return bool(rows) and bool(_cells(rows[0])) and all(_is_head(td) for td in _cells(rows[0])) and len(rows) > 1 \
        and not any(_text(x) for td in _cells(rows[1]) for x in td.find_all("table"))


def _tables_in_order(node, section: str = "", out=None):
    """(section, table) for every data table, in page order. The section is the nearest heading, or
    for tables nested in a layout table, its caption cells: "#025 Pikachu > Version 2.0 Level Up"."""
    out = [] if out is None else out
    text = lambda n: " ".join(Renderer().inline(n).split()).strip("* ")  # noqa: E731
    for c in getattr(node, "children", []):
        if isinstance(c, str):
            continue
        if re.fullmatch(r"h[1-6]", c.tag):
            section = text(c)
        elif c.tag == "table" and _is_data(c):
            out.append((section, c))
        elif c.tag == "table":
            base, captions = section, []
            for tr in _own(c, "tr"):
                tds = _cells(tr)
                if len(tds) == 1 and tds[0].attrs.get("class", "") in ("pkmn", "fooleft") and text(tds[0]):
                    base, captions = text(tds[0]), []  # "#025 Pikachu": a new block
                elif tds and all(_is_head(td) for td in tds) and not any(td.find_all("table") for td in tds):
                    captions = [text(td) for td in tds]
                else:
                    for i, td in enumerate(tds):
                        sub = f"{base} > {captions[i]}" if i < len(captions) and captions[i] else base
                        _tables_in_order(td, sub, out)
            section = base
        else:
            section = _tables_in_order(c, section, out)[0]
    return section, out


def table_rows(t, r: Renderer) -> tuple[list[str], list[list[str]]]:
    """A data table as (header, rows): stacked header rows combined, description rows folded into a column."""
    head_n = r._head_rows(t)  # leading rows made only of header cells; a one-cell row under them is a caption
    grid = _grid(r.rows(t))
    header_rows, body = grid[:head_n], grid[head_n:]
    if not header_rows or not body:
        return [], []
    width = max(len(x) for x in grid)
    header = []
    for i in range(width):
        labels = [h[i] for h in header_rows if i < len(h) and h[i]]
        # "Base Stats" spans six columns over "HP", "Att", ...: the lowest label names the column
        header.append(labels[-1] if labels else f"col{i + 1}")
    rows: list[list[str]] = []
    group, groups = "", []
    if width > 1 and len(set(header)) == 1:  # the "header" is the first caption ("Rogue Mega Absol" over its text)
        group, header = header[0], ["details"] + [f"details {i + 1}" for i in range(1, width)]
    for b in body:
        b = b + [""] * (width - len(b))
        vals = [v for v in b[1:] if v]
        if b == header:
            continue  # a repeated header row
        if width > 1 and b[0] and all(v == b[0] for v in b):
            group = b[0]  # a caption row ("1st Place") names the rows below it
            continue
        if rows and len(set(vals)) <= 2 and vals and len(vals[0]) > 40 and b[0] in ("", rows[-1][0]):
            rows[-1].append(vals[0])  # the description row under a TM / item row
        elif any(b):
            rows.append(b)
            groups.append(group)
    if any(len(x) > width for x in rows):
        header.append("description")
        rows = [x + [""] * (width + 1 - len(x)) for x in rows]
    # Picture-only columns go, and so do picture columns: their icon names only repeat the Name column.
    keep = [i for i in range(len(header)) if any(x[i] for x in rows) and header[i].lower() not in ("pic", "picture", "image")]
    keep = dedupe_columns([[x[i] for i in keep] for x in rows], keep)
    if any(groups):
        return ["group"] + [header[i] for i in keep], [[g] + [x[i] for i in keep] for g, x in zip(groups, rows)]
    return [header[i] for i in keep], [[x[i] for i in keep] for x in rows]


def za_tables(out: Path, pages: dict[str, str], icons: Icons) -> dict[str, int]:
    """Legends: Z-A rows no structured source has (PokeAPI has 0 Z-A rows): every data table on every
    Z-A page, one CSV per page and table shape, columns as Serebii prints them plus the page section."""
    stats: dict[str, int] = {}
    r = Renderer(icons, head=_is_head)
    for path, html in sorted(pages.items()):
        if not path.startswith("/legendsz-a/") or path.endswith("/"):
            continue
        name = path.rsplit("/", 1)[-1].replace(".shtml", "")
        shapes: dict[tuple[str, ...], list[list[str]]] = {}
        for section, t in _tables_in_order(parse(main_html(html)))[1]:
            header, rows = table_rows(t, r)
            if rows:
                shapes.setdefault(tuple(header), []).extend([section] + x for x in rows)
        for k, (header, rows) in enumerate(sorted(shapes.items(), key=lambda kv: -len(kv[1]))):
            if len(rows) < 3:  # one-off info boxes, not tables of things
                continue
            fname = f"legends_za_{name}" + (f"_{k + 1}" if k else "")
            stats[fname] = write_csv(out / "tables" / f"{fname}.csv", ["section", *header], rows)
    return stats


def crosscheck_megas(out: Path) -> int:
    """Serebii's new Z-A Mega stats vs Showdown's future.json (decision D4). Writes every disagreement."""
    sd = PROCESSED / "showdown" / "species_by_gen.csv"
    mine = out / "tables" / "legends_za_megaevolutions.csv"
    if not (sd.exists() and mine.exists()):
        log.warning("serebii: skipping the Mega cross-check (need processed Showdown first)")
        return -1
    with open(sd, encoding="utf-8") as fh:
        future = {r["name"]: r for r in csv.DictReader(fh) if r["status"].startswith("Future")}
    cols = {"HP": "hp", "Att": "atk", "Def": "def", "S.Att": "spa", "S.Def": "spd", "Spd": "spe"}
    diffs, matched = [], 0
    with open(mine, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = re.fullmatch(r"Mega (.+?)(?: ([XYZ]))?", r["Name"])
            sd_name = f"{m.group(1)}-Mega" + (f"-{m.group(2)}" if m.group(2) else "") if m else ""
            s = future.get(sd_name)
            if not s:
                diffs.append([r["Name"], "missing in Showdown", "", ""])
                continue
            matched += 1
            diffs += [[r["Name"], c, r[c], s[k]] for c, k in cols.items() if r[c] != s[k]]
            if r["Type"].replace(" ", "/") != s["types"]:
                diffs.append([r["Name"], "type", r["Type"], s["types"]])
    write_csv(out / "crosscheck_showdown_za_megas.csv", ["mega", "field", "serebii", "showdown"], diffs)
    log.info("serebii: Z-A Megas cross-check: %d matched in Showdown, %d disagreements", matched, len(diffs))
    return len(diffs)


# ------------------------------------------------------------------ Scarlet/Violet Tera Raids
# Serebii prints raid Pokémon four to a row, each field ("Level", "Moves", "Item Drops") a row of four cells.
# The Markdown reads that grid column-wise into a long list; here it becomes one row per raid Pokémon.
ITEM_LINK = re.compile(r'href="/itemdex/([^"]+?)\.shtml"[^>]*>([^<]{2,40})</a>')
RAID_FIELDS = {"game?": "game", "level": "level", "tera type": "tera_type", "ability?": "ability"}


def _lines(node) -> list[str]:
    """Visible text of a cell, one entry per <br>-separated line; nested tables left out."""
    out, cur = [], []

    def walk(n) -> None:
        if isinstance(n, str):
            cur.append(n)
        elif n.tag == "br":
            out.append("".join(cur))
            cur.clear()
        elif n.tag != "table":
            for c in n.children:
                walk(c)

    for c in node.children:  # the node itself may be a table (a nested table's row is read on its own)
        walk(c)
    out.append("".join(cur))
    return [" ".join(s.split()) for s in out if s.strip()]


def _raid_drops(td, item_names: dict[str, str]) -> str:
    """The nested drops table: an item icon, then "*qty" and an optional "Guest"/"Host"/"21.7%" line."""
    drops = []
    for t in td.find_all("table"):
        for tr in _own(t, "tr"):
            cells = [c for c in tr.children if hasattr(c, "tag") and c.tag == "td"]
            imgs = tr.find_all("img")
            if not imgs:
                continue
            key = imgs[0].attrs.get("src", "").rsplit("/", 1)[-1].removesuffix(".png")
            name = item_names.get(re.sub(r"[^a-z0-9]", "", key.lower()), key)
            bits = _lines(cells[-1]) if len(cells) > 1 else []
            qty = bits[0].lstrip("*") if bits else ""
            note = f" ({', '.join(bits[1:])})" if len(bits) > 1 else ""
            drops.append(f"{name} ×{qty}{note}" if qty else name + note)
    return "; ".join(drops)


def tera_raids(out: Path, pages: dict[str, str]) -> int:
    items = PROCESSED / "pokeapi" / "items.csv"
    # Item ids -> names: Serebii's own item links on every page ("/itemdex/porygonfragment.shtml">Porygon Fragment),
    # then PokeAPI's names. The raid tables show icons only, so the id is all they give.
    item_names = {}
    for html in pages.values():
        for slug_, text in ITEM_LINK.findall(html):
            item_names.setdefault(re.sub(r"[^a-z0-9]", "", slug_.lower()), " ".join(text.split()))
    if items.exists():
        with open(items, encoding="utf-8", newline="") as fh:
            item_names.update({re.sub(r"[^a-z0-9]", "", r["name"].lower()): r["name"] for r in csv.DictReader(fh)})
    rows: list[list[str]] = []
    for path, html in sorted(pages.items()):
        m = re.fullmatch(r"/scarletviolet/teraraidbattles/(\d)star\.shtml", path)
        if not m:
            continue
        region = ""
        for table in parse(main_html(html)).find_all("table"):
            if table.attrs.get("class") != "trainer":
                continue
            group: list[dict[str, str]] = []
            for tr in _own(table, "tr"):
                tds = [c for c in tr.children if hasattr(c, "tag") and c.tag in ("td", "th")]
                if tr.find_all("h2"):
                    region = _lines(tr.find_all("h2")[-1])[0]
                    continue
                if tds and all(td.attrs.get("class") == "pkmn" for td in tds):
                    names = [" ".join(_lines(td)) for td in tds]
                    if any(names):  # the name row (the sprite row before it has no text)
                        group = [{"stars": m.group(1), "region": region, "pokemon": n} for n in names]
                        rows.extend(group)  # filled in place by the field rows below
                    continue
                for rec, td in zip(group, tds):
                    lines = _lines(td)
                    if not lines:
                        continue
                    label = lines[0].rstrip(":").lower()
                    if label in RAID_FIELDS:
                        rec[RAID_FIELDS[label]] = re.sub(r"\b(Battle|Catch); ", r"\1 ", "; ".join(lines[1:]))
                    elif label == "moves":
                        rest = lines[1:]
                        cut = rest.index("Additional Moves") if "Additional Moves" in rest else len(rest)
                        rec["moves"], rec["additional_moves"] = "; ".join(rest[:cut]), "; ".join(rest[cut + 1:])
                    elif label == "actions":
                        rest = lines[1:]
                        rec["actions"] = "; ".join(f"{a} {b}" for a, b in zip(rest[::2], rest[1::2]))
                    elif label.startswith("item drops"):
                        rec["drops"] = _raid_drops(td, item_names)
    cols = ["stars", "region", "pokemon", "game", "level", "tera_type", "ability", "moves", "additional_moves",
            "actions", "drops"]
    unique = dict.fromkeys(tuple(r.get(c, "") for c in cols) for r in rows)  # a few raids are listed twice
    return write_csv(out / "tables" / "sv_tera_raids.csv", cols, unique)


# ------------------------------------------------------------------ where each TM is found
# Everything else on Serebii's TM pages (type, power, effect) is in structured/battle/moves_by_game.csv; the
# location is the one new fact. Read row by row: half the pages use layout tables the data-table test rejects,
# and Scarlet/Violet puts the location (and its crafting materials) in rows below the TM row.
TM_NO = re.compile(r"^(TM|HM|TR)\s*0*(\d+)$")


def _cell_text(td) -> str:
    """All text of a cell, nested tables included, lines joined with "; "."""
    rows = [" ".join(_lines(tr)) for t in td.find_all("table") for tr in _own(t, "tr")]
    return "; ".join(_lines(td) + [r for r in rows if r])


def tm_locations(out: Path, tm_pages: list[tuple[str, str]]) -> int:
    rows: list[list[str]] = []
    for game, html in tm_pages:
        for table in parse(main_html(html)).find_all("table"):
            header: list[str] = []
            rec: list[str] | None = None
            for tr in _own(table, "tr"):
                tds = [c for c in tr.children if hasattr(c, "tag") and c.tag in ("td", "th")]
                texts = ["; ".join(_lines(td)) for td in tds]  # "Mt. Moon<br>Celadon City Store" -> "Mt. Moon; Celadon City Store"
                if tds and all(_is_head(td) for td in tds):
                    header = [h.rstrip(":").lower() for h in texts]
                    continue
                first = texts[0] if texts else ""
                if first.isdigit() and len(header) > 1 and header[1].upper() in ("TM", "HM"):
                    first = header[1].upper() + first  # Ruby/Sapphire: "#" column holds "01", the "TM"/"HM" header says which
                m = TM_NO.match(first)
                if m:
                    loc_col = next((i for i, h in enumerate(header) if "locat" in h), None)
                    if loc_col is None and not header and len(texts) >= 8:
                        loc_col = len(texts) - 1  # Gen 4-5 pages have no header row; the location is the last cell
                    craft_col = next((i for i, h in enumerate(header) if h == "craft"), None)
                    rec = [game, f"{m.group(1)}{int(m.group(2)):02d}", texts[1] if len(texts) > 1 else "",
                           texts[loc_col] if loc_col is not None and loc_col < len(texts) else "",
                           _cell_text(tds[craft_col]).replace(" * ", " ×") if craft_col is not None and craft_col < len(tds) else ""]
                    rows.append(rec)
                elif rec is not None and first.startswith("Location:"):
                    rec[3] = first
            for r in rows:
                r[3] = r[3].removeprefix("Location:").strip()
    return write_csv(out / "tables" / "tm_locations.csv", ["game", "machine", "move", "location", "craft_materials"], rows)


MASTERY_ROW = re.compile(r'(?s)</td>\s*</tr>\s*<tr>\s*<td class="fooinfo" colspan="4">((?:\s*<table.*?</table>)+)\s*</td>\s*</tr>')
TD = re.compile(r"(?s)<td([^>]*)>(.*?)</td>")


def _mastery_text(grids: str) -> str:
    """One move's value grids -> "Agile Speed 0; Std Speed 0; ...; Draining: Std Draining 50%, ...".
    Each grid is a title row, header cells (a colspan group header like "Stat Boost" is skipped), an optional
    effect sentence, then one row of values in the same order as the headers."""
    parts = []
    for grid in re.findall(r"(?s)<table[^>]*>(.*?)</table>", grids):
        labels, values, notes = [], [], []
        for attrs, text in TD.findall(grid):
            text = " ".join(re.sub(r"<[^>]+>", " ", text).split())
            if 'class="cen"' in attrs:
                values.append(text)
            elif 'class="fooinfo"' in attrs:
                notes.append(text)
            elif 'colspan="10"' not in attrs and not re.search(r'colspan="[2-9]"', attrs):
                labels.append(text)
        pairs = "; ".join(f"{l} {v}" for l, v in zip(labels, values))
        parts.append("; ".join(x for x in (*notes, pairs) if x))
    return "; ".join(p for p in parts if p)


def move_mastery(html: str) -> str:
    """Legends: Arceus Move Mastery lists each move in a row and its agile/strong-style values in a second row of
    small grids, which the converter flattened into one long cell. Fold the grids into a 5th cell on the move's row."""
    html = re.sub(r'(<td[^>]*?)\s*colspan="6"([^>]*>\s*Effect\s*</td>)', r'\1\2<td class="fooevo">Mastery</td>', html)
    return MASTERY_ROW.sub(lambda m: f'</td><td class="fooinfo">{_mastery_text(m.group(1))}</td></tr>', html)


def main() -> dict:
    raw = latest_snapshot("serebii")
    out = fresh_dir("serebii")
    icons = Icons()
    stats: Counter = Counter()
    used: set[Path] = set()
    fixed_pages = 0
    pages: dict[str, str] = {}
    tm_pages: list[tuple[str, str]] = []
    with open(raw / "pages.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            html, fixes = repair(rec["html"])
            fixed_pages += bool(fixes)
            pages[rec["path"]] = html
            if set(rec.get("games") or ["misc"]) <= OUT_OF_SCOPE:
                stats["skipped_out_of_scope"] += 1
                continue
            body = move_mastery(main_html(html)) if rec["path"].endswith("legendsarceus/movemastery.shtml") else main_html(html)
            md = standardize_numbers(SITE_NAV.sub("", to_markdown(body, icons, head=_is_head)))
            md = re.sub(r" ?\(\s*\)", "", re.sub(r"(?m);[ \t]*(?=\||$)", " ", md))  # separators and brackets left by a removed Japanese name ("Rowlet; |", "Wicked Thief ()")
            md = md.replace("â€\"", "—")  # one page has "â€" + a straight quote: an em dash whose last byte was lost upstream
            if len(md) < 150:
                stats["skipped_empty"] += 1
                continue
            game = (rec.get("games") or ["misc"])[0]
            rel = rec["path"].strip("/").split("/", 1)
            name = "index" if len(rel) == 1 or not rel[1] else rel[1].replace(".shtml", "").replace("/", "-")
            if name in ("tmhm", "tm", "tms"):
                tm_pages.append((game, html))
            path = out / game / f"{name}.md"
            if path in used:
                path = out / game / f"{name}-{len(used)}.md"
            used.add(path)
            stats["tokens"] += write_doc(path, {
                "source": "serebii", "title": clean_title(rec["title"]), "url": rec["url"], "games": rec.get("games", []),
                "gens": rec.get("gens", []), "type": rec["groups"][0], "sha256": rec["sha256"][:16], "snapshot": raw.name}, md)
            stats["docs"] += 1
    stats["pages_with_encoding_fixes"] = fixed_pages
    stats.update(za_tables(out, pages, icons))
    stats["sv_tera_raids"] = tera_raids(out, pages)
    stats["tm_locations"] = tm_locations(out, tm_pages)
    stats["za_mega_crosscheck_disagreements"] = crosscheck_megas(out)
    result = {**stats, "audit": audit(out)}
    log.info("serebii: %s", {k: v for k, v in result.items() if k != "audit"})
    finish(out, "serebii", raw, result)
    return result

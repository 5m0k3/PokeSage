"""StrategyWiki walkthrough pages -> one clean Markdown document per page.

StrategyWiki's walkthroughs are mostly data templates (trainers with teams, wild Pokémon with
levels and rates, shops), so each kind is handled the way the wiki itself handles it:
  - wikitext templates (Pokemon/Trainer, Pokemon/Trainer row, Pokemon/Wild, Pokemon/Fishing, ...)
    are expanded from their own source, which is part of the raw snapshot (pokesage/kb/expand.py);
  - four templates are Lua (`{{#invoke:Pokemon|wild_row}}`), which can't be expanded here, so they
    are mirrored below from Module:Pokemon (StrategyWiki revision 1179500, read 2026-10-23):
      Trainer mon  = game | National Dex no. | level   (+ item=, form=, gender=)
      Wild row     = game | mode | National Dex no. | level | rates...   mode: Base 1 rate, Time 3
                     (morning/day/night), DN 2 (day/night), Weather 9, Season 4
      Fishing row  = game | National Dex no. | level | Old Rod | Good Rod | Super Rod rates
                     ("a,b,c" = morning/day/night); 0 = not with that rod
      Shop         = items in order; a word that isn't an item ("Left cashier") is a sub-heading
  - templates holding prose in named parameters (ContentBox, sidebar, Tabs, Pokemon/New, ...) keep
    their title and contents; navigation boxes, notices and table styles are dropped.

Output: data/processed/strategywiki/<game>/<page>.md + manifest.json.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter

import mwparserfromhell
from mwparserfromhell.nodes import Template

from pokesage.kb.expand import SPRITES, Expander, flatten_nested_tables, tidy_tables
from pokesage.kb.numbers import standardize_numbers
from pokesage.kb.wikitext import render, to_markdown

from .scope import OUT_OF_SCOPE_GAMES
from .common import audit, repair, finish, fresh_dir, latest_snapshot, log, slug, write_doc

# {{Pokemon/Short|RS}}: game codes from the templates' own documented values.
GAME = {"RED": "Red", "BLU": "Blue", "YEL": "Yellow", "RB": "Red/Blue", "RBY": "Red/Blue/Yellow", "G": "Gold", "GOL": "Gold",
        "SIL": "Silver", "C": "Crystal", "CRY": "Crystal", "GS": "Gold/Silver", "GSC": "Gold/Silver/Crystal", "R": "Ruby",
        "RUB": "Ruby", "S": "Sapphire", "SAP": "Sapphire", "E": "Emerald", "EME": "Emerald", "RS": "Ruby/Sapphire",
        "RSE": "Ruby/Sapphire/Emerald", "FR": "FireRed", "LG": "LeafGreen", "FRLG": "FireRed/LeafGreen", "D": "Diamond",
        "DIA": "Diamond", "PEA": "Pearl", "PT": "Platinum", "PLA": "Platinum", "DP": "Diamond/Pearl",
        "DPPT": "Diamond/Pearl/Platinum", "HG": "HeartGold", "SS": "SoulSilver", "HGSS": "HeartGold/SoulSilver",
        "BLA": "Black", "WHI": "White", "BW": "Black/White", "B2": "Black 2", "W2": "White 2", "B2W2": "Black 2/White 2",
        "X": "X", "Y": "Y", "XY": "X/Y", "OR": "Omega Ruby", "AS": "Alpha Sapphire", "ORAS": "Omega Ruby/Alpha Sapphire",
        "SCA": "Scarlet", "VIO": "Violet", "SV": "Scarlet/Violet", "ZA": "Legends: Z-A"}
# Template:Pokemon/Trainer row opens "{{#if:{{{size|}}}| ..." inside its File link and never closes it; the
# wiki shows only the picture there, so the unclosed call is cut before expanding (a picture is dropped anyway).
TEMPLATE_PATCHES = {"Pokemon/Trainer row": ("{{#if:{{{size|}}}| {{!}} {{{size|}}}]]", "]]")}
RATE_COUNT = {"Base": 1, "Time": 3, "DN": 2, "Weather": 9, "Season": 4}
DROP = {"header nav", "header_nav", "footer nav", "contentboxcontainer", "prettytable", "controlstable", "sect-stub",
        "stub", "cleanup", "wikify", "subpage", "mergeto", "rename", "featured", "alphabettoc", "subtoc", "subtoc2",
        "floatingtoc", "youtube", "img", "needimage", "-", "--", "desc", "reflist", "spoilers", "unknown", "pokemon color"}
BUTTONS = {"switch", "gb", "ds", "3ds", "gc", "gba", "kbd"}


class Renderers:
    def __init__(self, templates: dict[str, str]):
        pa = latest_snapshot("pokeapi") / "csv"
        with open(pa / "pokemon_species_names.csv", encoding="utf-8") as fh:
            self.mon = {int(r["pokemon_species_id"]): r["name"] for r in csv.DictReader(fh) if r["local_language_id"] == "9"}
        self.ex = Expander(templates)

    def name(self, num: str) -> str:
        n = re.sub(r"\D", "", num or "")
        return self.mon.get(int(n), f"#{num}") if n else num

    def pre(self, wikitext: str) -> str:
        """Replace StrategyWiki-specific templates with plain wikitext, innermost first (also inside tables)."""
        code = mwparserfromhell.parse(wikitext)
        # Pre-order list reversed = children before parents, so a parent reads its already-replaced params.
        for t in reversed(code.filter_templates(recursive=True)):
            new = self.one(t)
            if new is not None:
                try:
                    code.replace(t, new)
                except ValueError:
                    pass  # already gone with a replaced parent
        return str(code)

    def one(self, t: Template) -> str | None:
        key = str(t.name).strip().lower()
        pos = [str(p.value).strip() for p in t.params if not p.showkey]
        named = {str(p.name).strip(): str(p.value).strip() for p in t.params if p.showkey}
        if key in DROP or key.startswith(":"):  # {{:Pokémon .../Table of contents}} is a transcluded menu
            return ""
        if key == "pokemon/short":
            return GAME.get((pos[0] if pos else "").upper(), pos[0] if pos else "")
        if key in BUTTONS:
            return " ".join(pos) if pos else ""
        if key == "pokemon/trainer mon":
            form = f" ({named['form']})" if named.get("form") else ""
            item = f" (Held item: {named['item']})" if named.get("item") else ""
            level = pos[2] if len(pos) > 2 else ""
            return f"{self.name(pos[1] if len(pos) > 1 else '')}{form} Lv. {level}{item}; "
        if key == "pokemon/wild row":
            mode = (pos[1] if len(pos) > 1 else "") or "Base"
            num = pos[2] if len(pos) > 2 else "0"
            if num in ("", "0"):
                return ""
            level = pos[3] if len(pos) > 3 else "-"
            rates = [(r + "%") if r else "-" for r in (pos[4 + i] if len(pos) > 4 + i else "" for i in range(RATE_COUNT.get(mode, 1)))]
            form = f" ({named['form']})" if named.get("form") else ""
            return f"\n|-\n| \n| {self.name(num)}{form}\n| {level}\n| " + " || ".join(rates) + "\n"  # empty cell: the sprite column
        if key == "pokemon/fishing row":
            num = pos[1] if len(pos) > 1 else "0"
            if num in ("", "0"):
                return ""
            rates = []
            for r in (pos[3 + i] if len(pos) > 3 + i else "" for i in range(3)):
                if not r:
                    continue
                if r == "0":
                    rates.append("-")
                elif "," in r:
                    rates.append(", ".join(f"{w}: {x}%" for w, x in zip(("Morn", "Day", "Night"), r.split(","))))
                else:
                    rates.append(r + "%")
            form = f" ({named['form']})" if named.get("form") else ""
            return f"\n|-\n| \n| {self.name(num)}{form}\n| {pos[2] if len(pos) > 2 else ''}\n| " + " || ".join(rates) + "\n"
        if key == "pokemon/shop":
            title = named.get("title", "Poké Mart")
            items = [x for x in pos if x.lower() not in ("left", "right", "center")]
            return f"\n**{title}:** " + ", ".join(items) + "\n"
        if key == "pokemon/new":
            n = named.get("number", "")
            head = f"No. {n.zfill(3)}: {named.get('pokemon', '')}" if n else named.get("pokemon", "")
            if named.get("pokemon2"):
                head += f" and No. {named.get('number2', '').zfill(3)}: {named['pokemon2']}"
            return f"\n\n**New Pokémon: {head}**\n\n{named.get('contents', '')}\n\n"
        if key in ("contentbox", "sidebar", "spoiler", "listcol", "collapsible list", "quote", "details"):
            title = named.get("title", "")
            body = named.get("contents") or named.get("list") or named.get("text") or (pos[0] if pos else "")
            return f"\n\n**{title}**\n\n{body}\n\n" if title else f"\n\n{body}\n\n"
        if key == "tabs":
            out = [f"\n\n**{named['title']}**\n"] if named.get("title") else ["\n"]
            for i in range(1, 30):
                if f"tab{i}" not in named:
                    break
                content = named.get(f"content{i}", "")
                if render(content).strip():
                    out.append(f"\n**{named[f'tab{i}']}:** {content}\n")
            return "".join(out) + "\n"
        if key == "pokemon za/mission":
            title = f"{named.get('type', '')} Mission {named.get('number', '')}: {named.get('name', '')}".strip()
            facts = [f"- {k.replace('_', ' ').capitalize()}: {v}" for k, v in named.items()
                     if v and k not in ("type", "number", "name", "image", "map") and not k.startswith(("image", "map"))]
            return f"\n\n**{title}**\n\n" + "\n".join(facts) + "\n\n"
        if key == "pokemon colosseum trainer":
            mons = [f"- {named[f'mon{i}']} Lv. {named.get(f'level{i}', '?')}" for i in range(1, 7) if named.get(f"mon{i}")]
            return f"\n\n**{named.get('name', '')}** · Reward: ₽{named.get('reward', '?')}\n" + "\n".join(mons) + "\n\n"
        if key == "bp":
            return f"{pos[0]} (Lv. {pos[1]})" if len(pos) > 1 and pos[1] else (pos[0] if pos else "")
        if key in ("a", "pokedex", "bpm", "bpa", "bpi", "pokeitem", "pkmni", "abbr", "bpl", "s", "col", "h2", "h3"):
            if key == "s" and len(pos) > 1:
                return pos[1]  # {{s|Moves|False Swipe}}
            if key in ("h2", "h3") and pos:
                return f"\n{'=' * int(key[1])}{pos[0]}{'=' * int(key[1])}\n"
            return pos[0] if pos else ""
        if key == "pokedollar":
            return "₽"
        if key == "n/a":
            return "—"
        if key in ("yes", "no"):
            return key.capitalize()
        return None  # wikitext templates (expanded next) and generic ones (the Markdown renderer)


# Source typos with one brace missing: "{{Pokedex|Pichu}" and "{s|Moves|X}}" (3 pages).
TYPO_CLOSE = re.compile(r"\{\{(\w[\w /]{0,20})\|([^{}|\n]{1,40})\}(?!\})")
TYPO_OPEN = re.compile(r"(?<!\{)\{(\w[\w /]{0,20})\|([^{}\n]{1,60})\}\}")
RELATIVE = re.compile(r"\[\[(?:\.\./|/)([^|\]]*?)/?(?:\|([^\]]*))?\]\]")


def convert(wikitext: str, r: Renderers, title: str) -> str:
    wikitext = re.sub(r"\]{3,}|\[{3,}", "", wikitext)  # "]]]Route 43]]]" on one page
    wikitext = TYPO_OPEN.sub(r"{{\1|\2}}", TYPO_CLOSE.sub(r"{{\1|\2}}", wikitext))
    text = RELATIVE.sub(lambda m: m.group(2) or m.group(1).rsplit("/", 1)[-1], wikitext)  # [[../Petalburg City/]]
    text = r.pre(text)
    text = r.ex.expand(text)
    text = r.pre(text)  # templates the expansion produced ({{Pokemon/Short|RS}}, {{PokeDollar}})
    text = re.sub(r"</?ul>", "", SPRITES.sub("", text))
    text = flatten_nested_tables(text)
    md = to_markdown(text, page_title=title)
    md = re.sub(r";\s*(?=\||$)", "", md, flags=re.M)  # the separator after a team's last Pokémon
    return standardize_numbers(tidy_tables(md))


def main() -> dict:
    raw = latest_snapshot("strategywiki")
    out = fresh_dir("strategywiki")
    pages = [json.loads(l) for l in open(raw / "pages.jsonl", encoding="utf-8")]
    templates = {p["title"].removeprefix("Template:"): p["wikitext"] for p in pages if "template" in p["groups"]}
    for name, (old, new) in TEMPLATE_PATCHES.items():
        if old not in templates.get(name, old):
            log.warning("strategywiki: the %s patch no longer applies; check the template", name)
        templates[name] = templates.get(name, "").replace(old, new)
    r = Renderers(templates)
    stats: Counter = Counter()
    used: set = set()
    for p in pages:
        if "walkthrough" not in p["groups"]:
            continue
        if set(p.get("games") or ["misc"]) <= OUT_OF_SCOPE_GAMES:  # Colosseum, XD (README scope)
            stats["skipped_out_of_scope"] += 1
            continue
        md = convert(repair(p["wikitext"])[0], r, p["title"])
        if len(md) < 200 or re.fullmatch(r"(?s)\W*", md):
            stats["skipped_short"] += 1
            continue
        game = (p.get("games") or ["misc"])[0]
        page = p["title"].split("/", 1)[1] if "/" in p["title"] else "index"
        path = out / game / f"{slug(page)}.md"
        if path in used:
            path = out / game / f"{slug(page)}-{p['pageid']}.md"
        used.add(path)
        stats["tokens"] += write_doc(path, {"source": "strategywiki", "title": p["title"], "url": p["url"], "revid": p["revid"],
                                            "games": p.get("games", []), "gens": p.get("gens", []), "snapshot": raw.name},
                                     f"# {p['title']}\n\n{md}")
        stats["docs"] += 1
    result = {**stats, "audit": audit(out)}
    log.info("strategywiki: %s", {k: v for k, v in result.items() if k != "audit"})
    finish(out, "strategywiki", raw, result)
    return result

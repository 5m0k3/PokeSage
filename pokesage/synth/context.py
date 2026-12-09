"""What a generator sees for one document: its body with the held-out games and duplicate parts removed,
cut into chunks small enough that a cheap model reads all of it.

Removing things here, in code, is more reliable than asking the model to ignore them: a model told "never
mention Legends: Z-A" still repeats a Z-A line that sits in its source text.
"""

from __future__ import annotations

import csv
import functools
import re
import yaml

from pokesage.merge.novelty import SENT, sections
from pokesage.merge.unstructured import parse
from pokesage.ingest.common import PROJECT_ROOT
from pokesage.process.common import MERGED

DOCS = MERGED / "unstructured"
TABLES = MERGED / "structured"
CONFIG = PROJECT_ROOT / "configs" / "synth.yaml"
SMOGON_SECTION = "## Competitive strategy (Smogon"  # Pokémon dossiers repeat strategy/smogon/: keep one copy
HEADING = re.compile(r"^(#{1,6}) (.*)$")


@functools.cache
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def tokens(text: str) -> int:
    return len(text) // 4  # the corpus's own estimate (bytes / 4); exact counts don't change any decision


@functools.cache
def holdout() -> re.Pattern[str]:
    """The held-out games' names plus every Pokémon, Mega Stone, move and ability that only exists in Z-A
    (tables mark them "Future (Legends: Z-A)"): "Mega Clefable" never says Z-A but is Z-A content."""
    names = set()
    for table in ("pokemon/pokemon_by_gen", "battle/items_by_gen", "battle/moves_by_gen", "battle/abilities_by_gen"):
        path = TABLES / f"{table}.csv"
        if not path.exists():
            continue
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row.get("status", "").startswith("Future"):
                name = row["name"]
                if "-Mega" in name:  # Raichu-Mega-X -> Mega Raichu X, as the prose writes it
                    base, _, rest = name.partition("-Mega")
                    name = f"Mega {base} {rest.strip('-')}".strip()
                names.add(name)
    alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(config()["holdout_text"] + (rf"|\b(?:{alts})\b" if alts else ""))


def strip(body: str) -> str:
    """Remove the Smogon copy, every section under a held-out heading (any level, down to the next heading of
    the same or higher level), and every sentence or bullet that names held-out content."""
    head_re = re.compile(config()["holdout_heading"])
    out, skip_level = [], 0
    for line in body.split("\n"):
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            if skip_level and level > skip_level:
                continue
            skip_level = 0
            if line.startswith(SMOGON_SECTION) or head_re.search(m.group(2)) or holdout().search(m.group(2)):
                skip_level = level
                continue
        elif skip_level:
            continue
        if not m and holdout().search(line):
            s = line.strip()
            if s.startswith(("-", "*", "|")) or re.match(r"\d+\.", s):
                continue  # a bullet or table row about the held-out game: drop it whole
            line = " ".join(p for p in SENT.split(line) if not holdout().search(p))
            if not line.strip():
                continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def chunks(body: str, max_tokens: int) -> list[str]:
    """Whole document if it fits; else its sections packed in order into chunks of at most ~max_tokens.
    A Pokémon dossier's "At a glance" block (types, stats per generation) leads every chunk, so a question
    about its Trivia still knows what the Pokémon is."""
    if tokens(body) <= max_tokens:
        return [body]
    parts = sections(body, max_chars=max_tokens * 4)
    lead = next((t for h, t in parts if h == "At a glance"), "")
    out, cur = [], ""
    for head, text in parts:
        if head == "At a glance":
            continue
        text = text[: max_tokens * 4]  # shortcut: a single section over the cap is cut, not split by H3; rare
        if cur and tokens(cur) + tokens(text) > max_tokens:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{text}".strip()
    if cur:
        out.append(cur)
    return [f"{lead}\n\n{c}".strip() if lead else c for c in out] or [body[: max_tokens * 4]]


def load(rel: str) -> tuple[dict, str]:
    """(front matter, stripped body) of a document under data/merged/unstructured."""
    fields, body = parse((DOCS / rel).read_text(encoding="utf-8"))
    return fields, strip(body)


@functools.cache
def aliases() -> dict[str, list[str]]:
    """Canonical name -> what players type ("Tyranitar" -> ["ttar"]), from structured/aliases.csv."""
    out: dict[str, list[str]] = {}
    path = TABLES / "aliases.csv"
    if path.exists():
        for row in csv.DictReader(path.open(encoding="utf-8")):
            out.setdefault(row["name"], []).append(row["alias"])
    return out


def doc_aliases(fields: dict) -> list[str]:
    names = {fields.get("entity") or "", fields.get("title") or ""} - {""}
    return sorted({a for n in names for a in aliases().get(n, [])} | set(fields.get("aliases") or []))[:8]


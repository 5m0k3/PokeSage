"""Your manual review of the largest pages (configs/merge_review.yaml), applied as each page is written.

Every rule matches output paths under data/merged/unstructured/ and names one action:
  drop            the page is left out (its facts are in a structured table, or it is out of scope)
  extract_tables  tables of MIN_EXTRACT+ rows move to data/merged/structured/reference/<path>.csv; a pointer
                  line takes each one's place, so the page keeps its prose and says where the exact data is
  drop_tables     tables of at least `min_rows` rows (default: all) are removed; the prose stays. With
                  `sections`, only tables under those headings (or their subheadings)
  drop_sections   the listed `sections` (heading and everything under it) are removed
  drop_dialogue   quoted in-game dialogue lines are removed (TV Mauville's show transcripts)
  prose_only      headings and paragraphs only: every list and table line is removed
  names_only      the intro plus one "- #013 Weedle" line per Pokémon heading ("Weedle**#013 Weedle**");
                  optional `rename` (new file name) and `title` (new H1)
  tera_raids      the intro plus a pointer to the raid table built from Serebii's HTML (process/serebii.tera_raids)
  keep            reviewed, nothing to change
  exclude         kept on disk but tagged `use: exclude` (neither fine-tuning nor RAG), by merge/metadata.py
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import yaml

from pokesage.process.common import MERGED, PROCESSED, write_csv

RULES = Path(__file__).resolve().parents[2] / "configs" / "merge_review.yaml"
REFERENCE = MERGED / "structured" / "reference"
MIN_EXTRACT = 5  # smaller tables (a 3-row legend) read better left in the text
PICTURE_COLUMNS = {"pic", "picture", "image", "selection pic", "sprite"}
POKEMON_HEADING = re.compile(r"\*\*(#\d+ [^*]+)\*\*\s*$")
TERA_RAIDS = "games/scarlet-violet/tera_raids.csv"


@dataclass
class Result:
    path: str | None  # output path under unstructured/, or None when the page is dropped
    body: str
    action: str = ""
    tables: list[str] = field(default_factory=list)  # structured/reference/... files written for this page


def load_rules(path: Path = RULES) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["rules"] if path.exists() else []


def prepare() -> None:
    """Start structured/reference/ afresh (this module owns it) and put the Tera Raid table in place."""
    shutil.rmtree(REFERENCE, ignore_errors=True)
    raids = PROCESSED / "serebii" / "tables" / "sv_tera_raids.csv"
    if raids.exists():
        (REFERENCE / TERA_RAIDS).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(raids, REFERENCE / TERA_RAIDS)


def apply(rules: list[dict[str, Any]], path: str, body: str) -> Result:
    rule = next((r for r in rules if fnmatch(path, r["match"])), None)
    if rule is None or rule["action"] in ("keep", "exclude"):  # exclude: kept on disk, tagged use: exclude (merge/metadata.py)
        return Result(path, body, rule["action"] if rule else "")
    action = rule["action"]
    if action == "drop":
        return Result(None, body, action)
    if action == "extract_tables":
        new_body, tables = extract_tables(body, path)
        return Result(path, new_body, action, tables)
    if action == "drop_tables":
        return Result(path, drop_tables(body, rule.get("min_rows", 0), set(rule.get("sections", []))), action)
    if action == "drop_sections":
        return Result(path, drop_sections(body, set(rule["sections"])), action)
    if action == "drop_dialogue":
        return Result(path, DIALOGUE.sub("", body), action)
    if action == "prose_only":
        return Result(path, prose_only(body), action)
    if action == "names_only":
        target = str(Path(path).with_name(f"{rule['rename']}.md")) if rule.get("rename") else path
        new = names_only(body)
        if rule.get("title"):
            new = re.sub(r"^# .*", lambda _: f"# {rule['title']}", new, count=1, flags=re.M)
        return Result(target, new, action)
    if action == "tera_raids":
        stars = re.search(r"(\d)star", path)
        what = "Tera Type, ability, moves, actions and item drops of every raid Pokémon" + (
            f"; this page's raids are the rows with stars = {stars.group(1)}" if stars else "")
        return Result(path, intro(body) + "\n\n" + pointer(TERA_RAIDS, contents=what), action, [TERA_RAIDS])
    raise ValueError(f"{RULES.name}: unknown action {action!r} for {rule['match']}")


# ------------------------------------------------------------------ Markdown blocks
def blocks(body: str) -> list[tuple[str, list[str]]]:
    """("table" | "text", lines): consecutive table rows form one table block."""
    out: list[tuple[str, list[str]]] = []
    for line in body.split("\n"):
        kind = "table" if line.lstrip().startswith("|") else "text"
        if out and out[-1][0] == kind:
            out[-1][1].append(line)
        else:
            out.append((kind, [line]))
    return out


def cells(line: str) -> list[str]:
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def table_parts(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows = [cells(l) for l in lines if not re.fullmatch(r"\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*", l.strip())]
    return (rows[0], rows[1:]) if rows else ([], [])


def pointer(csv_path: str, section: str = "", contents: str = "") -> str:
    label = f' (section "{section}")' if section else (f" ({contents})" if contents else "")
    return f"> *Full table: `data/merged/structured/reference/{csv_path}`{label}. Refer to it for exact details.*"


def extract_tables(body: str, path: str) -> tuple[str, list[str]]:
    """Tables with the same header go to one CSV with a `section` column (nearest heading or bold caption);
    the first header shape is <page>.csv, the next <page>_2.csv. Picture columns and empty columns are left out."""
    stem = path.removesuffix(".md")
    shapes: dict[tuple[str, ...], list[list[str]]] = {}
    names: dict[tuple[str, ...], str] = {}
    out: list[str] = []
    section, last_pointer = "", ""
    for kind, lines in blocks(body):
        if kind == "text":
            for l in lines:
                if l.startswith("#"):
                    section = l.lstrip("#").strip()
                elif re.fullmatch(r"\*\*[^*]+\*\*", l.strip()):
                    section = l.strip().strip("*")
                if l.strip():
                    last_pointer = ""  # text between two tables: the next pointer is needed again
            out += lines
            continue
        header, rows = table_parts(lines)
        if len(rows) < MIN_EXTRACT or not header:
            out += lines
            continue
        key = tuple(header)
        if key not in names:
            names[key] = f"{stem}.csv" if not names else f"{stem}_{len(names) + 1}.csv"
            shapes[key] = []
        shapes[key] += [[section] + r + [""] * (len(header) - len(r)) for r in rows]
        if last_pointer != names[key]:
            out.append(pointer(names[key], section))
            last_pointer = names[key]
    written = []
    for key, data in shapes.items():
        header = ["section", *_unique(list(key))]
        keep = [i for i, h in enumerate(header)
                if h.lower() not in PICTURE_COLUMNS and any(len(r) > i and r[i] for r in data)]
        unique = dict.fromkeys(tuple(r[i] if i < len(r) else "" for i in keep) for r in data)  # per-gender copies
        write_csv(REFERENCE / names[key], [header[i] for i in keep], unique)
        written.append(names[key])
    return "\n".join(out), written


def _unique(header: list[str]) -> list[str]:
    """Repeated column names ("Requirements" x5) numbered, so each CSV column has its own name."""
    seen: dict[str, int] = {}
    out = []
    for h in header:
        h = h or "column"
        seen[h] = seen.get(h, 0) + 1
        out.append(h if seen[h] == 1 else f"{h} {seen[h]}")
    return out


HEADING = re.compile(r"^(#{1,6}) (.+?)\s*$")
# A quoted line of dialogue ('*"We are the Fan Club!..."*', '- *"..."'), a "<four words>" placeholder line,
# "(one of the following)", or a bare condition the dialogue hung from ("- (if the first Pokémon is nicknamed)"):
# the rest of each program's description stays.
DIALOGUE = re.compile(r'(?m)^[ \t]*(?:- )*(?:\*?"[^\n]*|\*?<[^>\n]+>\*?[ \t]*|\((?:one of the following|if [^()\n]*)\)[ \t]*)(?:\n|$)')


def drop_tables(body: str, min_rows: int = 0, sections: set[str] = frozenset()) -> str:
    out: list[str] = []
    path: list[tuple[int, str]] = []  # open headings: (level, title)
    for kind, lines in blocks(body):
        if kind == "text":
            for l in lines:
                if m := HEADING.match(l):
                    level = len(m.group(1))
                    path = [h for h in path if h[0] < level] + [(level, m.group(2))]
            out += lines
            continue
        in_scope = not sections or any(t in sections for _, t in path)
        if not in_scope or (min_rows and len(table_parts(lines)[1]) < min_rows):
            out += lines
    return "\n".join(out)


def drop_sections(body: str, sections: set[str]) -> str:
    out: list[str] = []
    cut = 0  # level of the heading being removed (0: keeping)
    for l in body.split("\n"):
        if m := HEADING.match(l):
            level = len(m.group(1))
            if cut and level <= cut:
                cut = 0
            if not cut and m.group(2) in sections:
                cut = level
        if not cut:
            out.append(l)
    return "\n".join(out)


def prose_only(body: str) -> str:
    return "\n".join(l for l in body.split("\n") if not re.match(r"\s*(?:[-*|]|\d+\.)\s", l) and l.strip() != "|")


def intro(body: str) -> str:
    """The title and the prose before the first table, Pokémon heading or H2."""
    out = []
    for line in body.split("\n"):
        if line.startswith(("## ", "|")) or POKEMON_HEADING.search(line):
            break
        out.append(line)
    return "\n".join(out).strip()


def names_only(body: str) -> str:
    names = [f"- {m.group(1).strip()}" for l in body.split("\n") if (m := POKEMON_HEADING.search(l))]
    return intro(body) + "\n\n" + "\n".join(dict.fromkeys(names))

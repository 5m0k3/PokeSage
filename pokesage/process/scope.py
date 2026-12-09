"""Scope rules applied to every processed file at write time (common.write_doc / write_csv, dossiers):

  - English only: Japanese name notes, CJK/Hangul text, other-language sections, columns, labelled
    list items and foreign-name trivia are removed. The use case is English.
  - Colosseum and XD are out of scope (README): sections, list items, table rows and columns about
    only those two games are removed. Whole pages are skipped by each processor (OUT_OF_SCOPE_GAMES).

Prose that mentions those games for a main-series fact ("Altaria gained Heal Bell with the XD moves")
is kept: only text that is *about* them goes.
"""

from __future__ import annotations

import re

OUT_OF_SCOPE_GAMES = {"colosseum", "xd"}

# Kana, kanji, CJK punctuation (「」, the full-width space), Hangul, full-width forms ("２０番道路").
CJK = "ᄀ-ᇿ　-ヿ㄰-㆏㐀-䶿一-鿿가-힯＀-￯"
CJK_RE = re.compile(f"[{CJK}]")
LANGS = ("Japanese|Korean|Chinese|Mandarin|Cantonese|French|German|Italian|Spanish|Dutch|Portuguese|Polish|Russian|"
         "Thai|Swedish|Finnish|Czech|Danish|Norwegian|Hindi|Indonesian|Vietnamese|Greek|Turkish|Hebrew|Arabic|Hungarian")
LANG_WORDS = {w.lower() for w in LANGS.split("|")} | {"traditional", "simplified", "kanji", "kana", "romaji", "hangul"}

# "(Japanese: **リザードン** *Lizardon*)", one level of nested brackets allowed ("の (き)り (とお)し").
NOTE = re.compile(rf"\s?\((?:{LANGS})[^:()\n]{{0,30}}:(?:[^()\n]|\([^()\n]*\))*\)")
# The same note cut off with no closing bracket ("(Japanese: **２０番道路** *Bandōro* is in ..."): its name parts only.
OPEN_NOTE = re.compile(rf"\s?\((?:{LANGS}):\s*(?:\*\*[^*\n]*\*\*\s*)?(?:\*[^*\n]*\*)?")
# A note whose "(Japanese: **" was lost upstream: "**Cloudcap Pass** の (き)り (とお)し** *Cap Cloud Cut*) is ...".
ORPHAN_NOTE = re.compile(rf"(?<=\*\*) [{CJK}() ]+\*\* \*[^*\n]+\*\)")
BOLD_CJK = re.compile(rf"(?<![\w)])\*\*[^*\n]*[{CJK}][^*\n]*\*\*(?:\s*\*[^*\n]+\*)?")  # a trainer's "**ショウイチ** *Shōichi*"
LABEL = re.compile(rf"^\s*[-*]\s+\*\*(?:(?:{LANGS})\b[^*:]{{0,25}}|(?:Ja|Jp|Ko|Kr|Zh|Cn)_(?:title|romaji|romaja|caption)\w*):?\*\*")
FOREIGN_NAME = re.compile(rf"\b(?:{LANGS}) (?:and (?:{LANGS}) )?names?\b|\bnames? in (?:{LANGS})\b")
OTHER_LANG_HEADING = re.compile(r"(?i)^(?:names? )?in other languages$|^other languages$|^names? in other languages$")

GAME_ONLY_WORDS = {"in", "the", "pokémon", "colosseum", "xd", "gale", "of", "darkness", "and", "between", "obtainable",
                   "from", "channel"}
# "- XD: Cipher Key Lair (Shadow)", "- Colosseum · Phenac Poké Mart", "- In Pokémon Colosseum, Rattata's ..."
GAME_ITEM = re.compile(r"^\s*[-*]\s+(?:\*\*)?(?:(?:Pokémon )?(?:Colosseum|ColoXD|Colo|XD)(?: and (?:Pokémon )?XD)?(?:\*\*)?(?::|\s·|,)"
                       r"|In (?:Pokémon )?(?:Colosseum|XD)\b)")
GAME_CELL = re.compile(r"(?i)^(?:\*\*)?\(?(?:pokémon )?(?:colosseum|coloxd|colo|xd)(?:: gale of darkness)?\)?(?:\*\*)?$"
                       r"|only exists in pokémon (?:colosseum|xd)")  # "(Pokémon XD)", "Shadow Panic (Shadow move that only exists in Pokémon XD)"
GAME_COLUMN = re.compile(r"(?i)\b(?:from|in) (?:pokémon )?(?:colosseum|xd)\b")  # "In-battle icon from Colosseum"
# Prose about those games: "In Pokémon XD, Shadow Pokémon ...", "Move Tutor in Pokémon XD: Gale of Darkness".
GAME_SENTENCE = re.compile(r"\b[Ii]n (?:Pokémon )?(?:Colosseum|XD)\b")
GAME_TAG = re.compile(r"\s?\((?:Colo|XD|ColoXD)\)|,\s*ColoXD\b|\bColoXD,\s*|(?<=[A-Z])(?:Colo)?XD\b|(?<=[A-Z])Colo\b")  # "(Colo) (XD)", "RSEColoXD" -> "RSE"
HEADING = re.compile(r"^(#{2,6}) (.+?)\s*$")
MAGIC_WORD = re.compile(r"__(?:NO)?(?:TOC|FORCETOC|EDITSECTION|NOEDITSECTION|NOGALLERY)__")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"(])")


def _words(title: str) -> set[str]:
    return set(re.findall(r"[\wé]+", title.lower().replace("*", "")))


def _drop_heading(title: str) -> bool:
    words = _words(title)
    if OTHER_LANG_HEADING.match(title.strip("* ")) or (words and words <= LANG_WORDS | {"name", "names", "and"}):
        return True  # "Names in other languages", "Korean", "Traditional Chinese"
    return bool(words & {"colosseum", "xd"}) and words <= GAME_ONLY_WORDS  # "In Pokémon XD", "Colosseum and XD"


def drop_sections(md: str) -> str:
    out: list[str] = []
    skip_level = 0
    fence = False
    for line in md.split("\n"):
        fence ^= line.startswith("```")
        m = None if fence else HEADING.match(line)
        if m and skip_level and len(m.group(1)) <= skip_level:
            skip_level = 0
        if m and not skip_level and _drop_heading(m.group(2)):
            skip_level = len(m.group(1))
        if not skip_level:
            out.append(line)
    return "\n".join(out)


def clean_text(s: str) -> str:
    """One line or one CSV cell: name notes and CJK removed, plus the brackets and separators they leave."""
    if not (CJK_RE.search(s) or "(" in s and NOTE.search(s)):
        return s
    t = OPEN_NOTE.sub("", NOTE.sub("", ORPHAN_NOTE.sub("", s)))
    t = CJK_RE.sub("", BOLD_CJK.sub("", t))
    t = re.sub(r"\*\*\s*\*\*|(?<=\S )\*{1,2}(?= |$)|\(\s*[;,/]?\s*\)|\"\s*\"", "", t)  # emptied bold, italics, brackets
    t = re.sub(r"(?<=\S)[ \t]{2,}", " ", t)
    t = re.sub(r"[ \t]*[;,/][ \t]*(?=\|)", " ", t)  # a separator left before a cell's end ("Rowlet; |")
    t = re.sub(r"[ \t]*[;,/][ \t]*$", "", t)
    return re.sub(r"[ \t]+(?=[,.;:)])", "", t).rstrip()


def _drop_sentences(line: str) -> str | None:
    """Bullets and prose sentences about a foreign name or about Colosseum/XD go; table rows stay."""
    if not (FOREIGN_NAME.search(line) or GAME_SENTENCE.search(line)):
        return line
    if re.match(r"^\s*(?:[-*]|\d+\.)\s|^\s*\|", line):
        return None if not line.lstrip().startswith("|") else line  # a bullet about a foreign name goes; table rows stay
    kept = [s for s in SENTENCE.split(line) if not (FOREIGN_NAME.search(s) or GAME_SENTENCE.search(s))]
    return " ".join(kept) if kept else None


def _table_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _drop_column(header: str) -> bool:
    h = header.replace("*", "").strip()
    words = _words(h)
    return bool(words) and (words <= LANG_WORDS | {"name", "names"} and not words <= {"name", "names"}
                            or bool(GAME_CELL.match(h) or GAME_COLUMN.search(h)))


def fix_tables(md: str) -> str:
    """Drop other-language and Colosseum/XD columns, and rows for those two games."""
    lines, out, i = md.split("\n"), [], 0
    while i < len(lines):
        if not (lines[i].lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1])):
            out.append(lines[i])
            i += 1
            continue
        j = i + 2
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        header = _table_cells(lines[i])
        keep = [k for k, h in enumerate(header) if not _drop_column(h)]
        rows = [_table_cells(r) for r in lines[i + 2:j]]
        rows = [r for r in rows if not any(GAME_CELL.search(c) for c in r)]
        if len(keep) == len(header) and len(rows) == j - i - 2:
            out += lines[i:j]
        elif keep and rows:
            def row(cells: list[str]) -> str:
                return "| " + " | ".join(cells[k] if k < len(cells) else "" for k in keep) + " |"
            out += [row(header), "|" + "---|" * len(keep)]
            out += [row(r) for r in rows if any(r[k] for k in keep if k < len(r))]
        i = j
    return "\n".join(out)


def drop_empty_headings(md: str) -> str:
    """Remove H2-H6 headings with nothing under them (emptied by the cleanup above, or empty in the source), and
    wiki magic words like __TOC__. Read bottom-up, so a parent whose only child heading was empty goes too."""
    out: list[str] = []
    nxt: int | None = None  # level of the next kept heading below; 7 = text; None = end of document
    for line in reversed(MAGIC_WORD.sub("", md).split("\n")):
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            if nxt is None or nxt <= level:
                continue
            nxt = level
        elif line.strip():
            nxt = 1 if line.startswith("# ") else 7
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(reversed(out)))


def english_only(md: str) -> str:
    """A whole Markdown document: sections, lines, then tables."""
    md = drop_sections(md)
    out = []
    for line in md.split("\n"):
        if LABEL.match(line) or GAME_ITEM.match(line):
            continue
        line = clean_text(line)
        line = _drop_sentences(GAME_TAG.sub("", line))
        if line is not None:
            out.append(line)
    return drop_empty_headings(fix_tables("\n".join(out)))

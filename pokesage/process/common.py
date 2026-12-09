"""Shared helpers for the processors: output folders, CSV and Markdown writers, manifests, the audit."""

from __future__ import annotations

import csv
import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Iterable

from pokesage.ingest.common import DATA_DIR, log, write_manifest
from pokesage.ingest.spotcheck import latest_snapshot

from .scope import clean_text, english_only

PROCESSED = DATA_DIR / "processed"
# The merged corpus (pokesage/merge). Dossiers and Smogon's documents are written straight into it.
MERGED = DATA_DIR / "merged"

UTF8_RUN = re.compile(r"[\xc2-\xf4][\x80-\xbf]+")
C1 = re.compile(r"[\x80-\x9f]")
# UTF-8 that was read as Windows-1252 somewhere upstream: "â€”" is the three bytes of "—".
CP1252_RUN = re.compile("[ÃÂâ][\u0080-\u00ff\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc"
                        "\u2013-\u2026\u2030\u2039\u203a\u20ac\u2122]{1,2}")


def repair(html: str) -> tuple[str, int]:
    fixes = 0

    def utf8(m: re.Match[str]) -> str:
        nonlocal fixes
        try:
            out = m.group(0).encode("latin-1").decode("utf-8")
        except UnicodeDecodeError:
            return m.group(0)
        fixes += 1
        return out

    def cp1252(m: re.Match[str]) -> str:
        nonlocal fixes
        try:
            out = m.group(0).encode("latin-1").decode("cp1252")
        except UnicodeDecodeError:
            return ""  # 0x81, 0x8D, 0x8F, 0x90, 0x9D are undefined in Windows-1252
        fixes += 1
        return out

    def cp1252_utf8(m: re.Match[str]) -> str:
        nonlocal fixes
        try:
            out = m.group(0).encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return m.group(0)
        fixes += 1
        return out

    html = UTF8_RUN.sub(utf8, html)
    html = C1.sub(cp1252, html)
    return CP1252_RUN.sub(cp1252_utf8, html), fixes


def fresh_dir(source: str) -> Path:
    """data/processed/<source>/, emptied first: processed data is always rebuilt from raw."""
    out = PROCESSED / source
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)  # macOS Finder can re-create .DS_Store mid-delete
    return out


def write_csv(path: Path, header: list[str], rows: Iterable[Iterable[Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else clean_text(v) if isinstance(v, str) else v for v in r])
            n += 1
    return n


def slug(name: str) -> str:
    """File name for a title: "Énergie" -> "energie", "Nidoran♀" -> "nidoran-f". Accents are folded to ASCII
    (dropping them gave "nergie.md"); the exact title stays in each file's front matter and index."""
    name = name.lower().replace("♀", "-f").replace("♂", "-m")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def front_matter(fields: dict[str, Any]) -> str:
    """YAML front matter; values JSON-encoded so quotes and colons never break it."""
    lines = ["---"]
    for k, v in fields.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            lines += [f"  - {json.dumps(x, ensure_ascii=False)}" for x in v]
        elif v not in (None, ""):
            lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
    return "\n".join(lines + ["---", ""])


# Games likely newer than the base model's training data (decision D5: confirm Qwen3.5's cutoff). Documents
# about them carry `fresh: true` so the eval set can draw from them and fine-tuning can leave them out.
FRESH = {"legends-za", "mega-dimension", "champions"}


def write_doc(path: Path, fields: dict[str, Any], body: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if FRESH & set(fields.get("games") or []):
        fields = {**fields, "fresh": True}
    fields = {k: clean_text(v) if isinstance(v, str) else v for k, v in fields.items()}
    text = front_matter(fields) + english_only(body).strip() + "\n"
    path.write_text(text, encoding="utf-8")
    return len(text) // 4  # rough token estimate


def unique_path(folder: Path, name: str, used: set[Path]) -> Path:
    """folder/<slug>.md, with -2, -3 ... when two pages share a slug."""
    base = slug(name) or "page"
    p, i = folder / f"{base}.md", 2
    while p in used:
        p, i = folder / f"{base}-{i}.md", i + 1
    used.add(p)
    return p


# Leftovers that mean a renderer missed something (R12 in docs/processing-plan.md).
AUDIT = {
    "template": re.compile(r"\{\{|\}\}"),
    "wikilink": re.compile(r"\[\[|\]\]"),
    "html": re.compile(r"</?(?:div|span|table|td|tr|th|br|font|center|small|sup|sub|img|a)\b[^>]*>", re.I),
    "unicode_fraction": re.compile(r"[½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞]"),
    "mojibake": re.compile(r"Ã[\x80-\xbf©¨¡¢£¤¥¦§ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿]|â€"),
    "navigation": re.compile(r"(?im)^\W*(?:see also|for more information|main article)\b|\((?:see|refer to)\b"),
    # Wiki table syntax that leaked as text (the broken shop tables): cell attributes, table open/close.
    "table_syntax": re.compile(r'(?m)\b(?:rowspan|colspan|valign|cellpadding|cellspacing)\s*=\s*"?\d|style="[a-z-]+\s*:|^\s*[-|]*\s*\{\\?\||\|\}'),
}
LATEX = re.compile(r"\\(?:frac|tfrac|left|right|lfloor|rfloor|times|over|sqrt|approx|min|max)\b")  # formulas from <math>: real content


def audit(folder: Path) -> dict[str, Any]:
    """Count leftover markup in every .md under folder; return counts plus a few example files."""
    counts: dict[str, int] = {k: 0 for k in AUDIT}
    examples: dict[str, list[str]] = {k: [] for k in AUDIT}
    sizes: list[tuple[int, str]] = []
    for p in folder.rglob("*.md"):
        text = p.read_text(encoding="utf-8")
        body = text.split("\n---\n", 1)[-1]
        sizes.append((len(body) // 4, str(p.relative_to(folder))))
        no_math = "\n".join(l for l in body.splitlines() if not LATEX.search(l))
        for k, rx in AUDIT.items():
            if (n := len(rx.findall(no_math if k == "template" else body))):
                counts[k] += n
                if len(examples[k]) < 5:
                    examples[k].append(str(p.relative_to(folder)))
    sizes.sort()
    stats = {"docs": len(sizes), "leftovers": counts, "examples": {k: v for k, v in examples.items() if v}}
    if sizes:
        stats.update(tokens_total=sum(s for s, _ in sizes), tokens_median=sizes[len(sizes) // 2][0],
                     largest=[f"{p} ({s})" for s, p in sizes[-5:]])
    bad = {k: v for k, v in counts.items() if v}
    (log.warning if bad else log.info)("audit %s: %d docs, leftovers %s", folder.name, len(sizes), bad or "none")
    return stats


def finish(out: Path, source: str, raw: Path, stats: dict[str, Any], config: dict[str, Any] | None = None) -> None:
    raw_manifest = json.loads((raw / "manifest.json").read_text())
    write_manifest(out, source=source, snapshot=raw.name, licence=raw_manifest.get("licence", ""),
                   upstream={"raw_snapshot": f"{raw.parent.name}/{raw.name}", **raw_manifest.get("upstream", {})},
                   config=config or {}, stats=stats)


__all__ = ["MERGED", "PROCESSED", "audit", "repair", "finish", "fresh_dir", "latest_snapshot", "log", "slug", "unique_path",
           "write_csv", "write_doc"]

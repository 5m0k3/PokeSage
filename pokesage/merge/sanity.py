"""Read-only sanity check of data/merged/: files too big or too small, leftover markup, duplicates, broken CSVs.

    python -m pokesage.merge.sanity

Prints counts and the worst examples; changes nothing. Run it after every rebuild (docs/merging.md).
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from fnmatch import fnmatch

from pokesage.process.common import MERGED
from pokesage.process.scope import HEADING, MAGIC_WORD

from .structured import OUT as STRUCTURED
from .review import load_rules
from .unstructured import OUT as UNSTRUCTURED, TEMPLATE_LINE, parse

BIG, TINY, LONG_LINE = 10_000, 40, 5_000  # words, words, characters


def empty_headings(body: str) -> int:
    lines = [l for l in body.split("\n") if l.strip()]
    n = 0
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if m:
            nxt = HEADING.match(lines[i + 1]) if i + 1 < len(lines) else None
            if i + 1 == len(lines) or (nxt and len(nxt.group(1)) <= len(m.group(1))):
                n += 1
    return n


def bad_metadata(fields: dict) -> list[str]:
    """Standard fields (merge/metadata.py) that are missing or hold a value outside the vocabulary."""
    from pokesage.kb.games import ALL_GAMES, ALL_GENS, REGIONS
    from .metadata import RAG_AS, USES
    ok = {"games": set(ALL_GAMES), "gens": set(ALL_GENS), "regions": set(REGIONS)}
    bad = [f for f in ("doc_type", "games", "gens", "regions", "use", "rag_as") if not fields.get(f)]
    for f, allowed in ok.items():
        vals = fields.get(f) or []
        if vals not in (["all"], ["unknown"]) and not set(vals) <= allowed:
            bad.append(f"{f}={sorted(set(vals) - allowed)[:3]}")
    if fields.get("use") not in USES:
        bad.append(f"use={fields.get('use')}")
    if fields.get("rag_as") not in RAG_AS:
        bad.append(f"rag_as={fields.get('rag_as')}")
    return bad


def unstructured() -> None:
    problems: dict[str, list[tuple[int, str]]] = defaultdict(list)
    bodies: dict[int, list[str]] = defaultdict(list)
    for p in sorted(UNSTRUCTURED.rglob("*.md")):
        if p.name == "README.md":
            continue
        rel = str(p.relative_to(UNSTRUCTURED))
        text = p.read_text(encoding="utf-8")
        fields, body = parse(text)
        words = len(body.split())
        checks = {
            "over 10k words": words if words > BIG else 0,
            "under 40 words (not Smogon)": 1 if words < TINY and not rel.startswith("strategy/") else 0,
            "empty headings": empty_headings(body),
            "__TOC__ and other magic words": len(MAGIC_WORD.findall(body)),
            "template lines": len(TEMPLATE_LINE.findall(body)),
            "lines over 5k chars (outside tables)": sum(len(l) > LONG_LINE and not l.lstrip().startswith("|")
                                                        for l in body.split("\n")),
            "replacement characters": body.count("�"),
            "missing or invalid metadata": len(bad_metadata(fields)),
        }
        for name, n in checks.items():
            if n:
                problems[name].append((n, rel))
        bodies[hash(re.sub(r"^# .*\n", "", body.strip()).strip())].append(rel)
    for name, hits in problems.items():
        hits.sort(reverse=True)
        print(f"\n{name}: {len(hits)} files")
        for n, rel in hits[:80 if name == "over 10k words" else 5]:
            print(f"  {n:>8,}  {rel}")
    rules = load_rules()
    pending = [(n, rel) for n, rel in problems.get("over 10k words", []) if not any(fnmatch(rel, r["match"]) for r in rules)]
    print(f"\nover 10k words with no rule in configs/merge_review.yaml yet: {len(pending)} files")
    for n, rel in pending:
        print(f"  {n:>8,}  {rel}")
    dupes = [v for v in bodies.values() if len(v) > 1]
    print(f"\nexact duplicate documents: {sum(len(v) - 1 for v in dupes)} redundant "
          f"({Counter(v[0].split('/')[0] for v in dupes).most_common()})")


def structured() -> None:
    csv.field_size_limit(sys.maxsize)
    print("\n== structured")
    for p in sorted(STRUCTURED.rglob("*.csv")):
        with open(p, encoding="utf-8", newline="") as fh:
            r = csv.reader(fh)
            head = next(r, [])
            n = ragged = dup = 0
            filled = [False] * len(head)
            seen: set[int] = set()
            for row in r:
                n += 1
                if len(row) != len(head):
                    ragged += 1
                    continue
                filled = [f or bool(v) for f, v in zip(filled, row)]
                h = hash(tuple(row))
                dup += h in seen
                seen.add(h)
        empty = [c for c, f in zip(head, filled) if not f]
        flags = [f"ragged={ragged}" if ragged else "", f"duplicates={dup}" if dup else "",
                 f"empty columns={empty}" if empty and n else "", "under 3 rows" if n < 3 else "",
                 f"{p.stat().st_size / 1e6:.0f} MB" if p.stat().st_size > 20e6 else ""]
        if any(flags):
            print(f"  {str(p.relative_to(STRUCTURED)):45} {n:>9,} rows  {' '.join(f for f in flags if f)}")
    for m in sorted(MERGED.glob("*/manifest.json")):
        print(f"  {m.relative_to(MERGED)}: {m.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    print("== unstructured")
    unstructured()
    structured()

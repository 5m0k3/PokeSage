"""Sanity checks on a built chunk set, run before it is embedded (docs/chunking.md, "Sanity checks").

    .venv/bin/python scripts/check_chunks.py            # data/index/
    .venv/bin/python scripts/check_chunks.py t250       # data/index/t250/

Reads only chunks.jsonl and sections.jsonl. Exits with an error when a check that must hold fails;
the last lines are counts to read, not failures.
"""

import json
import re
import sys
from collections import Counter

from pokesage.kb import chunks as C

variant = sys.argv[1] if len(sys.argv) > 1 else None
folder = C.OUT / variant if variant else C.OUT
cfg = C.load_config()
sizes = cfg["defaults"] | (cfg["variants"][variant] if variant else {})

rows = [json.loads(l) for l in (folder / "chunks.jsonl").open()]
secs = {s["section_id"]: s for s in map(json.loads, (folder / "sections.jsonl").open())}
fails = []
MARKUP = re.compile(r"style=\"|\{\{|\[\[|'''|<ref|[\x00-\x08\x0b\x0c\x0e-\x1f�]")  # left over from the wiki pages


def check(name: str, bad: list) -> None:
    print(f"{'ok  ' if not bad else 'FAIL'} {name}: {len(bad)}" + (f"  e.g. {bad[:3]}" if bad else ""))
    if bad:
        fails.append(name)


ids = Counter(r["chunk_id"] for r in rows)
check("duplicate chunk ids", [i for i, n in ids.items() if n > 1])
seqs: dict[str, list[int]] = {}
for r in rows:
    seqs.setdefault(r["doc"], []).append(r["seq"])
check("documents with gaps in seq", [d for d, s in seqs.items() if s != list(range(len(s)))])
check("empty text or header", [r["chunk_id"] for r in rows if not r["text"].strip() or not r["header"].strip()])
# Only a short header row and its |---| line. A long first row is a data row that the page marked as a header.
check("table chunk without a data row", [r["chunk_id"] for r in rows if r["kind"] == "table"
                                         and r["text"].count("\n") == 1 and C.TABLE_SEP.fullmatch(r["text"].split("\n")[1].strip())
                                         and len(r["text"]) < 300])
check("missing games/gens/doc_type/source/use", [r["chunk_id"] for r in rows
                                                 if any(r[k] in (None, [], "") for k in ("games", "gens", "doc_type", "source", "use"))])
check("section_id or root_id not in sections.jsonl", [r["chunk_id"] for r in rows
                                                      if (r["section_id"] and r["section_id"] not in secs) or (r["root_id"] and r["root_id"] not in secs)])


def lines(text: str) -> list[str]:
    return [C._norm(l) for l in text.split("\n") if l.strip() and not C.HEAD.fullmatch(l.strip()) and not C.BOLD.fullmatch(l.strip())]


# A chunk's lines must all be in its parent. A line that Chunker.hard() cut is a piece of a parent line, so
# containment is tested on the text, not line by line.
check("chunk text not inside its parent section", [
    r["chunk_id"] for r in rows if r["section_id"]
    and any(l not in p for p in [C._norm(secs[r["section_id"]]["text"])] for l in lines(r["text"]))])

# Size: only a fenced block (a formula) may be over the limit, because it is never cut.
top = lambda r: cfg.get("doc_types", {}).get(r["doc_type"], {}).get("max", sizes["max"])  # noqa: E731
check("over max without a code fence", [(r["chunk_id"], r["tokens"]) for r in rows if r["tokens"] > top(r) and "```" not in r["text"]])

tok = sorted(r["tokens"] for r in rows)
dup = Counter(r["hash"] for r in rows)
print(f"\n{len(rows)} chunks, {len(secs)} sections, {len(seqs)} documents, {sum(tok):,} estimated tokens")
print(f"tokens: median {tok[len(tok) // 2]}, p95 {tok[int(.95 * len(tok))]}, max {tok[-1]}; "
      f"over max with a code fence: {sum(r['tokens'] > top(r) for r in rows)}")
# A caption such as "RB" whose only neighbour is already full stays a chunk of its own.
print(f"under 20 letters or digits: {sum(len(re.findall(r'[A-Za-z0-9]', r['text'])) < 20 for r in rows)}; "
      f"no parent section: {sum(r['section_id'] is None for r in rows)}; "
      f"same text as another chunk: {sum(dup[r['hash']] > 1 for r in rows)}; "
      f"stray wiki markup or control characters: {sum(bool(MARKUP.search(r['text'])) for r in rows)}")
sys.exit(1 if fails else 0)

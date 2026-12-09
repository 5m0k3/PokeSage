"""data/merged/unstructured/ -> data/index/chunks.jsonl + sections.jsonl, the input of the RAG index.

Two levels (docs/chunking.md):
  chunk    a small, single-topic piece with a header line; this is what gets embedded and BM25-indexed
  section  the larger text around it (`section_id`), which is what the model reads when a chunk is hit

How a document is cut, top-down:
  1. A section that fits under `max` stays whole, sub-headings included. Only a larger one is cut at its
     next heading level. A standalone bold line ("**1F**") counts as the deepest heading level.
  2. A section with no deeper heading that is still too large is cut at blocks (paragraphs, tables, code
     fences), then list items, then sentences. Tables are cut between rows with the header row repeated.
  3. Pieces under `min` are merged with their neighbour, keeping their headings as text.

Sizes are in configs/chunking.yaml. Run: python -m pokesage.kb.chunks
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from pokesage.kb import games as G
from pokesage.merge.unstructured import parse
from pokesage.ingest.common import setup_logging
from pokesage.process.common import MERGED, log

SRC = MERGED / "unstructured"
OUT = MERGED.parent / "index"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "chunking.yaml"
# Questions that carry the quote their answer came from: the eval dev split (never test) and Dataset A.
QUOTED = {"dev": MERGED.parent / "eval" / "dev.jsonl", "train": MERGED.parent / "synth" / "final" / "train.jsonl"}

USES = {"both", "rag", "eval"}  # `eval` (the held-out games) is served by RAG; only fine-tuning never sees it
META = ["doc_type", "entity", "dlc", "regions", "format", "topics", "source", "rank", "use"]  # copied from index.jsonl
SOURCE = {"bulbapedia": "Bulbapedia", "serebii": "Serebii", "strategywiki": "StrategyWiki", "fandom": "Fandom", "smogon": "Smogon"}
# Pokémon dossiers end with a copy of their Smogon analysis; the same text is indexed from strategy/ with its format.
SKIP = {"pokemon": "Competitive strategy (Smogon"}
PROFILE_ROOT = {"location", "trainer", "character"}  # dossiers whose summary is the lead paragraph + "Profile"

HEAD = re.compile(r"(#{1,6}) +(.+)")
BOLD = re.compile(r"\*\*([^*]{1,60})\*\*")  # a whole line in bold; a longer one is a sentence, not a caption
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[*])")
TABLE_SEP = re.compile(r"\|[-:| ]+\|?")
BOLD_LEVEL = 7  # below H6
# One pass that turns every ASCII character into a marker of its class, so a text's letters, digits, spaces
# and symbols can be counted with str.count. Characters outside ASCII are left as they are.
_CLASS = {i: "a" if chr(i).isalpha() else "0" if chr(i).isdigit() else " " if chr(i).isspace() else "." for i in range(128)}


# ------------------------------------------------------------------ the heading tree
@dataclass(eq=False)  # compared by identity: two sections can have the same title
class Node:
    level: int
    title: str
    blocks: list[str] = field(default_factory=list)  # text before the first sub-heading
    kids: list["Node"] = field(default_factory=list)


@dataclass
class Piece:
    chain: list[Node]  # the document node, then every heading down to this piece
    text: str


def blocks(text: str) -> list[str]:
    """Units that are never cut in the first pass: a paragraph or list, a table, a fenced block."""
    out: list[str] = []
    cur: list[str] = []
    kind, fence = None, False

    def flush() -> None:
        if cur:
            out.append("\n".join(cur))
            cur.clear()

    for line in text.split("\n"):
        if line.startswith("```"):
            if not fence:
                flush()
            cur.append(line)
            fence = not fence
            if not fence:
                flush()
                kind = None
            continue
        if fence:
            cur.append(line)
            continue
        k = "table" if line.startswith("|") else "text" if line.strip() else None
        if k != kind:
            flush()
        kind = k
        if k:
            cur.append(line)
    flush()
    return out


def tree(body: str) -> Node:
    """The document as nested sections. Returns the H1 node when the page has exactly one, else a level-0 node."""
    top = Node(0, "")
    stack = [top]
    buf: list[str] = []
    fence = False

    def flush() -> None:
        stack[-1].blocks += blocks("\n".join(buf))
        buf.clear()

    for line in body.split("\n"):
        if line.startswith("```"):
            fence = not fence
        m = None if fence else HEAD.fullmatch(line)
        b = None if fence or m else BOLD.fullmatch(line.strip())
        if b and b.group(1).rstrip().endswith((".", ":", ",")):
            b = None
        if not (m or b):
            buf.append(line)
            continue
        flush()
        level = len(m.group(1)) if m else BOLD_LEVEL
        while stack[-1].level >= level:
            stack.pop()
        node = Node(level, (m.group(2) if m else b.group(1)).strip())
        stack[-1].kids.append(node)
        stack.append(node)
    flush()
    return top.kids[0] if len(top.kids) == 1 and top.kids[0].level == 1 and not top.blocks else top


def heading(n: Node) -> str:
    return f"**{n.title}**" if n.level == BOLD_LEVEL else "#" * n.level + " " + n.title


def render(n: Node) -> str:
    """A section's text with its sub-headings, without its own heading (that goes in the header line)."""
    return "\n\n".join(n.blocks + [heading(k) + "\n\n" + render(k) for k in n.kids]).strip()


# ------------------------------------------------------------------ cutting
class Chunker:
    def __init__(self, c: dict[str, Any]):
        self.c = c
        self.body_max = c["max"] - c["header"]

    def tok(self, text: str) -> int:
        """Estimated tokens. With `token_weights` (the real config): tokens per letter, digit, symbol, space and
        non-ASCII character, fitted to the embedder's tokenizer. A digit costs about a token, a letter a fifth
        of one, so one number per characters would put a table of numbers at a third of its real size."""
        w = self.c.get("token_weights")
        if not w:
            return math.ceil(len(text) / self.c["chars_per_token"])
        s = text.translate(_CLASS)
        n = [s.count("a"), s.count("0"), s.count("."), s.count(" ")]
        return math.ceil(n[0] * w["letter"] + n[1] * w["digit"] + n[2] * w["symbol"] + n[3] * w["space"]
                         + (len(s) - sum(n)) * w["other"])

    def split(self, n: Node, chain: list[Node]) -> list[Piece]:
        chain = chain + [n]
        text = render(n)
        if self.tok(text) <= self.body_max:
            return [Piece(chain, text)] if text else []
        if n.blocks and n.blocks[0].startswith("- **Moves:**"):  # a Smogon set: its moves/item/EVs open every piece
            # Pack with the block's size already taken off the limit, so piece + block still fits under `max`.
            texts = Chunker(self.c | {"max": self.c["max"] - self.tok(n.blocks[0]) - 1}).pack(n.blocks)
            texts = texts[:1] + [n.blocks[0] + "\n\n" + t for t in texts[1:]]
        else:
            texts = self.pack(n.blocks)
        out = [Piece(chain, t) for t in texts]
        for k in n.kids:
            out += self.split(k, chain)
        return self.merge(out)

    def merge(self, pieces: list[Piece]) -> list[Piece]:
        """Join a piece under `min` with its neighbour; each side keeps the headings it loses as text lines."""
        out: list[Piece] = []
        for p in pieces:
            prev = out[-1] if out else None
            small = prev and (self.tok(prev.text) < self.c["min"] or self.tok(p.text) < self.c["min"])
            if small:
                keep = next((i for i, (a, b) in enumerate(zip(prev.chain, p.chain)) if a is not b), min(len(prev.chain), len(p.chain)))
                join = lambda q: "\n\n".join([heading(n) for n in q.chain[keep:]] + [q.text])  # noqa: E731
                both = join(prev) + "\n\n" + join(p)
                if self.tok(both) <= self.body_max:  # measured with the heading lines the join adds
                    out[-1] = Piece(p.chain[:keep], both)
                    continue
            out.append(p)
        return out

    def pack(self, bs: list[str]) -> list[str]:
        """Blocks -> pieces near `target`. A block over the limit is cut first; a table up to `table_whole` never is."""
        units: list[str] = []
        for b in bs:
            if b.startswith("|"):
                units += [b] if self.tok(b) <= self.c["table_whole"] else self.table(b)
            elif self.tok(b) <= self.body_max or b.startswith("```"):
                units.append(b)
            else:
                units += self.prose(b)
        return self.fill(units, "\n\n")

    def fill(self, units: list[str], sep: str) -> list[str]:
        out: list[str] = []
        cur: list[str] = []
        for u in units:
            if cur and self.tok(sep.join(cur + [u])) > self.c["target"]:
                out.append(sep.join(cur))
                cur = []
            cur.append(u)
        return out + [sep.join(cur)] if cur else out

    def hard(self, text: str, room: int) -> list[str]:
        """Last resort for one table row or one sentence over `room` tokens: cut near `target` at "; ", else at
        a space, else anywhere. The pieces joined by a space give the text back, so nothing is lost."""
        out: list[str] = []
        while self.tok(text) > room:
            size = max(1, int(min(room, self.c["target"]) * len(text) / self.tok(text)))  # characters, at this text's density
            i = text.rfind("; ", 1, size) + 1 or text.rfind(" ", 1, size)  # index of the space to cut at
            if i <= 0:
                out.append(text[:size])  # one unbroken run of characters
                text = text[size:]
            else:
                out.append(text[:i])
                text = text[i + 1:]
        return out + [text] if text else out

    def table(self, b: str) -> list[str]:
        """Row groups of about `table_target`, each opening with the header row and its separator.
        A single row that cannot fit under `max` with the header row is cut by hard()."""
        lines = b.split("\n")
        head = lines[:2] if len(lines) > 2 and TABLE_SEP.fullmatch(lines[1].strip()) else []
        if self.tok("\n".join(head)) > self.body_max - self.c["min"]:
            head = []  # a "header" that leaves no room for a row is a data row in disguise: it is not repeated
        room = max(self.c["min"], self.body_max - self.tok("\n".join(head)) - 1)
        out: list[str] = []
        cur: list[str] = []
        for row in (part for line in lines[len(head):] for part in self.hard(line, room)):
            if cur and self.tok("\n".join(head + cur + [row])) > self.c["table_target"]:
                out.append("\n".join(head + cur))
                cur = []
            cur.append(row)
        return out + ["\n".join(head + cur)]

    def prose(self, b: str) -> list[str]:
        """A long paragraph or list: cut between list items (an indented line stays with its item), then sentences."""
        items: list[str] = []
        for line in b.split("\n"):
            if items and line[:1].isspace():
                items[-1] += "\n" + line
            else:
                items.append(line)
        out: list[str] = []
        run: list[str] = []
        for it in items:
            if self.tok(it) > self.body_max:
                out += self.fill(run, "\n") + self.sentences(it)
                run = []
            else:
                run.append(it)
        return out + self.fill(run, "\n")

    def sentences(self, text: str) -> list[str]:
        """Pieces near `target`; each one after the first opens with the last sentence of the one before."""
        out: list[str] = []
        cur: list[str] = []
        for s in (part for sent in SENT.split(text) for part in self.hard(sent, self.body_max)):
            if cur and self.tok(" ".join(cur + [s])) > self.c["target"]:
                out.append(" ".join(cur))
                # the overlap sentence is dropped when it would push a long sentence over `max`
                fits = len(cur) > 1 and self.tok(cur[-1]) < self.c["min"] and self.tok(cur[-1] + " " + s) <= self.body_max
                cur = [cur[-1]] if fits else []
            cur.append(s)
        return out + [" ".join(cur)]


# ------------------------------------------------------------------ header and metadata
NAME = {g: names[0] if len(names) == 1 or ":" in names[0] or g.startswith("lets-go") else "/".join(names[:2])
        for g, _, _, names in G.GAMES}


@functools.cache
def _named(title: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    # mentions() falls back to regions ("Kanto" -> the Kanto games), which is too loose for a heading:
    # HeartGold's Kanto half is not Red and Blue. Only a game or generation named outright counts.
    if G._PLACE_RX.search(title):
        return (), ()
    games, gens = G.mentions(title)
    return tuple(games), tuple(gens)


def narrow(path: list[str], row: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(games, gens) for a chunk: the document's, or fewer when its deepest dated heading names a game or generation."""
    for h in reversed(path):
        games, gens = map(list, _named(h))
        if not gens:
            continue
        own = set(row["gens"])
        if not own & {G.ALL, G.UNKNOWN} and not set(gens) <= own:
            break  # the heading names something this page isn't about
        if not games:
            pool = G.games_of_gens(gens) if set(row["games"]) & {G.ALL, G.UNKNOWN} else row["games"]
            games = [g for g in pool if str(G.GEN_OF[g]) in gens]
        return games or row["games"], gens
    return row["games"], row["gens"]


def scope(games: list[str], gens: list[str]) -> str:
    """The game part of the header: up to 3 games by name, else a generation range."""
    if games == [G.ALL]:
        return "all games"
    if games == [G.UNKNOWN]:
        return ""
    if len(games) <= 3:
        return ", ".join(NAME[g] for g in games)
    if gens == [G.ALL]:
        return "Gen 1–9"
    n = [int(g) for g in gens if g.isdigit()]
    if not n:
        return ""
    return f"Gen {n[0]}–{n[-1]}" if n == list(range(n[0], n[-1] + 1)) and len(n) > 1 else "Gen " + ", ".join(map(str, n))


def header(title: str, path: list[str], row: dict[str, Any], games: list[str], gens: list[str]) -> str:
    if len(path) > 4:
        path = path[:1] + ["…"] + path[-2:]
    source = SOURCE.get(row["source"], row["source"] or "")
    parts = [" › ".join([title] + path), row["doc_type"].replace("_", " "),
             "" if row.get("format") else scope(games, gens),  # a Smogon title already names its format
             "" if source.lower() in title.lower() else source]
    return " | ".join(p for p in parts if p)


def kind(text: str) -> str:
    lines = [l for l in text.split("\n") if l.strip()]
    if "```" in text:
        return "formula"
    if sum(l.startswith("|") for l in lines) * 2 > len(lines):
        return "table"
    return "list" if sum(bool(re.match(r"\s*([-*]|\d+\.) ", l)) for l in lines) * 2 > len(lines) else "prose"


# ------------------------------------------------------------------ one document
def chunk_doc(row: dict[str, Any], body: str, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(chunks, sections) of one document. `row` is its index.jsonl row."""
    ck = Chunker(cfg["defaults"] | cfg.get("doc_types", {}).get(row["doc_type"], {}))
    doc = tree(body)
    if row["doc_type"] in SKIP:
        doc.kids = [k for k in doc.kids if not k.title.startswith(SKIP[row["doc_type"]])]
    path = row["path"]
    title = (row.get("title") or doc.title or Path(path).stem) + (" (supplement)" if row["doc_type"] == "supplement" else "")

    sections: dict[Any, dict[str, Any]] = {}  # node id (or "root") -> row, so a section is written once

    def section(key: Any, sid: str, heads: list[str], text: str) -> str:
        sections.setdefault(key, {"section_id": sid, "doc": path, "heading_path": heads, "text": text, "tokens": ck.tok(text)})
        return sections[key]["section_id"]

    # The dossier's summary, added to every parent so a deep section still says what the thing is.
    root_id = None
    glance = next((k for k in doc.kids if k.title == "At a glance"), None)
    profile = next((k for k in doc.kids if k.title == "Profile"), None) if row["doc_type"] in PROFILE_ROOT else None
    if path.startswith("dossiers/") and (glance or profile):
        parts = render(glance).split("\n\n") if glance else doc.blocks + ["## Profile"] + render(profile).split("\n\n")
        keep: list[str] = []
        for p in parts:
            if keep and ck.tok("\n\n".join(keep + [p])) > ck.c["root_cap"]:
                break
            keep.append(p)
        root_id = section("root", f"{path}#root", [(glance or profile).title], "\n\n".join(keep))

    chunks = []
    for seq, p in enumerate(ck.split(doc, [])):
        heads = [n.title for n in p.chain[1:]]
        games, gens = narrow(heads, row)
        head = header(title, heads, row, games, gens)
        # The parent: the largest enclosing section under the cap. None = read this chunk and its `seq` neighbours.
        parent = next((i for i, n in enumerate(p.chain) if ck.tok(render(n)) <= ck.c["parent_cap"]), None)
        is_root = bool(root_id) and len(p.chain) > 1 and p.chain[1] is (glance or profile)
        chunks.append({
            "chunk_id": f"{path}#{seq}", "doc": path, "seq": seq, "heading_path": heads,
            "kind": "root" if is_root else kind(p.text), "header": head, "text": p.text,
            "tokens": ck.tok(head) + ck.tok(p.text),
            "section_id": None if parent is None else section(
                id(p.chain[parent]), f"{path}#s{parent and len(sections)}" if parent else path,
                [n.title for n in p.chain[1:parent + 1]], render(p.chain[parent])),
            "root_id": None if parent == 0 or is_root else root_id,  # a whole-document parent already holds the summary
            "parent_doc": row.get("supplements") or None,
            "hash": hashlib.sha1(p.text.encode()).hexdigest()[:16],
            "games": games, "gens": gens, **{k: row.get(k) for k in META},
        })
    return chunks, list(sections.values())


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _pieced(s: str, hay: str, least: int = 60) -> bool:
    """True when `s` is in `hay` as a run of long pieces: a line that Chunker.hard() had to cut.
    Each piece must be `least` characters or the whole rest, so a lost line cannot pass word by word."""
    while s:
        lo, hi = 0, len(s)
        while lo < hi:  # the longest start of `s` found in `hay` (if a start is found, every shorter one is too)
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if s[:mid] in hay else (lo, mid - 1)
        if lo < min(least, len(s)):
            return False
        s = s[lo:].lstrip()
    return True


def missing(body: str, chunks: list[dict[str, Any]]) -> list[str]:
    """Lines of `body` (headings aside) that no chunk holds: the coverage check. Empty = nothing was lost."""
    hay = _norm(" ".join(c["text"] for c in chunks))
    out = []
    for line in body.split("\n"):
        s = _norm(line)
        if not s or s.startswith("```") or HEAD.fullmatch(s) or BOLD.fullmatch(s):
            continue
        if s not in hay and not all(_norm(x) in hay for x in SENT.split(s)) and not _pieced(s, hay):
            out.append(line)
    return out


# ------------------------------------------------------------------ the whole corpus
def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text())


def build(cfg: dict[str, Any] | None = None, variant: str | None = None) -> dict[str, Any]:
    """Write chunks.jsonl + sections.jsonl. `variant` names a `variants:` entry of the config (other sizes for
    the size sweep); its files go to data/index/<variant>/ and leave the base files alone."""
    cfg = cfg or load_config()
    out_dir = OUT
    if variant:
        cfg = cfg | {"defaults": cfg["defaults"] | cfg["variants"][variant]}
        out_dir = OUT / variant
    rows = [json.loads(l) for l in (SRC / "index.jsonl").open()]
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, list[int]] = defaultdict(list)
    docs: dict[str, int] = defaultdict(int)
    lost: list[str] = []
    by_doc: dict[str, tuple[list, list]] = {}
    hashes: set[str] = set()
    with (out_dir / "chunks.jsonl").open("w") as fc, (out_dir / "sections.jsonl").open("w") as fs:
        for row in rows:
            if row["use"] not in USES:
                continue
            _, body = parse((SRC / row["path"]).read_text())
            chunks, sections = chunk_doc(row, body, cfg)
            kept = body if row["doc_type"] not in SKIP else re.split(r"(?m)^## " + re.escape(SKIP[row["doc_type"]]), body)[0]
            if missing(kept, chunks):
                lost.append(row["path"])
            docs[row["doc_type"]] += 1
            sizes[row["doc_type"]] += [c["tokens"] for c in chunks]
            hashes.update(c["hash"] for c in chunks)
            by_doc[row["path"]] = (chunks, sections)
            fc.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
            fs.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in sections)

    d = cfg["defaults"]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    log.info(f"{'doc_type':14s} {'docs':>6s} {'chunks':>7s} {'p50':>5s} {'p95':>5s} {'max':>6s} {'<min':>6s} {'>max':>6s}")
    for t, xs in sorted(sizes.items()) + [("total", [x for xs in sizes.values() for x in xs])]:
        top = cfg.get("doc_types", {}).get(t, {}).get("max", d["max"])
        n = docs[t] if t != "total" else sum(docs.values())
        log.info(f"{t:14s} {n:6d} {len(xs):7d} {q(xs, .5):5d} {q(xs, .95):5d} {max(xs):6d} "
            f"{sum(x < d['min'] for x in xs) / len(xs):6.1%} {sum(x > top for x in xs) / len(xs):6.1%}")
    total = sum(len(xs) for xs in sizes.values())
    log.info(f"distinct chunk texts: {len(hashes)} of {total}; documents with lost lines: {len(lost)} {lost[:5]}")
    stats = {"docs": sum(docs.values()), "chunks": total, "distinct": len(hashes), "lost": lost}
    stats["evidence"] = {name: containment(name, p, by_doc) for name, p in QUOTED.items() if p.exists()}
    return stats


def containment(name: str, file: Path, by_doc: dict[str, tuple[list, list]]) -> dict[str, int]:
    """How often a question's evidence quote sits inside one chunk, and inside one parent. Needs no model:
    it only measures whether the cuts fall in the middle of answers."""
    from pokesage.synth.validate import quoted  # imported here: the chunker itself doesn't need the synth package

    n: dict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for line in file.open():
        r = json.loads(line)
        if r["doc"] not in by_doc or not r.get("evidence") or r["id"] in seen:  # train repeats rows per epoch
            continue
        seen.add(r["id"])
        chunks, sections = by_doc[r["doc"]]
        if not quoted(r["evidence"], "\n".join(c["text"] for c in chunks)):
            continue  # the page changed since the question was written, or the quote is in the skipped Smogon copy
        n["rows"] += 1
        hit = [c for c in chunks if quoted(r["evidence"], c["header"] + "\n" + c["text"])]
        n["in one chunk"] += bool(hit)
        ids = {c["section_id"] for c in chunks if c["section_id"]}
        n["in one parent"] += bool(hit) or any(quoted(r["evidence"], s["text"]) for s in sections if s["section_id"] in ids)
    log.info(f"evidence containment ({name}): " + ", ".join(f"{k} {v}" for k, v in n.items()))
    return dict(n)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", help="a `variants:` entry of configs/chunking.yaml, written to data/index/<variant>/")
    setup_logging()
    build(variant=ap.parse_args().variant)

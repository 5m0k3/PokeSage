"""Is this section new? Containment of its word 5-grams in the text already accepted.

containment = share of a section's 5-grams that already appear somewhere in the accepted corpus. A
reworded copy of a Bulbapedia paragraph still shares most 5-grams with it; a section that adds facts
doesn't. 5-grams are sampled by hash (1 in SAMPLE kept), the same sample on both sides, so the index for
the whole corpus stays small (~100 MB) while the estimate stays close (each section has hundreds of 5-grams).
"""

from __future__ import annotations

import re
import zlib

from pokesage.process.scope import drop_empty_headings

N, SAMPLE = 5, 8
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("é", "e"))


def grams(text: str) -> set[int]:
    w = words(text)
    out = set()
    for i in range(len(w) - N + 1):
        h = zlib.crc32(" ".join(w[i:i + N]).encode())
        if h % SAMPLE == 0:
            out.add(h)
    return out


class Index:
    def __init__(self) -> None:
        self.seen: set[int] = set()

    def add(self, text: str) -> None:
        self.seen |= grams(text)

    def score(self, text: str) -> tuple[float, int]:
        """(containment 0..1, estimated new words). Text too short to sample counts as fully known."""
        g, n = grams(text), len(words(text))
        if not g:
            return 1.0, 0
        c = len(g & self.seen) / len(g)
        return c, round(n * (1 - c))


def sections(body: str, max_chars: int = 6000) -> list[tuple[str, str]]:
    """Split a Markdown body at H2 ("## "); an H2 longer than max_chars (~1,500 tokens) is split again at H3.
    Returns (heading, text) pairs; the text before the first H2 is "(intro)", the page title line excluded."""
    parts: list[tuple[str, list[str]]] = [("(intro)", [])]
    for line in body.split("\n"):
        if line.startswith("## "):
            parts.append((line[3:].strip(), [line]))
        elif not (line.startswith("# ") and len(parts) == 1):
            parts[-1][1].append(line)
    out: list[tuple[str, str]] = []
    for head, lines in parts:
        text = "\n".join(lines).strip()
        if not text:
            continue
        if len(text) <= max_chars:
            out.append((head, text))
            continue
        sub: list[tuple[str, list[str]]] = [(head, [])]
        for line in lines:
            if line.startswith("### "):
                sub.append((f"{head} › {line[4:].strip()}", [line]))
            else:
                sub[-1][1].append(line)
        out += [(h, "\n".join(ls).strip()) for h, ls in sub if "\n".join(ls).strip()]
    return out


# ------------------------------------------------------------------ paraphrases of one known page
# 5-grams miss a paraphrase (Fandom rewrites Bulbapedia in its own words). When a section adds to a known
# page, each sentence is also checked against that page's vocabulary: a sentence whose content words are
# mostly already on the page says nothing new.
STOP = set("the a an and or of to in on at for with by from as is are was were be been it its this that these those "
           "which who when where while than then also only can will may has have had not but if into their there "
           "they them he she his her one two all any some more most such other after before during about over "
           "pokemon pokémon".split())
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"(])")


def content(text: str) -> set[str]:
    return {w.rstrip("s") for w in words(text) if len(w) > 2 and w not in STOP and not w.isdigit()} | \
           {w for w in words(text) if w.isdigit()}  # numbers are facts: a new level or percentage counts


def new_sentences(text: str, known: set[str], max_cover: float = 0.75) -> str:
    """Drop prose sentences and bullets of `text` whose content words are mostly in `known`.
    Headings and table rows stay (rows are checked as a whole section by containment)."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s.startswith(("#", "|")):
            out.append(line)
            continue
        pieces = [line] if s.startswith(("-", "*")) or re.match(r"\d+\.", s) else SENT.split(line)
        kept = [p for p in pieces if (c := content(p)) and len(c & known) / len(c) < max_cover]
        if kept:
            out.append(" ".join(kept))
    return drop_empty_headings("\n".join(out)).strip()  # headings left with nothing under them go too

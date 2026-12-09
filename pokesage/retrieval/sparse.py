"""The tokenizer of the keyword (BM25) side.

BM25 scores a chunk by the words it shares with the question: rare words count more, and a word repeated
many times counts less and less. It only works if the index and the question are cut into words the same
way, so both call tokenize() here. The database is told to split on spaces and nothing else (store.py).

Why our own, when the database has one built in: a generic tokenizer breaks the words that matter most in
this domain. "Ho-Oh" becomes "ho" and "oh", "Farfetch'd" loses its ending, and "Pokémon" may or may not
match "Pokemon". Owning it also means a different database later gives the same keyword results.

TOKENIZER_VERSION goes into the index manifest. Change it whenever tokenize() changes: an index built with
one version must not be searched with another.
"""

from __future__ import annotations

import re
import unicodedata

from pokesage.kb import games as G

TOKENIZER_VERSION = "2"  # 2: a generation is one token ("Generation III", "Gen 3" -> gen3)

# A Markdown link target "](https://...)" or a bare URL: long strings of junk "words" that match nothing.
_URL = re.compile(r"\]\([^)\s]*\)?|https?://\S+")
# A word: letters and digits, which may be joined inside by ' - or . ("ho-oh", "farfetch'd", "lv.50", "1.5").
_WORD = re.compile(r"[a-z0-9]+(?:['’.\-][a-z0-9]+)*")
_JOINER = re.compile(r"['’.\-]")
# "Generation III", "Gen 3", "Gen. IV to VI", "Generation VI onward": the pattern games.py uses on wiki text,
# here in any letter case because a question may be typed in lower case.
GEN_RX = re.compile(G._GEN_RX.pattern, re.I)
_NUMBER = re.compile(r"\d[\d.]*[a-z]*")  # "50", "1.5", "1.5x", "200p"

# Words that appear in almost every chunk and carry no meaning. Short on purpose: BM25 already gives common
# words little weight, and an aggressive list can delete a name ("It", "Will-O-Wisp").
STOP = frozenset("""a an and are as at be been but by can could did do does for from had has have how i if in into is
it its me my of on or our so than that the their them then there these they this those to was we were what when
where which who whom why will with would you your""".split())


def _stem(w: str) -> str:
    """Strip a plural "s" only: "moves" -> "move", "evolves" -> "evolve". A full stemmer would also map
    unrelated names onto each other; this one step fixes the most common mismatch."""
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


def _gen_tokens(m: re.Match) -> str:
    """One word per generation named. BM25 scores single words and keeps no word order, so "gen" and "3" as
    two words would match every header with "Gen" in it and every 3 on a page."""
    a = G._gen_no(m.group(1).upper())
    b = G._gen_no(m.group(2).upper()) if m.group(2) else 9 if m.group(3) else a
    return " " + " ".join(f"gen{n}" for n in range(min(a, b), max(a, b) + 1)) + " "


def tokenize(text: str) -> list[str]:
    """Text -> the words that are indexed or searched for, in order, repeats kept (BM25 counts them)."""
    text = GEN_RX.sub(_gen_tokens, text)
    # NFKD splits "é" into "e" + an accent mark; dropping the marks gives "pokemon" for "Pokémon".
    t = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()
    t = _URL.sub(" ", t)
    out: list[str] = []
    for m in _WORD.finditer(t):
        w = m.group()
        if _NUMBER.fullmatch(w):       # keep a number whole: "1.5" must not become "1" and "5"
            out.append(w)
            continue
        parts = _JOINER.split(w)
        if len(parts) > 1:             # "ho-oh" -> "hooh" + "ho" + "oh": a question may write it either way
            out.append("".join(parts))
        out += parts
    return [_stem(w) for w in out if (len(w) > 1 or w.isdigit()) and w not in STOP]

"""Query understanding: read the question once, and say what it names and which search terms to add.

    analyse("Where is the Move Deleter in Pokémon Emerald?")
      games  [emerald]    gens [3]
      terms  [move, deleter, pokemon, emerald]          the question's own words (weight 1)
      added  [game_emerald, gen3, hoenn]                expansion terms (lower weight)

Both the keyword search and the reranker use this one result, so they cannot disagree about what the
question is about.

Why expand at all: BM25 only matches words that are literally there. A page tagged for Emerald whose text
says "Hoenn" or "Generation III" but never "Emerald" is invisible to the word "emerald". Adding what the
game implies makes that page findable.

THE SCOPE RULE. A term may be added only if it is true of everything the original word names: wider or
equal, never a sibling. "Emerald" may add its generation and its region. It must never add Ruby, Sapphire
or Platinum: those are other games, and a question about Emerald would start retrieving their pages.

Two kinds of added term:
  metadata tokens  `gen3`, `game_emerald`: single made-up words that build.py writes into every chunk from
                   its `gens`/`games` tags (and sparse.tokenize writes `gen3` for "Generation III" in text).
                   One word per concept, because BM25 scores single words: "gen" + "3" would match every
                   header with "Gen" in it and every 3 on a page.
  plain words      a region ("hoenn"), an official name for a nickname, the other form of a piece of jargon.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from pokesage.kb import games as G
from pokesage.retrieval.sparse import GEN_RX, tokenize

# Smogon formats a question can name -> how a chunk's `format` field ("gen9ou", "gen8nationaldex") shows it.
# Short tier names are matched in capitals only: "ou" and "ag" are also ordinary letters in words.
_TIERS = re.compile(r"\b(OU|UU|RU|NU|PU|ZU|LC|AG|VGC|BSS|1v1)\b|(?i:\b(ubers|monotype|doubles|national dex|battle stadium|little cup|stabmons)\b)")
_FORMAT_KEY = {"national dex": "nationaldex", "battle stadium": "battlestadium", "bss": "battlestadium", "little cup": "lc"}
_GAME_WORDS = {w for _, _, _, names in G.GAMES for n in names for w in n.lower().replace("!", "").replace(",", "").split()}
_GAMES_OF_GEN = {gen: [g for g, n, _, _ in G.GAMES if n == gen] for gen in range(1, 10)}
# Pokémon Champions is usually written without "Pokémon" ("in Champions VGC 2026"), and games.mentions() only
# knows the full title, because "champions" is also an ordinary word ("the Champions of Kanto"). So: a capital
# C, and a format word after it or "in" before it. Kept here, not in games.py: games.mentions() also tags
# chunks when the corpus is merged, and changing it would change the chunks and invalidate their vectors.
_CHAMPIONS = re.compile(r"\bChampions\b(?=\s+(?:VGC|OU|UU|BSS|Battle|Regulation|Reg|Doubles|Singles)\b)|\bin\s+Champions\b(?!\s+of\b)")
_TERA = re.compile(r"(?i)\btera(?:stal\w*)?\b")  # Terastallization exists only in Generation 9


def named_games(text: str) -> list[str]:
    """Games a text names outright, by title or abbreviation; not games implied by a region or a place."""
    t = G._norm(text)
    return list(dict.fromkeys([G._TITLE[m.group(1).lower()] for m in G._TITLE_RX.finditer(t)]
                              + [g for m in G._ABBR_RX.finditer(t) for g in G._ABBR[m.group(1)]]))


def plain(text: str) -> str:
    """Lower-case, accents and punctuation removed, single spaces: "Farfetch'd" and "farfetchd" compare equal."""
    t = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^a-z0-9 ]", "", t.replace("-", " ")).split())


@dataclass
class Query:
    question: str
    terms: list[str]                       # the question's own tokens
    added: list[str] = field(default_factory=list)    # expansion tokens, none of them already in `terms`
    why: dict[str, list[str]] = field(default_factory=dict)  # which rule added what, for traces and debugging
    games: list[str] = field(default_factory=list)    # games and generations the question is about (reranker)
    gens: list[str] = field(default_factory=list)
    entities: set[str] = field(default_factory=set)   # plain official names of the things it names
    formats: set[str] = field(default_factory=set)


class Entities:
    """Finds the Pokémon, moves, items, abilities, places and people a question names, from the merged tables
    (entities.csv: official names; aliases.csv: nicknames such as "lando-t")."""

    def __init__(self, structured: Path):
        self.names: dict[str, str] = {}   # plain spelling -> plain official name
        self.strict: set[str] = set()     # one-word names that are also English words ("Cut", "Rest", "Return")
        self.longest = 1
        for r in csv.DictReader((structured / "entities.csv").open(encoding="utf-8")):
            p = plain(r["name"])
            if p:
                self.names[p] = p
                if " " not in p and r["kind"] != "pokemon":
                    self.strict.add(p)
                self.longest = max(self.longest, len(p.split()))
        for r in csv.DictReader((structured / "aliases.csv").open(encoding="utf-8")):
            a, p = plain(r["alias"]), plain(r["name"])
            if len(a) > 2 and p in self.names and a not in self.names:
                self.names[a] = p
                # A one-word nickname is often an ordinary word: "moon" (Roaring Moon), "hands" (Iron Hands),
                # "press" (Body Press). It must be capitalised to count, and a word of a game's title never
                # counts: the "Moon" of "Ultra Moon" is not Roaring Moon.
                if " " not in a:
                    self.strict.add(a)
        self.longest = min(self.longest, 5)

    def find(self, question: str) -> dict[str, str]:
        """{the spelling used in the question: the official name}; the two differ when a nickname was used."""
        words = plain(question).split()
        capitalised = {plain(w) for w in re.findall(r"\b[A-Z][\w'’-]+", question)}
        found = {}
        for n in range(self.longest, 0, -1):          # longest names first: "Mr. Mime" before "Mime"
            for i in range(len(words) - n + 1):
                key = " ".join(words[i:i + n])
                # "can it learn cut" names the move; "cut the tree" does not. Without a parser, the capital
                # letter is the only cheap signal, so a one-word move/item name must be written with one.
                if key in self.names and (key not in self.strict or (key in capitalised and key not in _GAME_WORDS)):
                    found[key] = self.names[key]
        return found


class Analyser:
    def __init__(self, entities: Entities | None = None, synonyms: list[list[str]] | None = None, expand: bool = True):
        self.entities, self.expand = entities, expand
        # Each synonym group: forms that mean the same thing. A form written in capitals ("EV", "OU") must be
        # written that way in the question; anything else is matched in any case.
        self.groups = [[(f, re.compile(r"(?<![\w-])" + re.escape(f) + r"(?![\w-])", 0 if f != f.lower() else re.I)) for f in g]
                       for g in synonyms or []]

    def __call__(self, question: str, expand: bool | None = None) -> Query:
        games, gens = G.mentions(question)
        if _CHAMPIONS.search(question) and "champions" not in games:
            games.append("champions")
        if (_TERA.search(question) or "champions" in games) and "9" not in gens:
            gens.append("9")
        found = self.entities.find(question) if self.entities else {}
        q = Query(question, tokenize(question), games=games, gens=gens, entities=set(found.values()),
                  formats={_FORMAT_KEY.get(f.lower(), f.lower()) for m in _TIERS.finditer(question) for f in m.groups() if f})
        if not (self.expand if expand is None else expand):
            return q

        def add(rule: str, tokens: list[str]) -> None:
            new = [t for t in dict.fromkeys(tokens) if t not in q.terms and t not in q.added]
            if new:
                q.added += new
                q.why.setdefault(rule, []).extend(new)

        text = G._norm(question)
        named = named_games(question)
        for g in named:
            # A game -> its own tag, its generation, its region. Wider or equal: every Emerald page is a
            # Generation III page and a Hoenn page. Never another game of the same generation.
            add("game", [f"game_{g}", f"gen{G.GEN_OF[g]}"] + ([G.REGION_OF[g]] if G.REGION_OF[g] != G.UNKNOWN else []))
        for m in G._DLC_RX.finditer(text):                    # a DLC -> the game it belongs to
            g = G.DLC[G._DLC_ID[m.group(1).lower().replace("armour", "armor")]]
            add("dlc", [f"game_{g}", f"gen{G.GEN_OF[g]}"])
        for m in GEN_RX.finditer(question):                   # a generation -> every game of it (all in scope)
            for n in _gen_span(m):
                add("generation", [f"game_{g}" for g in _GAMES_OF_GEN[n]])
        # Full names -> the abbreviation, only when the question names every game the abbreviation stands
        # for. "Emerald" alone must not add "rse": RSE also means Ruby and Sapphire.
        for abbr, covered in G._ABBR.items():
            if set(covered) <= set(named) and not re.search(r"(?<![\w-])" + abbr + r"(?![\w-])", text):
                add("abbreviation", [abbr.lower()])
        for used, official in found.items():                  # a nickname -> the official name, nothing else
            if used != official:
                add("alias", tokenize(official))
        for group in self.groups:                             # jargon and format names: any form -> the others
            if any(rx.search(question) for _, rx in group):
                add("synonym", [t for form, rx in group if not rx.search(question) for t in tokenize(form)])
        return q


def _gen_span(m: re.Match) -> range:
    """The generations one GEN_RX match covers: "Gen 3" -> 3; "Generation III-V" -> 3, 4, 5; "Gen 6 onward" -> 6..9."""
    a = G._gen_no(m.group(1).upper())
    b = G._gen_no(m.group(2).upper()) if m.group(2) else 9 if m.group(3) else a
    return range(min(a, b), max(a, b) + 1)

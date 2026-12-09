"""Reranking: reorder the fused candidates before the best few are handed to the model.

One interface (Reranker), two implementations, chosen by `rerank.name` in configs/retrieval.yaml:

    RuleReranker   hand-written boosts from things the two searches cannot see: which game the question is
                   about, which Pokémon/move/item it names, which Smogon format, how trusted the source is
    NoReranker     passes the fused order through (the switch to turn the rules off)

A model-based reranker (a cross-encoder that reads question and chunk together) is the usual production
choice and plugs in as a third class with the same rerank() method. The rules here are the cheap, explainable
baseline it would have to beat.

The rule weights are starting values, not tuned (docs/progress.md, "Watchouts"). bench.py reports every
number with the reranker on and off.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Protocol

from pokesage.kb import games as G
from pokesage.retrieval.query import Query, named_games, plain
from pokesage.retrieval.sparse import tokenize
from pokesage.retrieval.store import Hit


class Reranker(Protocol):
    def rerank(self, query: Query, hits: list[Hit]) -> list[Hit]:
        """Hits in the new order, best first, with `score` (and `rules`) filled in. `query` is the question
        as query.py analysed it: its text, and the games, generations, names and formats found in it."""
        ...


class NoReranker:
    def rerank(self, query: Query, hits: list[Hit]) -> list[Hit]:
        for h in hits:
            h.score = h.fused
        return hits


def dedupe(hits: list[Hit]) -> list[Hit]:
    """Keep the first (best) of chunks with identical text. The corpus repeats passages across pages (6% of
    chunks), and a repeat in the context costs tokens for no new information. Applied with any reranker."""
    seen: set[str] = set()
    return [h for h in hits if not (h.chunk["hash"] in seen or seen.add(h.chunk["hash"]))]


def game_match(chunk: dict, games: set[str], gens: set[str]) -> bool | None:
    """Is the chunk about the game (or, if none is named, the generation) the question names? None when the
    question names neither, or the chunk is tagged "all games"/unknown: then there is nothing to judge.
    A chunk whose header names an asked game counts as about it, whatever its page is tagged: the Ange page is
    tagged Legends: Z-A, but its section "History › Pokémon X and Y" is about X and Y."""
    if games and set(named_games(chunk["header"])) & games:
        return True
    have, asked = (set(chunk["games"]), games) if games else (set(chunk["gens"]), gens)
    if not asked or not have or have & {G.ALL, G.UNKNOWN}:
        return None
    return bool(have & asked)


def format_match(chunk: dict, formats: set[str]) -> bool | None:
    """Is the chunk's Smogon format one the question names? None when either side has no format.
    "championsvgc2026" and "gen9vgc2025" both count as VGC: the game prefix and the year are not the format."""
    fmt = re.sub(r"^(gen\d+|champions)", "", chunk["format"] or "")
    if not formats or not fmt:
        return None
    return any(fmt == f or fmt.startswith(f) or (len(f) > 3 and f in fmt) for f in formats)


class RuleReranker:
    """score = fused score x (1 + the sum of the boosts). A boost of 0.3 moves a chunk past neighbours whose
    fused score is up to 30% higher, so the rules reorder near-ties and cannot rescue an irrelevant chunk."""

    def __init__(self, weights: dict[str, float], keep: int, max_per_doc: int, diversity: bool = True):
        self.w, self.keep, self.max_per_doc, self.diversity = weights, keep, max_per_doc, diversity

    def boosts(self, hit: Hit, q_games: set[str], q_gens: set[str], q_entities: set[str], q_formats: set[str],
               q_tokens: set[str]) -> dict[str, float]:
        c, w, out = hit.chunk, self.w, {}
        # 1. Game: the same question has different answers in different games, and the embedder barely
        #    separates "in Emerald" from "in Platinum". A chunk tagged "all games" is neither helped nor hurt.
        game = game_match(c, q_games, q_gens)
        if game is not None:
            out["game"] = w.get("game", 0) if game else -w.get("game_mismatch", 0)
        # 2. Entity: the chunk is from the page of something the question names.
        if q_entities and (plain(c["entity"] or "") in q_entities or any(e in plain(c["header"]) for e in q_entities)):
            out["entity"] = w.get("entity", 0)
        # 3. Coverage: the share of the question's words the chunk contains. BM25 rewards rare words one by
        #    one; this rewards a chunk for having *all* of them.
        if q_tokens:
            out["coverage"] = w.get("coverage", 0) * len(q_tokens & set(tokenize(c["header"] + "\n" + c["text"]))) / len(q_tokens)
        # 4. Format: a competitive question about OU should read the OU analysis, not the Ubers one.
        if format_match(c, q_formats):
            out["format"] = w.get("format", 0)
        # 5. Source rank: 1 marks the preferred source for this kind of page (set when the corpus was merged).
        if c["rank"] == 1:
            out["source_rank"] = w.get("source_rank", 0)
        return out

    def rerank(self, query: Query, hits: list[Hit]) -> list[Hit]:
        games, gens, entities, formats, tokens = query.games, query.gens, query.entities, query.formats, set(query.terms)
        for h in hits:
            h.rules = self.boosts(h, set(games), set(gens), entities, formats, tokens)
            h.score = h.fused * (1 + sum(h.rules.values()))
        hits = sorted(hits, key=lambda h: -h.score)
        if not self.diversity:  # the limits below cost 7.5 points of "right chunk in the top 10" (docs/indexing.md)
            return hits[:self.keep]
        # Diversity: one chunk per parent section (the model is given the whole parent anyway), and a cap per
        # page so one long page cannot fill the context.
        out, sections, per_doc = [], set(), defaultdict(int)
        for h in hits:
            sid, doc = h.chunk["section_id"], h.chunk["doc"]
            if (sid and sid in sections) or per_doc[doc] >= self.max_per_doc:
                continue
            sections.add(sid)
            per_doc[doc] += 1
            out.append(h)
        return out[:self.keep]


def make(name: str, weights: dict[str, float], keep: int, max_per_doc: int, diversity: bool = True) -> Reranker:
    """The reranker named in configs/retrieval.yaml. To add a model-based one: write a class with rerank()
    and add a branch here."""
    if name == "none":
        return NoReranker()
    if name == "rules":
        return RuleReranker(weights, keep, max_per_doc, diversity)
    raise ValueError(f"unknown reranker: {name}")

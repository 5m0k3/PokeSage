"""The retriever: question in, ranked chunks and the parent sections to show the model out.

    question --> embed --> dense search (meaning) --+
             \\-> tokenize -> BM25 search (words) --+--> fusion --> drop repeats --> reranker --> parents

Why two searches: the dense side finds a passage that says the same thing in other words; the keyword side
finds the exact name, code or number ("TM32", "Lv. 34") that an embedding blurs. Each misses what the other
catches, so their results are fused.

Built from parts (store, embedder, reranker) named in configs/retrieval.yaml. This class holds no database
or model code of its own.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from pokesage.process.common import MERGED, log
from pokesage.retrieval import embedder as E
from pokesage.retrieval import query as Q
from pokesage.retrieval import rerank as R
from pokesage.retrieval.store import Hit, LanceStore, Store

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "retrieval.yaml"


# ------------------------------------------------------------------ config
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an unknown key in the YAML is an error, not ignored


class StoreCfg(_Strict):
    backend: Literal["lancedb"]
    path: Path


class DenseCfg(_Strict):
    enabled: bool
    top_k: int
    index: Literal["hnsw", "none"]
    m: int
    ef_construction: int
    ef: int
    recall_target: float
    instruction: str
    instruction_alternatives: list[str] = []
    vectors: Path | None = None  # folder of the chunk vectors this index was built from; None = the chunk set's folder


class EmbedderCfg(_Strict):
    name: Literal["precomputed", "http", "openrouter"]
    path: Path
    url: str
    model: str
    key_env: list[str] = []      # http/openrouter: .env names holding the API key
    batch: int = 64              # http/openrouter: texts per request


class ExpansionCfg(_Strict):
    enabled: bool
    weight: float


class SparseCfg(_Strict):
    enabled: bool
    top_k: int
    expansion: ExpansionCfg


class FusionCfg(_Strict):
    k: int
    dense_weight: float
    sparse_weight: float
    keep: int


class RerankCfg(_Strict):
    name: Literal["rules", "none"]
    keep: int
    max_per_doc: int
    diversity: bool = True       # one chunk per section and max_per_doc per page, after scoring
    weights: dict[str, float]


class ContextCfg(_Strict):
    max_parents: int
    max_tokens: int


class Config(_Strict):
    set: Literal["base", "t250", "t600"]
    store: StoreCfg
    dense: DenseCfg
    embedder: EmbedderCfg
    sparse: SparseCfg
    fusion: FusionCfg
    rerank: RerankCfg
    context: ContextCfg
    synonyms: list[list[str]] = []


def load_config(path: Path | None = None) -> Config:
    return Config(**yaml.safe_load((path or CONFIG).read_text()))


# ------------------------------------------------------------------ result
@dataclass
class Result:
    hits: list[Hit]                      # ranked chunks, with the score of every stage
    contexts: list[dict[str, Any]]       # parent sections for the model, best first
    timings: dict[str, float] = field(default_factory=dict)  # milliseconds per stage
    degraded: list[str] = field(default_factory=list)        # stages that failed and were skipped
    query: Q.Query | None = None                             # what was understood from the question
    stages: dict[str, list[Hit]] = field(default_factory=dict)  # each stage's list ("dense", "sparse", "fused"), for traces


def rrf(dense: list[Hit], sparse: list[Hit], k: int, dense_weight: float, sparse_weight: float) -> list[Hit]:
    """Reciprocal rank fusion. A cosine of 0.71 and a BM25 score of 14.2 are on different scales and cannot be
    added, but ranks can: each list gives a chunk weight / (k + its rank), and the two are summed. A chunk
    that both searches rank well beats one that only one of them ranks first."""
    by_id: dict[str, Hit] = {}
    for hits, weight, side in ((dense, dense_weight, "dense"), (sparse, sparse_weight, "sparse")):
        for rank, h in enumerate(hits, 1):
            kept = by_id.setdefault(h.chunk_id, h)
            setattr(kept, side, getattr(h, side))  # the same chunk found by both sides keeps both scores
            kept.fused += weight / (k + rank)
    return sorted(by_id.values(), key=lambda h: -h.fused)


def render(contexts: list[dict[str, Any]], label: str = "") -> str:
    """The contexts as the text block that goes into the model's prompt. Each source gets a number the model
    can cite ("[2]", or "[E2]" with label="E", the answer contract's evidence ids), its header line (page, section,
    game, source) and the page path, then the dossier summary if there is one, then the parent section. The model
    reads this and nothing else from retrieval."""
    parts = []
    for i, c in enumerate(contexts, 1):
        summary = f"Summary of the page:\n{c['root']}\n\n" if c["root"] else ""
        parts.append(f"[{label}{i}] {c['header']}\n(page: {c['doc']})\n\n{summary}{c['text']}")
    return "\n\n---\n\n".join(parts)


class Retriever:
    def __init__(self, cfg: Config, store: Store, embedder: E.Embedder | None, reranker: R.Reranker,
                 analyser: Q.Analyser | None = None):
        self.cfg, self.store, self.embedder, self.reranker = cfg, store, embedder, reranker
        self.analyse = analyser or Q.Analyser(synonyms=cfg.synonyms, expand=cfg.sparse.expansion.enabled)

    @classmethod
    def from_config(cls, cfg: Config | None = None) -> "Retriever":
        cfg = cfg or load_config()
        store = LanceStore(ROOT / cfg.store.path, cfg.set, ef=cfg.dense.ef)
        built_with = store.manifest.get("embedding_model")
        if cfg.dense.enabled and built_with and built_with != cfg.embedder.model:
            # vectors from two different models are not comparable: a search would return wrong chunks, no error
            raise ValueError(f"index {cfg.store.path} was embedded with {built_with}, but the configured query "
                             f"embedder is {cfg.embedder.model}; use the matching config (configs/retrieval*.yaml)")
        try:
            e = cfg.embedder
            emb = E.make(e.name, ROOT / e.path, e.url, e.model, e.key_env, e.batch)
        except OSError as e:  # no question vectors on this machine yet: keyword search still works
            log.warning("no embedder (%s); dense search is off", e)
            emb = None
        rr = R.make(cfg.rerank.name, cfg.rerank.weights, cfg.rerank.keep, cfg.rerank.max_per_doc, cfg.rerank.diversity)
        tables = MERGED / "structured"  # the names and nicknames of every Pokémon, move, item, place and person
        entities = Q.Entities(tables) if (tables / "entities.csv").exists() else None
        return cls(cfg, store, emb, rr, Q.Analyser(entities, cfg.synonyms, cfg.sparse.expansion.enabled))

    def search(self, question: str, filters: dict | None = None, rerank: bool = True,
               sides: tuple[str, ...] = ("dense", "sparse"), exact: bool = False, expand: bool | None = None) -> Result:
        """`filters` such as {"games": ["emerald"]} are hard limits. `rerank=False` skips the reranker and
        `expand=False` the added search terms, for this call. `sides` and `exact` exist for benchmarks: one
        side alone, or exact dense search."""
        c, res = self.cfg, Result([], [])
        q = res.query = self.analyse(question, expand)  # read the question once; every later stage uses this
        clock = time.perf_counter()

        def lap(stage: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            res.timings[stage] = round((now - clock) * 1000, 2)
            clock = now

        # Each side is allowed to fail on its own. A search that returns keyword results only is better than
        # an error page; `degraded` tells the caller which side was lost.
        dense: list[Hit] = []
        if "dense" in sides and c.dense.enabled:
            try:
                if self.embedder is None:
                    raise RuntimeError("no embedder configured")
                vector = self.embedder.embed([c.dense.instruction + question])[0]
                lap("embed")
                dense = self.store.dense(vector, c.dense.top_k, filters, exact=exact or c.dense.index == "none")
            except Exception as e:  # noqa: BLE001 - any failure of this side means "go on without it"
                if isinstance(self.embedder, E.PrecomputedEmbedder) and isinstance(e, KeyError):
                    # rule 8 / F21: a store-only run must search exactly as the box would; a missing vector is an
                    # error to fix (one more Colab pass), never a quiet keyword-only answer
                    raise LookupError(f"no precomputed vector for {question[:80]!r}: embed it first") from e
                res.degraded.append(f"dense: {type(e).__name__}: {e}")
            lap("dense")
        sparse: list[Hit] = []
        if "sparse" in sides and c.sparse.enabled:
            try:
                sparse = self.store.sparse(q.terms, c.sparse.top_k, filters, added=q.added, weight=c.sparse.expansion.weight)
            except Exception as e:  # noqa: BLE001
                res.degraded.append(f"sparse: {type(e).__name__}: {e}")
            lap("sparse")
        if len(res.degraded) == 2:
            raise RuntimeError("both searches failed: " + "; ".join(res.degraded))

        res.stages = {"dense": list(dense), "sparse": list(sparse)}
        hits = R.dedupe(rrf(dense, sparse, c.fusion.k, c.fusion.dense_weight, c.fusion.sparse_weight))[:c.fusion.keep]
        res.stages["fused"] = list(hits)
        lap("fusion")
        res.hits = (self.reranker if rerank else R.NoReranker()).rerank(q, hits)[:c.rerank.keep]
        lap("rerank")
        res.contexts = self.contexts(res.hits)
        lap("parents")
        log.debug("search %r: %d hits, %s%s", question[:60], len(res.hits), res.timings, f" DEGRADED {res.degraded}" if res.degraded else "")
        return res

    def contexts(self, hits: list[Hit]) -> list[dict[str, Any]]:
        """What the model reads: for each hit its parent section, a larger piece of the page than the chunk
        that matched (docs/chunking.md). A chunk with no parent is read with the chunks before and after it.
        (Keeping only neighbours under the same heading was measured on 2026-11-13: 7.7% fewer tokens, one
        quote lost; under the 10% bar set beforehand, so not adopted.)
        A dossier's summary block ("At a glance") is added once per page, so a deep section says what it is about."""
        c = self.cfg.context
        sections = self.store.sections(list({s for h in hits for s in (h.chunk["section_id"], h.chunk["root_id"]) if s}))
        near = [f"{h.chunk['doc']}#{h.chunk['seq'] + d}" for h in hits if not h.chunk["section_id"] for d in (-1, 1)]
        neighbours = self.store.chunks(near)
        out, seen, rooted, total = [], set(), set(), 0
        for h in hits:
            ch = h.chunk
            if ch["section_id"]:
                key, parent = ch["section_id"], sections.get(ch["section_id"])
                text, tokens = (parent["text"], parent["tokens"]) if parent else (ch["text"], ch["tokens"])
            else:
                key = ch["chunk_id"]
                run = [x for x in (neighbours.get(f"{ch['doc']}#{ch['seq'] - 1}"), ch, neighbours.get(f"{ch['doc']}#{ch['seq'] + 1}")) if x]
                text, tokens = "\n\n".join(x["text"] for x in run), sum(x["tokens"] for x in run)
            if key in seen:
                continue
            root = sections.get(ch["root_id"]) if ch["root_id"] and ch["doc"] not in rooted else None
            tokens += root["tokens"] if root else 0
            if out and (len(out) >= c.max_parents or total + tokens > c.max_tokens):
                break  # the first parent is always kept, even when it alone is over the budget
            seen.add(key)
            rooted.add(ch["doc"])
            total += tokens
            out.append({"doc": ch["doc"], "header": ch["header"], "section_id": ch["section_id"], "chunk_id": ch["chunk_id"],
                        "root": root["text"] if root else None, "text": text, "tokens": tokens, "score": h.score})
        return out

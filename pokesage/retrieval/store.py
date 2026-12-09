"""The database behind retrieval: one interface (Store), one implementation (LanceStore).

Everything that knows about LanceDB is in this file and build.py. The retriever only sees `Store`, so moving
to another database (Qdrant, pgvector, ...) means writing one new class with these three methods.

How the index on disk is found: data/index/lancedb/<set>.manifest.json names the table to use (build.py
writes it last, after the new table passed its checks). Opening the manifest, not a fixed table name, is what
lets a rebuild happen next to the live index and switch over in one step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pokesage.kb import games as G

# Columns returned for a hit: everything but the vector (4 KB per row that nobody reads after the search).
CHUNK_COLUMNS = ["chunk_id", "doc", "seq", "header", "text", "tokens", "section_id", "root_id", "hash", "doc_type",
                 "source", "use", "format", "entity", "rank", "games", "gens"]
LIST_COLUMNS = {"games", "gens"}  # columns that hold a list of values per chunk


@dataclass
class Hit:
    """One retrieved chunk, with the score every stage gave it, so a result can be explained afterwards."""
    chunk: dict[str, Any]                 # the chunk's row (CHUNK_COLUMNS)
    dense: float | None = None            # cosine similarity to the question, if the dense search found it
    sparse: float | None = None           # BM25 score, if the keyword search found it
    fused: float = 0.0                    # after fusion (retriever.py)
    rules: dict[str, float] = field(default_factory=dict)  # each reranker rule's boost
    score: float = 0.0                    # the final score the hits are ordered by

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]


class Store(Protocol):
    """What the retriever needs from a database."""

    def dense(self, vector: list[float], k: int, filters: dict | None = None, exact: bool = False) -> list[Hit]: ...
    def sparse(self, tokens: list[str], k: int, filters: dict | None = None, added: list[str] | None = None,
               weight: float = 0.3) -> list[Hit]: ...
    def chunks(self, chunk_ids: list[str]) -> dict[str, dict]: ...
    def sections(self, section_ids: list[str]) -> dict[str, dict]: ...


def _quote(v: Any) -> str:
    return "'" + str(v).replace("'", "''") + "'"  # SQL string literal; '' is an escaped quote


def where(filters: dict | None) -> str | None:
    """{"games": ["emerald"], "doc_type": ["location"], "exclude_games": [...]} -> a SQL condition; all must match.
    A chunk tagged with all games matches any game filter: a page about "Potion" applies to Emerald too."""
    parts = []
    for col, values in (filters or {}).items():
        values = [values] if isinstance(values, str) else list(values)
        if col == "exclude_games":  # abstention slice: drop chunks about held-out games ("all" chunks stay)
            parts.append(f"NOT array_has_any(games, [{', '.join(map(_quote, values))}])")
        elif col in LIST_COLUMNS:
            values = values + [G.ALL]
            parts.append(f"array_has_any({col}, [{', '.join(map(_quote, values))}])")
        else:
            parts.append(f"{col} IN ({', '.join(map(_quote, values))})")
    return " AND ".join(parts) or None


class LanceStore:
    """LanceDB, used as a library inside this process: there is no database server to run. The data is a
    folder of columnar files that the operating system maps into memory as they are read."""

    def __init__(self, path: Path, name: str, ef: int = 100, manifest: dict | None = None):
        import lancedb  # imported here so the rest of the package loads without the dependency

        # `manifest` is passed only by build.py, to check a new table before the manifest file points at it.
        self.manifest = manifest or json.loads((Path(path) / f"{name}.manifest.json").read_text())
        db = lancedb.connect(str(path))
        self.table = db.open_table(self.manifest["chunks_table"])
        self.section_table = db.open_table(self.manifest["sections_table"])
        self.ef = ef

    def dense(self, vector: list[float], k: int, filters: dict | None = None, exact: bool = False) -> list[Hit]:
        q = self.table.search(vector, vector_column_name="vector").distance_type("cosine").limit(k).select(CHUNK_COLUMNS + ["_distance"])
        # exact: compare with every vector (slow, perfect). Otherwise walk the HNSW graph; `ef` is how many
        # candidates the walk keeps in hand: larger finds more of the true neighbours and takes longer.
        q = q.bypass_vector_index() if exact else q.ef(max(self.ef, k))
        if cond := where(filters):
            q = q.where(cond, prefilter=True)  # filter first, then search: never fewer than k for a narrow filter
        # LanceDB returns cosine *distance* (0 = same direction); similarity is 1 - distance.
        return [Hit(chunk={c: r[c] for c in CHUNK_COLUMNS}, dense=1.0 - r["_distance"]) for r in q.to_list()]

    def sparse(self, tokens: list[str], k: int, filters: dict | None = None, added: list[str] | None = None,
               weight: float = 0.3) -> list[Hit]:
        """`tokens` are the question's own words. `added` are expansion terms (query.py): they count for
        `weight` of a normal word, so they can lift a chunk that is already a candidate but cannot outvote
        the words the user actually typed."""
        if not tokens:
            return []
        from lancedb.query import BooleanQuery, MatchQuery, Occur

        # The index holds our tokens joined by spaces; the query is the same thing. Any shared token counts (OR).
        query = MatchQuery(" ".join(tokens), "search_text")
        if added and weight > 0:  # SHOULD = "counts if present": own words OR added words, the latter scaled down
            query = BooleanQuery([(Occur.SHOULD, query), (Occur.SHOULD, MatchQuery(" ".join(added), "search_text", boost=weight))])
        q = self.table.search(query, query_type="fts").limit(k).select(CHUNK_COLUMNS + ["_score"])
        if cond := where(filters):
            q = q.where(cond, prefilter=True)
        return [Hit(chunk={c: r[c] for c in CHUNK_COLUMNS}, sparse=r["_score"]) for r in q.to_list()]

    def chunks(self, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        rows = self.table.search().where(f"chunk_id IN ({', '.join(map(_quote, chunk_ids))})").select(CHUNK_COLUMNS).limit(len(chunk_ids)).to_list()
        return {r["chunk_id"]: r for r in rows}

    def sections(self, section_ids: list[str]) -> dict[str, dict]:
        if not section_ids:
            return {}
        rows = self.section_table.search().where(f"section_id IN ({', '.join(map(_quote, section_ids))})").limit(len(section_ids)).to_list()
        return {r["section_id"]: r for r in rows}

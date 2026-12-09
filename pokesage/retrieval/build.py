"""Build the retrieval index: chunks.jsonl + embeddings.npy -> a LanceDB table with its indexes.

    .venv/bin/python -m pokesage.retrieval.build              # the set named in configs/retrieval.yaml
    .venv/bin/python -m pokesage.retrieval.build --set t250
    .venv/bin/python -m pokesage.retrieval.build --config configs/retrieval.yaml --vectors data/index/pplx
                                                  # chunks of the set, vectors of another model (ME, 2026-11-13)

A build never touches the index in use. It writes a new table with a timestamp in its name, checks it, and
only then rewrites <set>.manifest.json to point at it. If anything fails on the way, the manifest still names
the previous table and searches go on as before. (At scale this is called a blue/green deployment.)

The manifest also records what the index was made from: the chunk file's checksum, the embedding model, the
tokenizer version and the index settings. A search with a different model or tokenizer gives wrong results
without any error, so these are the facts to compare before trusting an index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import FTS, Bitmap, BTree, HnswFlat, LabelList

from pokesage.ingest.common import setup_logging
from pokesage.kb import chunks as C
from pokesage.kb import games as G
from pokesage.process.common import log
from pokesage.retrieval import bench
from pokesage.retrieval.retriever import ROOT, Config, load_config
from pokesage.retrieval.sparse import TOKENIZER_VERSION, tokenize
from pokesage.retrieval.store import LanceStore

BLOCK = 4096  # rows written at a time: 4096 vectors as float32 are 16 MB, so memory stays flat
DIM = 1024

CHUNK_SCHEMA = pa.schema([
    ("chunk_id", pa.string()), ("doc", pa.string()), ("seq", pa.int32()), ("header", pa.string()), ("text", pa.string()),
    ("tokens", pa.int32()), ("section_id", pa.string()), ("root_id", pa.string()), ("hash", pa.string()),
    ("doc_type", pa.string()), ("source", pa.string()), ("use", pa.string()), ("format", pa.string()),
    ("entity", pa.string()), ("rank", pa.int32()), ("games", pa.list_(pa.string())), ("gens", pa.list_(pa.string())),
    ("search_text", pa.string()),                       # our tokens joined by spaces: what BM25 indexes
    ("vector", pa.list_(pa.float32(), DIM)),            # a fixed-size list is how LanceDB recognises a vector column
])
SECTION_SCHEMA = pa.schema([("section_id", pa.string()), ("doc", pa.string()), ("text", pa.string()), ("tokens", pa.int32())])


def build(cfg: Config, set_name: str, folder: Path | None = None, db_path: Path | None = None,
          vectors_dir: Path | None = None) -> dict:
    """`folder` (the chunk set's files) and `db_path` default to the real locations; tests pass temporary ones.
    `vectors_dir` holds embeddings.npy, chunk_ids.txt and embed_meta.json when they come from another embedding
    run than the one stored with the chunks (e.g. data/index/pplx); default: the set's own folder."""
    folder = folder or (C.OUT / set_name if set_name != "base" else C.OUT)
    vdir = vectors_dir or (ROOT / cfg.dense.vectors if cfg.dense.vectors else folder)
    meta = json.loads((vdir / "embed_meta.json").read_text())
    if meta.get("dim", DIM) != DIM:
        raise SystemExit(f"{vdir}: vectors have {meta['dim']} dimensions, the table holds {DIM}")
    sha = hashlib.sha256((folder / "chunks.jsonl").read_bytes()).hexdigest()
    if meta["chunks_sha256"] != sha:
        raise SystemExit(f"{folder}/embeddings.npy was made from a different chunks.jsonl; embed again or restore the chunks")
    vectors = np.load(vdir / "embeddings.npy", mmap_mode="r")  # stays on disk; blocks are read as needed
    ids = (vdir / "chunk_ids.txt").read_text().split("\n")

    db_path = db_path or ROOT / cfg.store.path
    db = lancedb.connect(str(db_path))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    chunks_name, sections_name = f"chunks_{set_name}_{stamp}", f"sections_{set_name}_{stamp}"
    t0 = time.time()

    # ---- chunks: one row per chunk, its metadata, its tokens for BM25 and its vector
    table = db.create_table(chunks_name, schema=CHUNK_SCHEMA)
    batch: list[dict] = []
    n = 0

    def flush() -> None:
        nonlocal n
        start = n - len(batch)
        for row, vec in zip(batch, np.asarray(vectors[start:n], dtype=np.float32)):  # float16 on disk -> float32
            row["vector"] = vec
        table.add(pa.Table.from_pylist(batch, schema=CHUNK_SCHEMA))
        batch.clear()

    with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["chunk_id"] != ids[n]:  # row n of the vector file must be this chunk
                raise SystemExit(f"row {n}: vector file has {ids[n]}, chunks.jsonl has {r['chunk_id']}")
            # What BM25 indexes: the chunk's words, plus one made-up word per generation and game it is tagged
            # with (gen3, game_emerald). A question about Emerald adds those words (query.py), so a chunk tagged
            # for Emerald is found even when its text says "Hoenn" and never "Emerald".
            tags = [f"gen{g}" for g in r["gens"] if g.isdigit()] + [f"game_{g}" for g in r["games"] if g not in (G.ALL, G.UNKNOWN)]
            batch.append({k: r.get(k) for k in CHUNK_SCHEMA.names if k not in ("search_text", "vector")}
                         | {"search_text": " ".join(tokenize(r["header"] + "\n" + r["text"]) + tags)})
            n += 1
            if len(batch) == BLOCK:
                flush()
    if batch:
        flush()
    if n != vectors.shape[0]:
        raise SystemExit(f"{n} chunks but {vectors.shape[0]} vectors")

    # ---- sections: the parent texts the model reads for a hit (docs/chunking.md)
    sections = db.create_table(sections_name, schema=SECTION_SCHEMA)
    rows = [json.loads(l) for l in (folder / "sections.jsonl").open(encoding="utf-8")]
    for i in range(0, len(rows), BLOCK * 4):
        sections.add(pa.Table.from_pylist([{k: r[k] for k in SECTION_SCHEMA.names} for r in rows[i:i + BLOCK * 4]], schema=SECTION_SCHEMA))
    log.info("%s: %d chunks and %d sections written in %.0fs", set_name, n, len(rows), time.time() - t0)

    # ---- indexes
    d = cfg.dense
    if d.index == "hnsw":
        # HNSW: every vector is linked to its `m` nearest neighbours in a layered graph; a search walks the
        # links toward the question instead of comparing with all vectors. FLAT = full vectors are kept (no
        # compression). One partition = one graph over the whole table, which is plain HNSW.
        table.create_index("vector", config=HnswFlat(
            distance_type="cosine", num_partitions=1, m=d.m, ef_construction=d.ef_construction))
    # BM25. The text is already tokenized by sparse.py, so LanceDB is told to split on spaces and change
    # nothing. with_position=False: word positions are only needed for exact-phrase search, which is not used.
    table.create_index("search_text", config=FTS(
        base_tokenizer="whitespace", lower_case=False, stem=False, remove_stop_words=False, ascii_folding=False,
        with_position=False, max_token_length=None))
    # Scalar indexes make filters fast: without them every filtered search reads the whole column.
    for col, kind in (("games", LabelList()), ("gens", LabelList()),        # list columns: "contains any of"
                      ("doc_type", Bitmap()), ("source", Bitmap()), ("use", Bitmap()),  # few distinct values
                      ("chunk_id", BTree())):                                 # unique values: lookups by id
        table.create_index(col, config=kind)
    sections.create_index("section_id", config=BTree())
    log.info("%s: indexes built (%.0fs in total)", set_name, time.time() - t0)

    # ---- verify the new table before anything points at it
    manifest = {
        "set": set_name, "chunks_table": chunks_name, "sections_table": sections_name, "rows": n, "sections": len(rows),
        "chunks_sha256": sha, "embedding_model": meta["model"], "dim": DIM, "tokenizer_version": TOKENIZER_VERSION,
        "dense_index": {"type": d.index, "metric": "cosine", "m": d.m, "ef_construction": d.ef_construction},
        "sparse_index": {"type": "bm25", "k1": 1.2, "b": 0.75, "tokenizer": "pokesage.retrieval.sparse (whitespace in LanceDB)"},
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "lancedb": lancedb.__version__,
    }
    store = LanceStore(db_path, set_name, ef=d.ef, manifest=manifest)
    if table.count_rows() != n:
        raise SystemExit(f"table has {table.count_rows()} rows, expected {n}; the old index stays in use")
    check = bench.self_check(store, folder, exact=d.index == "none", vectors_dir=vdir)
    if check["dense_top1"] < 0.99 or check["sparse_top5"] < 0.95:
        raise SystemExit(f"self-check failed {check}; the old index stays in use")
    manifest["self_check"] = check

    # ---- switch: write the manifest to a temporary file, then rename it. A rename is atomic: a reader sees
    # the old manifest or the new one, never half a file.
    path = db_path / f"{set_name}.manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, path)
    # Keep the previous version for a rollback; drop anything older.
    keep = {chunks_name, sections_name} | ({previous["chunks_table"], previous["sections_table"]} if previous else set())
    for name in db.list_tables(limit=1000).tables:
        if name.startswith((f"chunks_{set_name}_", f"sections_{set_name}_")) and name not in keep:
            db.drop_table(name)
    log.info("%s: live index is now %s (self-check %s)", set_name, chunks_name, check)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the LanceDB retrieval index for one chunk set.")
    ap.add_argument("--set", choices=["base", "t250", "t600"], help="default: `set` in configs/retrieval.yaml")
    ap.add_argument("--config", type=Path, help="default: configs/retrieval.yaml (its store.path is where the index goes)")
    ap.add_argument("--vectors", type=Path, help="folder with embeddings.npy, chunk_ids.txt, embed_meta.json "
                                                 "(default: the chunk set's own folder)")
    args = ap.parse_args()
    setup_logging()
    config = load_config(args.config)
    build(config, args.set or config.set, vectors_dir=args.vectors)

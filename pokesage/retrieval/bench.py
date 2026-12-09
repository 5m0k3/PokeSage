"""Measurements of the index and of retrieval quality. No model is run here.

    .venv/bin/python -m pokesage.retrieval.bench index              # is the index healthy and accurate?
    .venv/bin/python -m pokesage.retrieval.bench eval               # does retrieval find the answers?
    .venv/bin/python -m pokesage.retrieval.bench eval --no-rerank   # ... with the reranker off only
    .venv/bin/python -m pokesage.retrieval.bench eval --split confirm --save temp_files/review/bench
                                                                    # on the questions kept out of tuning

`index` asks two things of the vector index:
  self-check   does a chunk find itself? (rows, vectors and text line up)
  ANN recall   how many of the true nearest chunks does the approximate (HNSW) index return, compared with
               an exact scan of every vector, and how much faster is it? An approximate index trades a little
               recall for speed; this is the number that says how much.

`eval` uses questions whose answer came with a quote from its source page (Dataset A train and the eval dev
split; the test split is never read). The chunk that holds the quote is the right answer, so retrieval can be
scored without any model judging it.

Guarding against overfitting (docs/indexing.md, "Overfitting"). The questions were written by one model from
the page they are scored on, so they copy its words more than a user would. Three guards:
  --split      `tune` is the sample the settings were chosen on (928 train questions with seed 0); `confirm`
               is every other train question with a quote. A setting is confirmed once, never tuned, on it.
  low_copy_*   the same numbers for the questions that share the fewest words with their right chunk, the
               ones most like a real user's. A change must not lose there.
  --save       one line per question, so two runs can be compared question by question (wins and losses).
And two numbers on what else is in the context, which "quote in context" cannot see:
  wrong_game_share    share of context tokens from chunks about other games only, for questions naming a game
  wrong_format_share  the same for Smogon formats
"""

from __future__ import annotations

import argparse
import json
import sys
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from pokesage.ingest.common import setup_logging
from pokesage.kb import chunks as C
from pokesage.retrieval.rerank import format_match, game_match
from pokesage.process.common import MERGED
from pokesage.retrieval.sparse import tokenize
from pokesage.retrieval.store import LanceStore

# The bottom quarter of "share of the question's words found in its right chunk" on the tune set (measured
# 2026-11-13: quartiles 0.46 and 0.71, median 0.60). Fixed here so every run uses the same slice.
LOW_COPY = 0.46

QUESTIONS = {"dev": MERGED.parent / "eval" / "dev.jsonl", "train": MERGED.parent / "synth" / "final" / "train.jsonl"}


# ------------------------------------------------------------------ the index
def _sample(folder: Path, n: int, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """n random chunks: their ids and their vectors (read from the vector file, not from the database).
    `folder` holds embeddings.npy and chunk_ids.txt."""
    ids = (folder / "chunk_ids.txt").read_text().split("\n")
    vectors = np.load(folder / "embeddings.npy", mmap_mode="r")
    rows = sorted(random.Random(seed).sample(range(vectors.shape[0]), min(n, vectors.shape[0])))
    return [ids[i] for i in rows], np.asarray(vectors[rows], dtype=np.float32)


def self_check(store: LanceStore, folder: Path, n: int = 200, exact: bool = False,
               vectors_dir: Path | None = None) -> dict[str, float]:
    """A chunk searched for with its own vector must come back first, and with its own words in the top 5.
    Chunks with the same text as another chunk count as found when either copy comes back."""
    ids, vectors = _sample(vectors_dir or folder, n)
    rows = store.chunks(ids)
    dense = sparse = 0
    for cid, vec in zip(ids, vectors):
        want = rows[cid]["hash"]
        dense += any(h.chunk["hash"] == want for h in store.dense(vec.tolist(), 1, exact=exact))
        words = tokenize(rows[cid]["header"] + "\n" + rows[cid]["text"][:300])
        sparse += any(h.chunk["hash"] == want for h in store.sparse(words, 5))
    return {"dense_top1": round(dense / len(ids), 3), "sparse_top5": round(sparse / len(ids), 3)}


def ann_check(store: LanceStore, folder: Path, n: int = 500, ks: tuple[int, ...] = (10, 50)) -> dict[str, float]:
    """Recall of the HNSW index against exact search, and the latency of both. Chunk vectors stand in for
    question vectors: they exercise the index the same way."""
    _, vectors = _sample(folder, n, seed=1)
    out: dict[str, float] = {}
    for k in ks:
        found, t_ann, t_exact = 0, [], []
        for vec in vectors:
            v = vec.tolist()
            t = time.perf_counter()
            ann = {h.chunk_id for h in store.dense(v, k)}
            t_ann.append(time.perf_counter() - t)
            t = time.perf_counter()
            truth = {h.chunk_id for h in store.dense(v, k, exact=True)}
            t_exact.append(time.perf_counter() - t)
            found += len(ann & truth) / k
        out[f"recall@{k}"] = round(found / len(vectors), 4)
        for name, ts in (("hnsw", t_ann), ("exact", t_exact)):
            out[f"{name}_p50_ms@{k}"] = round(float(np.percentile(ts, 50)) * 1000, 1)
            out[f"{name}_p95_ms@{k}"] = round(float(np.percentile(ts, 95)) * 1000, 1)
    return out


# ------------------------------------------------------------------ retrieval quality
def load_questions(folder: Path, train: int, seed: int = 0, split: str = "tune") -> list[dict]:
    """Questions that carry a quote, each with the ids of the chunks that hold it (`gold`) and the words of those
    chunks (`gold_words`). Train questions: `train` of them sampled with `seed` ("tune"), or all the others
    ("confirm"). Dev questions are the same in both."""
    from pokesage.synth.validate import quoted

    picked: list[dict] = []
    for name, path in QUESTIONS.items():
        if not path.exists():
            continue
        rows = {r["id"]: r | {"from": name} for r in map(json.loads, path.open()) if r.get("evidence") and r.get("doc")}
        rows = list(rows.values())  # train repeats rows per epoch; the dict kept one of each id
        if name == "train":
            sample = random.Random(seed).sample(rows, min(train, len(rows)))
            if split == "confirm":
                taken = {r["id"] for r in sample}
                sample = [r for r in rows if r["id"] not in taken]
            rows = sample
        picked += rows
    docs = {r["doc"] for r in picked}
    by_doc: dict[str, list[dict]] = defaultdict(list)
    with (folder / "chunks.jsonl").open(encoding="utf-8") as f:  # keep only the pages a question points at
        for line in f:
            c = json.loads(line)
            if c["doc"] in docs:
                by_doc[c["doc"]].append(c)
    for r in picked:
        gold = [c for c in by_doc[r["doc"]] if quoted(r["evidence"], c["header"] + "\n" + c["text"])]
        r["gold"] = {c["chunk_id"] for c in gold}
        r["gold_words"] = {w for c in gold for w in tokenize(c["header"] + "\n" + c["text"])}
    return [r for r in picked if r["gold"]]  # the quote must sit inside one chunk to have a right answer


def judge(q: dict, res) -> dict:
    """Everything measured about one question's result."""
    from pokesage.synth.validate import quoted

    rank = next((i for i, h in enumerate(res.hits, 1) if h.chunk_id in q["gold"]), None)
    terms = set(res.query.terms)
    chunk_of = {h.chunk_id: h.chunk for h in res.hits}
    tokens = sum(c["tokens"] for c in res.contexts)

    def off_share(test) -> float:
        # share of context tokens from chunks the test says are off scope (False; None = cannot tell, not counted)
        return sum(c["tokens"] for c in res.contexts if test(chunk_of[c["chunk_id"]]) is False) / tokens if tokens else 0.0

    q_games, q_gens = set(res.query.games), set(res.query.gens)
    return {
        "id": q["id"], "rank": rank,
        # What matters in the end: is the quote inside the text the model would be given?
        "in_context": any(quoted(q["evidence"], (c["root"] or "") + "\n" + c["text"]) for c in res.contexts),
        "doc@10": any(h.chunk["doc"] == q["doc"] for h in res.hits),
        "tokens": tokens, "ms": sum(res.timings.values()),
        "copy": len(terms & q["gold_words"]) / len(terms) if terms else 0.0,
        "wrong_game": off_share(lambda c: game_match(c, q_games, set())) if q_games else None,
        "wrong_format": off_share(lambda c: format_match(c, res.query.formats)) if res.query.formats else None,
    }


def summarise(rows: list[dict]) -> dict[str, float]:
    """The averages over per-question rows from judge()."""
    n = len(rows)
    m: dict[str, float] = {}
    for k in (1, 5, 10):
        m[f"chunk@{k}"] = sum(bool(r["rank"] and r["rank"] <= k) for r in rows) / n   # the chunk with the answer is in the top k
    m["mrr@10"] = sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / n           # 1 for rank 1, 0.5 for rank 2, ...
    m["doc@10"] = sum(r["doc@10"] for r in rows) / n                                  # at least the right page
    m["in_context"] = sum(r["in_context"] for r in rows) / n
    m["context_tokens"] = sum(r["tokens"] for r in rows) / n
    m["ms"] = sum(r["ms"] for r in rows) / n
    low = [r for r in rows if r["copy"] <= LOW_COPY]
    m["low_copy_n"] = len(low)
    if low:
        m["low_copy_chunk@1"] = sum(r["rank"] == 1 for r in low) / len(low)
        m["low_copy_chunk@10"] = sum(r["rank"] is not None for r in low) / len(low)
        m["low_copy_in_context"] = sum(r["in_context"] for r in low) / len(low)
    for key in ("wrong_game", "wrong_format"):
        vals = [r[key] for r in rows if r[key] is not None]
        m[f"{key}_n"] = len(vals)
        if vals:
            m[f"{key}_share"] = sum(vals) / len(vals)
    return {k: round(v, 3) for k, v in m.items()}


def evaluate(retriever, questions: list[dict], sides: tuple[str, ...], rerank: bool, rows: list | None = None) -> dict[str, float]:
    """The averages over `questions`; with `rows`, the per-question results are appended to it too."""
    out = []
    for q in questions:
        res = retriever.search(q["question"], sides=sides, rerank=rerank)
        if res.degraded:
            return {"skipped": 1.0}  # e.g. no vector for this question: this mode cannot be measured yet
        out.append(judge(q, res))
    if rows is not None:
        rows.extend(out)
    return summarise(out)


def main() -> None:
    from pokesage.retrieval.retriever import ROOT, Retriever, load_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["index", "eval"])
    ap.add_argument("--no-rerank", action="store_true", help="eval: only the run with the reranker off")
    ap.add_argument("--train", type=int, default=1000, help="eval: how many Dataset A train questions to sample")
    ap.add_argument("--split", choices=["tune", "confirm"], default="tune", help="eval: the tuning sample or all the other train questions")
    ap.add_argument("--save", type=Path, help="eval: folder for one JSON line per question and run")
    ap.add_argument("--config", type=Path, help="default: configs/retrieval.yaml (e.g. configs/retrieval_qwen.yaml)")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    vdir = ROOT / cfg.dense.vectors if cfg.dense.vectors else None  # chunk vectors of this config's index
    folder = C.OUT / cfg.set if cfg.set != "base" else C.OUT

    if args.command == "index":
        store = LanceStore(ROOT / cfg.store.path, cfg.set, ef=cfg.dense.ef)
        print("manifest:", json.dumps({k: v for k, v in store.manifest.items() if k != "self_check"}))
        print("self-check:", self_check(store, folder, exact=cfg.dense.index == "none", vectors_dir=vdir))
        if cfg.dense.index != "none":
            r = ann_check(store, vdir or folder)
            print("hnsw against exact:", r)
            worst = min(v for k, v in r.items() if k.startswith("recall"))
            print(f"{'ok  ' if worst >= cfg.dense.recall_target else 'FAIL'} recall {worst} against the target {cfg.dense.recall_target}"
                  + ("" if worst >= cfg.dense.recall_target else ": raise dense.ef in configs/retrieval.yaml"))
            if worst < cfg.dense.recall_target:
                sys.exit(1)   # plan 51: R8's 02_prep stops on a bad index instead of printing FAIL and passing
        return

    retriever = Retriever.from_config(cfg)
    questions = load_questions(folder, args.train, split=args.split)
    for name in ("dev", "train"):
        part = [q for q in questions if q["from"] == name]
        print(f"\n{name} ({args.split}): {len(part)} questions with a quote inside one chunk")
        for sides in (("sparse",), ("dense",), ("dense", "sparse")):
            for rerank in ([False] if args.no_rerank else [False, True]):
                rows: list[dict] = []
                r = evaluate(retriever, part, sides, rerank, rows)
                label = f"{'+'.join(sides):13s} rerank {'on ' if rerank else 'off'}"
                print(f"  {label}", "not measured (no question vectors)" if "skipped" in r else r)
                if args.save and rows:
                    args.save.mkdir(parents=True, exist_ok=True)
                    path = args.save / f"{args.split}_{name}_{'+'.join(sides)}_{'rerank' if rerank else 'norerank'}.jsonl"
                    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")


if __name__ == "__main__":
    main()

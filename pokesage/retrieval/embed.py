"""Embed the chunks or the benchmark questions through an embedding API (OpenRouter), resumably.

    .venv/bin/python -m pokesage.retrieval.embed chunks --out data/index/pplx --limit 256   # probe: speed, format
    .venv/bin/python -m pokesage.retrieval.embed chunks --out data/index/pplx               # the whole set
    .venv/bin/python -m pokesage.retrieval.embed questions --out data/index/pplx/queries    # tune + confirm + dev
    .venv/bin/python -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/*.jsonl
        # add the eval questions to the existing query store (misses only), so base and fine-tuned runs share vectors

The model, URL, key and batch size come from the `embedder` section of the config (configs/retrieval.yaml by
default). This replaces the Colab route (docs/embedding.md) for models that are only reachable through an API.

Resumable: each request's vectors go to <out>/parts/<key>.npy, where the key is a hash of the model and that
batch's texts (written to a temp name, then renamed). A re-run skips batches whose part exists, so a probe's
parts count toward the full run, and a changed chunk or model can never reuse a stale part. When every batch is
done, the parts are joined into the files the Colab run wrote: embeddings.npy (float16, unit length),
chunk_ids.txt / text_hashes.txt and embed_meta.json. Every request's tokens and cost go to
runs/<run_id>/ledger.jsonl; the run stops cleanly before passing --budget-usd. A refusal or moderation block
is a PolicyStop: everything stops (CLAUDE.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pokesage.ingest.common import setup_logging
from pokesage.kb import chunks as C
from pokesage.llm import guards
from pokesage.process.common import log
from pokesage.retrieval import embedder as E
from pokesage.retrieval.retriever import ROOT, load_config
from pokesage.tracing import new_run_id


def chunk_texts(folder: Path) -> tuple[list[str], list[str]]:
    """(ids, texts) of a chunk set, in file order. The text is the same input the Qwen run embedded."""
    ids, texts = [], []
    with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["chunk_id"])
            texts.append(r["header"] + "\n" + r["text"])
    return ids, texts


def question_texts(folder: Path, instruction: str, train: int = 1000) -> list[str]:
    """Every question the retrieval benchmark asks (tune and confirm splits; dev is in both), with the
    instruction, de-duplicated, in a stable order."""
    from pokesage.retrieval.bench import load_questions

    seen: dict[str, None] = {}
    for split in ("tune", "confirm"):
        for q in load_questions(folder, train, split=split):
            seen.setdefault(instruction + q["question"], None)
    return list(seen)


class Job:
    """Embeds batches in parallel into content-keyed part files, under a budget."""

    def __init__(self, emb: E.HttpEmbedder, out: Path, budget: float, ledger: Path, workers: int = 4):
        self.emb, self.budget, self.workers, self.ledger = emb, budget, workers, ledger
        self.parts = out / "parts"
        self.parts.mkdir(parents=True, exist_ok=True)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        self.spent = 0.0
        self.lock = threading.Lock()
        self.stop: str | None = None

    def key(self, texts: list[str]) -> str:
        return hashlib.sha256(json.dumps([self.emb.model, texts]).encode("utf-8")).hexdigest()[:20]

    def one(self, texts: list[str]) -> None:
        path = self.parts / f"{self.key(texts)}.npy"
        if path.exists() or self.stop:
            return
        with self.lock:
            if self.spent >= self.budget:
                self.stop = f"budget ${self.budget:.2f} reached (spent ${self.spent:.4f}); raise --budget-usd to continue"
                return
        try:
            vecs, used = self.emb.embed_batch(texts)
        except (guards.PolicyStop, guards.LimitReached) as e:
            self.stop = f"{type(e).__name__}: {e}"
            raise
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, vecs.astype(np.float16))
        os.replace(tmp, path)
        with self.lock:
            self.spent += used["cost_usd"]
            with self.ledger.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "provider": "openrouter",
                                    "model": self.emb.model, "cost_usd": used["cost_usd"], "tokens": used["tokens"],
                                    "texts": len(texts)}) + "\n")

    def run(self, texts: list[str], batch: int) -> np.ndarray:
        """Every text's unit vector, in order. Raises SystemExit if stopped by the budget before the end."""
        batches = [texts[s:s + batch] for s in range(0, len(texts), batch)]
        todo = [b for b in batches if not (self.parts / f"{self.key(b)}.npy").exists()]
        log.info("%d batches, %d to do, %d workers", len(batches), len(todo), self.workers)
        t0 = time.time()
        with ThreadPoolExecutor(self.workers) as pool:
            for done, fut in enumerate([pool.submit(self.one, b) for b in todo], 1):
                fut.result()  # re-raises a PolicyStop or LimitReached
                if done % 50 == 0:
                    rate = done / (time.time() - t0)
                    log.info("%d/%d batches, %.2f batches/s, $%.4f, about %.0f min left", done, len(todo), rate,
                             self.spent, (len(todo) - done) / rate / 60)
        if self.stop:
            raise SystemExit(self.stop)
        return np.concatenate([np.load(self.parts / f"{self.key(b)}.npy") for b in batches])


def finish(out: Path, vectors: np.ndarray, keys: list[str], key_file: str, meta: dict) -> None:
    """Write the files the build and PrecomputedEmbedder read; the vectors go to a temp name, then renamed."""
    tmp = out / "embeddings.tmp.npy"
    np.save(tmp, vectors.astype(np.float16))
    os.replace(tmp, out / "embeddings.npy")
    (out / key_file).write_text("\n".join(keys) + "\n")
    (out / "embed_meta.json").write_text(json.dumps(meta | {"dim": int(vectors.shape[1]), "rows": len(keys),
                                                            "dtype": "float16", "normalized": True}, indent=1))


def append_store(folder: Path, hashes: list[str], vectors: np.ndarray) -> int:
    """Add vectors for hashes not yet in the query store (embeddings.npy + text_hashes.txt); returns how many."""
    have = (folder / "text_hashes.txt").read_text().split()
    old = np.load(folder / "embeddings.npy")
    if len(old) != len(have):  # a misaligned store would silently give every later question the wrong vector
        raise ValueError(f"store {folder} is inconsistent: {len(old)} vectors but {len(have)} hashes")
    if len(hashes) != len(vectors):
        raise ValueError(f"{len(hashes)} hashes but {len(vectors)} vectors")
    seen = set(have)
    keep = [i for i, h in enumerate(hashes) if not (h in seen or seen.add(h))]  # also drops duplicates in the input
    if not keep:
        return 0
    # both tmp files first, then the two renames back to back: that narrows the window to one rename, and a crash
    # inside it (vectors ahead of hashes) is caught on the next run by the length check above
    t_vec, t_hash = folder / "embeddings.tmp.npy", folder / "text_hashes.tmp.txt"
    np.save(t_vec, np.concatenate([old, np.asarray(vectors)[keep].astype(np.float16)]))
    t_hash.write_text("\n".join(have + [hashes[i] for i in keep]) + "\n")
    os.replace(t_vec, folder / "embeddings.npy")
    os.replace(t_hash, folder / "text_hashes.txt")
    return len(keep)


def preembed(cfg, files: list[Path]) -> int:
    """Embed every eval question (instruction + question, as retriever.py looks it up) that the store lacks."""
    e = cfg.embedder
    folder = ROOT / e.path
    texts = {}
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.strip() and (q := json.loads(line).get("question")):  # synth files hold question-less "missing" rows
                t = cfg.dense.instruction + q
                texts[E.text_hash(t)] = t
    have = set((folder / "text_hashes.txt").read_text().split())
    miss = {h: t for h, t in texts.items() if h not in have}
    if not miss:
        return 0
    vecs = E.HttpEmbedder(e.url, e.model, timeout=60.0, key_env=e.key_env, batch=e.batch,
                         max_retries=5).embed(list(miss.values()))
    return append_store(folder, list(miss), np.array(vecs, dtype=np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["chunks", "questions", "preembed"])
    ap.add_argument("files", nargs="*", type=Path, help="preembed: eval jsonl files (rows with a `question`)")
    ap.add_argument("--out", type=Path, help="chunks/questions: where to write")
    ap.add_argument("--config", type=Path, help="default: configs/retrieval.yaml")
    ap.add_argument("--limit", type=int, help="chunks: embed only the first N (a probe); nothing is joined")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget-usd", type=float, default=1.0)
    args = ap.parse_intermixed_args()   # lets `preembed --config X a.jsonl b.jsonl` work: plain parse_args eats `files` empty
    setup_logging()
    cfg = load_config(args.config)
    if args.what == "preembed":
        print(f"added {preembed(cfg, args.files)} vectors to {cfg.embedder.path}")
        return
    if not args.out:
        ap.error("--out is required for chunks and questions")
    e = cfg.embedder
    if e.name not in ("http", "openrouter"):
        raise SystemExit(f"embedder {e.name} does not call an API; set embedder.name: openrouter")
    emb = E.HttpEmbedder(e.url or E.OPENROUTER, e.model, timeout=60.0, key_env=e.key_env, batch=e.batch, max_retries=5)
    folder = C.OUT / cfg.set if cfg.set != "base" else C.OUT
    run_id = new_run_id(f"embed-{args.what}")
    out = ROOT / args.out
    job = Job(emb, out, args.budget_usd, ROOT / "runs" / run_id / "ledger.jsonl", args.workers)
    t0 = time.time()
    meta = {"model": e.model, "via": e.url or E.OPENROUTER, "run_id": run_id,
            "tokens_this_run": 0, "cost_usd_this_run": 0.0}  # filled below; earlier runs' spend is in their ledgers

    if args.what == "chunks":
        ids, texts = chunk_texts(folder)
        if args.limit:
            ids, texts = ids[:args.limit], texts[:args.limit]
        vec = job.run(texts, e.batch)
        secs = time.time() - t0
        print(json.dumps({"texts": len(texts), "seconds": round(secs, 1), "tokens": emb.usage["tokens"],
                          "cost_usd": round(emb.usage["cost_usd"], 6), "requests": emb.usage["requests"],
                          "dim": int(vec.shape[1]), "norm_min": float(np.linalg.norm(vec.astype(np.float32), axis=1).min()),
                          "run_id": run_id}))
        if args.limit:
            return  # a probe: its parts stay and count toward the full run
        meta |= {"input": "header + newline + text, no instruction",
                 "chunks_sha256": hashlib.sha256((folder / "chunks.jsonl").read_bytes()).hexdigest()}
        keys, key_file = ids, "chunk_ids.txt"
        (out / "text_hashes.txt").write_text("\n".join(E.text_hash(t) for t in texts) + "\n")
    else:
        texts = question_texts(folder, cfg.dense.instruction)
        vec = job.run(texts, e.batch)
        meta |= {"input": "instruction + question", "instruction": cfg.dense.instruction}
        keys, key_file = [E.text_hash(t) for t in texts], "text_hashes.txt"
    meta |= {"tokens_this_run": emb.usage["tokens"], "cost_usd_this_run": round(emb.usage["cost_usd"], 6),
             "finished": datetime.now().isoformat(timespec="seconds")}
    finish(out, vec, keys, key_file, meta)
    log.info("wrote %s (%d rows) in %.0fs", args.out, len(keys), time.time() - t0)


if __name__ == "__main__":
    main()

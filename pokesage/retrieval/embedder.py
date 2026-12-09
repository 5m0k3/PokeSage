"""Question -> vector. One interface (Embedder), three implementations.

A question has to be embedded with the same model as the chunks, or the two vectors are not comparable. Where
that model runs is a deployment choice, so it sits behind this interface:

    PrecomputedEmbedder   vectors made ahead of time for a known list of questions (the Qwen benchmark on the
                          Mac, where no model is run)
    HttpEmbedder          any server with the OpenAI-style /v1/embeddings route: llama-server, vLLM, TEI, or an
                          API such as OpenRouter (with a key, batching, retries); this is the one a deployed system uses
    CachedEmbedder        precomputed vectors first, the HTTP embedder for anything new ("openrouter" in the config):
                          benchmarks re-run for free, new questions from the agents still get a vector

Every vector returned is unit length: pplx-embed returns unnormalised vectors, and cosine search plus the
self-check assume unit length.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

OPENROUTER = "https://openrouter.ai/api"


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One unit-length vector per text. The text already carries the query instruction."""
        ...


def text_hash(text: str) -> str:
    """The same hash the embedding run stores next to each vector (text_hashes.txt)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def unit(vectors):
    """Rows scaled to length 1 (numpy array in, float32 array out)."""
    import numpy as np

    v = np.asarray(vectors, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class PrecomputedEmbedder:
    """Looks a question up in <folder>/embeddings.npy by the hash of its text (<folder>/text_hashes.txt).
    A question that was not embedded ahead of time raises KeyError; the retriever then answers from BM25 alone."""

    def __init__(self, folder: Path):
        import numpy as np

        self.vectors = np.load(Path(folder) / "embeddings.npy", mmap_mode="r")  # read rows from disk on demand
        self.row = {h: i for i, h in enumerate((Path(folder) / "text_hashes.txt").read_text().split())}

    def embed(self, texts: list[str]) -> list[list[float]]:
        return unit([self.vectors[self.row[text_hash(t)]] for t in texts]).tolist()


class HttpEmbedder:
    """POST {input, model} to <url>/v1/embeddings, `batch` texts per request.

    Errors are classified like every model call in the project (pokesage/llm/guards.py): a rate limit or a
    server error is retried with back-off; a spending cap is LimitReached; a 403 or a moderation message is a
    PolicyStop, which writes data/synth/POLICY_STOP.md and is never retried. `usage` adds up tokens and cost."""

    def __init__(self, url: str, model: str = "", timeout: float = 10.0, key_env: list[str] | tuple = (),
                 batch: int = 64, max_retries: int = 3, base_delay: float = 1.0):
        from pokesage.llm.guards import load_env

        self.url, self.model, self.timeout = url.rstrip("/") + "/v1/embeddings", model, timeout
        self.batch, self.max_retries, self.base_delay = batch, max_retries, base_delay
        load_env()
        self.key = next((os.environ[k] for k in key_env if os.environ.get(k)), "")
        if key_env and not self.key:
            raise OSError(f"no API key for the embedder: set one of {list(key_env)} in .env")
        self.usage = {"tokens": 0, "cost_usd": 0.0, "requests": 0}
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out += self.embed_batch(texts[i:i + self.batch])[0].tolist()
        return out

    def embed_batch(self, texts: list[str]):
        """One request -> (unit vectors as a float32 array, {tokens, cost_usd} of this request)."""
        from pokesage.llm import guards

        if guards.STOP_FILE.exists():
            raise guards.PolicyStop(f"{guards.STOP_FILE} exists: a policy event is unresolved. Read it, then delete it.")
        body = json.dumps({"input": texts, "model": self.model}).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Title": "PokeSage"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:  # a slow embedder must not hang a search
                    data = json.loads(r.read())
                if data.get("error"):
                    raise guards.classify(200, json.dumps(data["error"]))
                break
            except urllib.error.HTTPError as e:
                err = guards.classify(e.code, e.read().decode("utf-8", "replace"))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                err = RuntimeError(f"embedder: {type(e).__name__}: {e}")
                err.transient = True
            except RuntimeError as e:  # classify() of an in-body error
                err = e
            if isinstance(err, guards.PolicyStop):
                guards.write_stop({"backend": "embeddings", "url": self.url, "model": self.model}, err,
                                  "\n---\n".join(texts))
                raise err
            if not getattr(err, "transient", False) or attempt == self.max_retries:
                raise err
            time.sleep(self.base_delay * 2 ** attempt * (0.5 + random.random()))
        items = sorted(data["data"], key=lambda d: d["index"])
        if len(items) != len(texts):
            raise RuntimeError(f"embedder returned {len(items)} vectors for {len(texts)} texts")
        u = data.get("usage") or {}
        used = {"tokens": u.get("prompt_tokens", 0), "cost_usd": u.get("cost", 0.0) or 0.0}
        with self._lock:
            self.usage["tokens"] += used["tokens"]
            self.usage["cost_usd"] += used["cost_usd"]
            self.usage["requests"] += 1
        return unit([d["embedding"] for d in items]), used


class CachedEmbedder:
    """Precomputed vectors where they exist, the live embedder for the rest. shortcut: new vectors are not added
    to the cache; write them back if repeated agent queries ever cost real money (Phase 7 caching)."""

    def __init__(self, cache: PrecomputedEmbedder | None, live: HttpEmbedder):
        self.cache, self.live = cache, live

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: dict[int, list[float]] = {}
        if self.cache is not None:
            for i, t in enumerate(texts):
                if (row := self.cache.row.get(text_hash(t))) is not None:
                    out[i] = unit([self.cache.vectors[row]])[0].tolist()
        missing = [i for i in range(len(texts)) if i not in out]
        if missing:
            for i, v in zip(missing, self.live.embed([texts[i] for i in missing])):
                out[i] = v
        return [out[i] for i in range(len(texts))]


def make(name: str, path: Path | None = None, url: str = "", model: str = "", key_env: list[str] | tuple = (),
         batch: int = 64) -> Embedder:
    """The embedder named in configs/retrieval.yaml."""
    if name == "precomputed":
        return PrecomputedEmbedder(path)
    if name in ("http", "openrouter"):
        live = HttpEmbedder(url or OPENROUTER, model, timeout=30.0 if name == "openrouter" else 10.0,
                            key_env=key_env, batch=batch)
        cache = PrecomputedEmbedder(path) if path and (Path(path) / "embeddings.npy").exists() else None
        # a bare http embedder (no store) stays bare: same behaviour as before
        return CachedEmbedder(cache, live) if cache or name == "openrouter" else live
    raise ValueError(f"unknown embedder: {name}")

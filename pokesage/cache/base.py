"""The cache hook (roadmap 10.3). Every LLM, tool and retrieval call goes through cached_call, so Phase 7 only adds
backends. With NullCache nothing is cached yet; the keys are fixed now so later backends need no agent changes."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any, Callable, Protocol

from pokesage.tracing import current_span_set


class Cache(Protocol):
    def get(self, key: str) -> Any | None: ...
    def set(self, key: str, value: Any) -> None: ...


class NullCache:
    """Always a miss."""

    def get(self, key: str) -> Any | None:
        return None

    def set(self, key: str, value: Any) -> None:
        pass


def _h(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def llm_key(model: str, prompt_id: str | None, messages: list, params: dict) -> str:
    return "llm:" + _h([model, prompt_id, messages, params])


def tool_key(name: str, args: dict, data_version: str | None) -> str:
    return "tool:" + _h([name, args, data_version])   # args are normalised by sort_keys


def retrieval_key(query: str, filters: dict, index_id: str | None) -> str:
    return "retrieval:" + _h([query, filters, index_id])


def cached_call(cache: Cache, key: str, fn: Callable[[], Any]) -> Any:
    hit = cache.get(key)
    current_span_set(cache="hit" if hit is not None else "miss")
    if hit is not None:
        return hit
    value = fn()
    cache.set(key, value)
    return value


class JsonlCache:
    """A persistent cache in one JSONL file (key, value per line), read once at start. Used for judge verdicts, so
    re-reporting or re-grading the same answer with the same judge costs nothing (roadmap 6.2).
    shortcut: whole file held in memory and appended to; move to SQLite if it passes ~100k entries."""

    def __init__(self, path) -> None:
        from pathlib import Path
        self.path = Path(path)
        self.data: dict[str, Any] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                if line.strip():
                    x = json.loads(line)
                    self.data[x["k"]] = x["v"]

    def get(self, key: str) -> Any | None:
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        line = json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n"
        with self._lock:   # judge threads of a parallel run (`eval run --workers`) share this file
            self.data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # one unbuffered O_APPEND write per line: parallel `eval grade` processes (grade.sh) can't interleave lines
            with self.path.open("ab", buffering=0) as f:
                f.write(line.encode("utf-8"))

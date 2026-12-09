"""R4 Task 5 (plan 37): run the real search once per seed question and keep the sources it returns, so the teacher writes C2
from exactly what NaiveRAG would show (`render(contexts, label="E")` is the same function, byte for byte).

    python -m pokesage.synth.retrieved [N]   # seeds -> data/synth/c/retrieved.jsonl (resumable; N = first N seeds)

Uses configs/retrieval_qwen_precomputed.yaml: the Qwen index with the Colab-made question vectors. A question without a stored
vector raises (never a silent pplx fallback, roadmap rule 8).
"""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from pokesage.retrieval import retriever as R

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "retrieval_qwen_precomputed.yaml"


def default_search() -> Callable[[str], list[dict]]:
    R.CONFIG = CONFIG   # before the shared Retriever is built (same as `eval run --retrieval-config`)
    from pokesage.tools.knowledge import retriever as shared
    return lambda q: shared().search(q).contexts


def dump(seeds: list[dict], out: Path, search: Callable[[str], list[dict]] | None = None, workers: int = 8) -> dict:
    """Append one row per seed not already in `out`: {id, question, doc, contexts, gold_in_sources, rendered_E}."""
    search = search or default_search()
    done = {json.loads(line)["id"] for line in out.open(encoding="utf-8")} if out.exists() else set()
    todo, lock, stats = [s for s in seeds if s["id"] not in done], threading.Lock(), {"written": 0, "gold_in_sources": 0}
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(s: dict) -> None:
        ctx = search(s["question"])   # raises on a missing vector
        gold = s["doc"] in {c["doc"] for c in ctx}
        row = {"id": s["id"], "question": s["question"], "doc": s["doc"], "contexts": ctx, "gold_in_sources": gold,
               "rendered_E": R.render(ctx, label="E") if ctx else "(no sources found)"}
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["written"] += 1
            stats["gold_in_sources"] += gold

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    return {**stats, "skipped": len(seeds) - len(todo)}


if __name__ == "__main__":
    seeds = [json.loads(line) for line in open(ROOT / "data/synth/c/seeds.jsonl", encoding="utf-8")]
    st = dump(seeds[: int(sys.argv[1])] if len(sys.argv) > 1 else seeds, ROOT / "data/synth/c/retrieved.jsonl")
    print(json.dumps({**st, "gold_rate": round(st["gold_in_sources"] / max(st["written"], 1), 3)}))

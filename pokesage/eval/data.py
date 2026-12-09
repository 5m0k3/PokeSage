"""The eval files the harness reads (roadmap 6): the frozen splits, the tool gold, the errata, the abstention slice.

The split files are never edited; gold computed later lives in `gold_tools.jsonl` and fixes in `errata.jsonl`
(both keyed by row id), and every run manifest records the hash of each file it read.
"""

from __future__ import annotations

import json
import random
from functools import cache
from pathlib import Path

from pokesage import settings
from pokesage.kb.duck import ROOT
from pokesage.retrieval.sparse import tokenize

EVAL = ROOT / "data" / "eval"
SLICE = EVAL / "abstention_slice.jsonl"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open(encoding="utf-8")] if path.exists() else []


def rows(split: str) -> list[dict]:
    """A configured split's rows, or (`eval run --dataset FILE`) a non-eval seed file's, checked by `dataset`."""
    if split not in settings.load("eval").splits:
        return dataset(Path(split))
    return _jsonl(ROOT / settings.load("eval").splits[split])


@cache
def eval_ids() -> frozenset[str]:
    """Every row id in a configured eval split (v2 and v3). R4 found 88 of the 4,000 C2 seeds were v2 dev/test ids
    (Dataset A train rows that the v2 eval also holds): any Dataset C path must drop these."""
    return frozenset(r["id"] for f in settings.load("eval").splits.values() for r in _jsonl(ROOT / f))


@cache
def v3_pages() -> frozenset[str]:
    f = EVAL / "v3" / "pages.txt"
    return frozenset(f.read_text(encoding="utf-8").split()) if f.exists() else frozenset()


def dataset(path: Path) -> list[dict]:
    """Rows of a non-eval file (R4 C5 seeds; plan 38). Refuses any row whose id is in an eval split or whose doc is a frozen
    v3 page: teacher runs on these become training data, so the eval must never leak in."""
    out = _jsonl(path if path.is_absolute() else ROOT / path)
    bad = [r["id"] for r in out if r["id"] in eval_ids() or r.get("doc") in v3_pages()]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows are eval rows or sit on a frozen v3 page (first: {bad[0]}); refusing")
    return out


@cache
def gold() -> dict[str, dict]:
    """Row id -> its gold_tools.jsonl line (calculation and table-fact rows), over every configured gold file."""
    out: dict[str, dict] = {}
    for path in settings.load("eval").gold_tools:
        for r in _jsonl(ROOT / path):
            if r["id"] in out and out[r["id"]].get("gold") != r.get("gold"):  # v2 and v3 must agree on a shared id
                raise ValueError(f"{r['id']}: gold differs between gold files ({path})")
            out[r["id"]] = r
    return out


@cache
def errata() -> dict[str, dict]:
    return {r["id"]: r for r in _jsonl(EVAL / "errata.jsonl")}


def files(split: str) -> list[Path]:
    """Every eval-side file a run on `split` depends on, for the manifest's hashes."""
    cfg = settings.load("eval")
    gold = [ROOT / g for g in cfg.gold_tools if (ROOT / g).exists()]   # what this run actually read
    src = ROOT / cfg.splits[split] if split in cfg.splits else (Path(split) if Path(split).is_absolute() else ROOT / split)
    return [src, *gold, EVAL / "errata.jsonl", SLICE]


def copy_share(row: dict) -> float:
    """Share of the question's words that appear in its gold evidence. Low = a paraphrase, closer to a real user
    (the low-copy slice, as in retrieval/bench.py; threshold bench.LOW_COPY)."""
    q = set(tokenize(row.get("question") or ""))
    return len(q & set(tokenize(row.get("evidence") or ""))) / len(q) if q else 0.0


def make_abstention_slice(path: Path = SLICE, n: int = 30, seed: int = 0) -> list[str]:
    """30 dev held_out ids, spread over tiers, fixed in a file before any run (roadmap 6.3). Never overwritten."""
    if path.exists():
        raise FileExistsError(f"{path} exists: the slice is fixed once")
    ids = _spread([r for r in rows("dev") if r["stratum"] == "held_out"], "tier", n, seed)
    path.write_text("".join(json.dumps({"id": i}) + "\n" for i in ids), encoding="utf-8")
    return ids


def pilot_ids(split: str = "dev", n: int = 20, seed: int = 0) -> list[str]:
    """The pilot's rows (roadmap 10.4): n ids spread over the strata, the same every time."""
    return _spread(rows(split), "stratum", n, seed)


def _spread(rs: list[dict], key: str, n: int, seed: int) -> list[str]:
    """n ids taken round-robin over the groups of `key`, so each group is represented; seeded, so fixed."""
    groups: dict[str, list[str]] = {}
    for r in rs:
        groups.setdefault(r[key], []).append(r["id"])
    rng, names, ids = random.Random(seed), sorted(groups), []
    pools = {g: rng.sample(sorted(groups[g]), len(groups[g])) for g in names}
    while len(ids) < min(n, len(rs)):
        for g in names:
            if pools[g] and len(ids) < n:
                ids.append(pools[g].pop())
    return ids


def abstention_slice() -> list[str]:
    return [r["id"] for r in _jsonl(SLICE)]

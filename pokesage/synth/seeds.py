"""R4 Task 4 (plan 37): the questions Dataset C's search rows (C2, and C3/C4 which reuse C2's) are built on.

They are recycled Dataset A train questions picked by code, never generated: weighted by tier, spread over buckets,
never on a frozen eval v3 page. Their text is also the search query, so the Colab pass embeds exactly these strings.

    python -m pokesage.synth.seeds [N]   # -> data/synth/c/seeds.jsonl and prints the stats
    python -m pokesage.synth.seeds c5    # -> data/synth/c/c5_seeds.jsonl (C5's teacher-run questions, plan 38)
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pokesage.merge.novelty import content
from pokesage.synth.build import contaminated

TIER_SHARE = {"L1_atomic": 0.15, "L2_multi_attribute": 0.30, "L3_temporal_or_trap": 0.30, "L4_strategic_cot": 0.25}


def pick_seeds(train: Path, pages_v3: frozenset, n: int = 4000, seed: int = 7) -> list[dict]:
    """n train rows by TIER_SHARE, each tier spread over buckets in proportion to the pool. Not drawn: templates (tool
    territory), Luna-written rows (Luna screens eval gold), rows on a v3 page. shortcut: twins are not kept apart or
    together; upgrade if a twin pair shows up in a pilot."""
    pool: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for line in open(train, encoding="utf-8"):
        r = json.loads(line)
        if r["model"] == "deepseek-cc" and r["doc"] not in pages_v3:
            pool[r["complexity"]][r["bucket"]].append(r)
    rng, out = random.Random(seed), []
    for tier, share in TIER_SHARE.items():
        want, buckets = round(n * share), pool[tier]
        size = sum(map(len, buckets.values()))
        quota = {b: want * len(v) / size for b, v in buckets.items()}
        take = {b: int(q) for b, q in quota.items()}
        for b in sorted(quota, key=lambda b: (take[b] - quota[b], b))[: want - sum(take.values())]:   # largest remainders
            take[b] += 1
        for b in sorted(buckets):
            out += rng.sample(sorted(buckets[b], key=lambda r: r["id"]), min(take[b], len(buckets[b])))
    rng.shuffle(out)
    return [{"id": r["id"], "question": r["question"], "doc": r["doc"], "tier": r["complexity"], "bucket": r["bucket"],
             "games": r["games"]} for r in out]


def near_v3(seeds: list[dict], v3_files: list[Path]) -> int:
    """How many seeds sit within word-Jaccard 0.6 of any frozen v3 question (information for R5, not a drop here)."""
    ev = [content(json.loads(line)["question"]) for f in v3_files for line in open(f, encoding="utf-8")]
    return sum(contaminated(content(s["question"]), ev) for s in seeds)


def _is_heldout_seed(row: dict, pages: frozenset, rx_hold) -> bool:
    hold_games = {"legends-za", "mega-dimension", "pokemon-champions"}
    gs = {g.lower().replace(" ", "-").replace(":", "") for g in (row.get("games") or [])}
    return (row.get("doc") in pages
            or (bool(gs) and gs <= hold_games)
            or bool(rx_hold.search(row.get("question") or ""))
            or bool(rx_hold.search(" ".join(row.get("games") or []))))


def c5_seeds(root: Path, n_knowledge: int = 900, n_skill: int = 300, seed: int = 11) -> list[dict]:
    """C5's questions (plan 37 Task 10, plan 38): L2-L4 train questions not used by C2 (graded by GLM against the Dataset A
    answer) plus train skill rows (code-graded; never skill_clarify: every agent prompt says never clarify). Rows are in the
    eval row shape `eval run --dataset` reads."""
    pages = frozenset((root / "data/eval/v3/pages.txt").read_text().split())
    used = {json.loads(line)["id"] for line in open(root / "data/synth/c/seeds.jsonl", encoding="utf-8")}
    gold = {}
    for line in open(root / "data/synth/final/train_shuffled.jsonl", encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = r
    from pokesage.eval.data import eval_ids
    from pokesage.synth import context
    rx_hold = context.holdout()
    picked = [s for s in pick_seeds(root / "data/synth/final/train_shuffled.jsonl", pages, 3 * n_knowledge, seed)
              if s["id"] not in used and s["id"] not in eval_ids() and not s["tier"].startswith("L1")
              and not _is_heldout_seed(s, pages, rx_hold)][:n_knowledge]
    know = [{"id": s["id"], "question": s["question"], "doc": s["doc"], "stratum": "c5_knowledge", "grader": "judge",
             "tier": s["tier"], "bucket": s["bucket"], "games": s["games"], "answer": gold[s["id"]]["answer"],
             "evidence": gold[s["id"]]["evidence"], "premise": gold[s["id"]]["premise"]} for s in picked]
    sk = [json.loads(line) for line in open(root / "data/synth/eval_v3/skills-train.jsonl", encoding="utf-8")]
    sk = [r for r in sk if r["stratum"] != "skill_clarify" and r["id"] not in eval_ids() and not _is_heldout_seed(r, pages, rx_hold)]
    random.Random(seed).shuffle(sk)
    return know + sk[:n_skill]


if __name__ == "__main__" and sys.argv[1:2] == ["c5"]:   # python -m pokesage.synth.seeds c5 -> data/synth/c/c5_seeds.jsonl
    root = Path(__file__).resolve().parents[2]
    rows = c5_seeds(root)
    (root / "data/synth/c/c5_seeds.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"c5_seeds": len(rows), "strata": Counter(r["stratum"] for r in rows), "tiers": Counter(r.get("tier") for r in rows)}))
elif __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    pages = frozenset((root / "data/eval/v3/pages.txt").read_text().split())
    seeds = pick_seeds(root / "data/synth/final/train_shuffled.jsonl", pages, int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
    out = root / "data/synth/c/seeds.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in seeds), encoding="utf-8")
    print(json.dumps({"seeds": len(seeds), "tiers": Counter(s["tier"] for s in seeds), "buckets": Counter(s["bucket"] for s in seeds),
                      "near_v3_jaccard": near_v3(seeds, [root / "data/eval/v3/dev.jsonl", root / "data/eval/v3/test.jsonl"])}))

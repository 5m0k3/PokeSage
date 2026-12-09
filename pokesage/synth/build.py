"""Final Dataset A files: templated + passed LLM samples -> deduped, split, chat-formatted, ordered.

Outputs (data/synth/final/):
- train.jsonl: the plan's order (default): epoch 1 as a 3-stage curriculum with replay, epoch 2 a stratified
  shuffle, in one file; train ONE pass over it with a sequential sampler (see curriculum())
- train_shuffled.jsonl: each sample once, seeded shuffle; the ablation against the curriculum
- train_6k.jsonl, train_12k.jsonl: prefixes of train_shuffled.jsonl, so nested random subsets for a scaling curve
- val.jsonl: 2% of documents (whole documents, so twins and related questions never straddle the split)
- stats.json

Each row has `messages` rendered for Qwen3-family chat templates (`<think>` block always present, empty for
L1/L2), plus the raw `reasoning`/`answer` and all tags, so a different template can be rendered later.
"""

from __future__ import annotations

import json
import random
import re
import zlib
from collections import Counter
from pathlib import Path

from pokesage.ingest.common import DATA_DIR
from pokesage.merge.novelty import content

from . import context, validate
from .worker import or_models, write_atomic

SYSTEM = ("You are PokéSage, an expert on the Pokémon games and competitive play. Answer accurately and "
          "name the game or generation when facts differ between them.")
STAGE = {"L1": 1, "L2": 2, "L3": 3, "L4": 3}


def assistant(s: dict) -> str:
    # Qwen3 convention: non-thinking turns carry an empty think block, so the model learns both modes
    return f"<think>\n{s['reasoning'].strip()}\n</think>\n\n{s['answer'].strip()}"


def eval_questions() -> list[set[str]]:
    out = []
    for p in sorted((DATA_DIR / "eval").rglob("*.jsonl")):
        if "labels" in p.relative_to(DATA_DIR / "eval").parts:  # hand labels copy eval rows (router_check drops a
            continue                                             # grader field): 166 template rows were stripped
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            q = r.get("question")
            # code-written skill rows reuse the template phrasings ("What are X's base stats in Gen 3?") for other
            # entities: matched by words, they would strip hundreds of unrelated template rows
            if q and r.get("grader") != "code":
                out.append(content(q))
    return out


def contaminated(q: set[str], evals: list[set[str]], threshold: float = 0.6) -> bool:
    return any(q and e and len(q & e) / len(q | e) >= threshold for e in evals)


def stratified(items: list[dict], rng: random.Random) -> list[dict]:
    """Shuffle so every stretch of the file mixes buckets (topics): shuffle each bucket, then deal round-robin
    in proportion, so a long run of one topic (all Smogon at the end) can't pull the model one way."""
    groups: dict[str, list[dict]] = {}
    for s in items:
        groups.setdefault(s["bucket"], []).append(s)
    for g in groups.values():
        rng.shuffle(g)
    # each item gets a position (i + random) / len(its bucket) along the file; sorting interleaves buckets evenly
    keyed = [((i + rng.random()) / len(g), s) for g in groups.values() for i, s in enumerate(g)]
    keyed.sort(key=lambda x: x[0])
    return [s for _, s in keyed]


def interleave(main: list[dict], extra: list[dict]) -> list[dict]:
    """Spread `extra` evenly through `main` (a replay sample every ~Nth position)."""
    at = [round((k + 1) * len(main) / (len(extra) + 1)) for k in range(len(extra))]
    out, k = [], 0
    for i, s in enumerate(main):
        out.append(s)
        while k < len(extra) and at[k] == i + 1:
            out.append(extra[k])
            k += 1
    return out + extra[k:]


def curriculum(train: list[dict], rng: random.Random) -> list[dict]:
    """The plan's order (finetuning strat, Part 4): epoch 1 as a 3-stage curriculum, epoch 2 a stratified
    shuffle. Train for ONE pass over this file with a sequential sampler (it already holds both epochs).

    Stage 1 (grounding): every L1 + 20% of L2.
    Stage 2 (consolidation): the other 80% of L2, plus 10% replayed L1 and 10% early L3.
    Stage 3 (precision + reasoning): the rest of L3 and every L4, with 15% replayed L1/L2 mixed through it,
    so the model doesn't forget how to give short answers without reasoning.
    Replays are copies (the same sample seen again), as in the plan."""
    by = {t: stratified([s for s in train if s["complexity"][:2] == t], rng) for t in ("L1", "L2", "L3", "L4")}
    l2_cut = round(len(by["L2"]) * 0.2)
    stage1 = stratified(by["L1"] + by["L2"][:l2_cut], rng)
    l2_rest = by["L2"][l2_cut:]
    n2 = round(len(l2_rest) / 0.8)  # 80% of stage 2 is L2
    early_l3 = by["L3"][: min(round(n2 * 0.1), len(by["L3"]))]
    replay1 = rng.sample(by["L1"], min(round(n2 * 0.1), len(by["L1"])))
    stage2 = interleave(stratified(l2_rest + early_l3, rng), replay1)
    rest = by["L3"][len(early_l3):] + by["L4"]
    replay12 = rng.sample(by["L1"] + by["L2"], min(round(len(rest) * 0.15 / 0.85), len(by["L1"]) + len(by["L2"])))
    stage3 = interleave(stratified(rest, rng), replay12)
    epoch1 = [{**s, "epoch": 1, "stage": n} for n, st in ((1, stage1), (2, stage2), (3, stage3)) for s in st]
    epoch2 = [{**s, "epoch": 2, "stage": 0} for s in stratified(train, rng)]
    return epoch1 + epoch2


def build(root: Path) -> dict:
    cfg = context.config()
    rows = [json.loads(line) for line in (root / "templates.jsonl").open(encoding="utf-8")] \
        if (root / "templates.jsonl").exists() else []
    rows += validate.passed(root, cfg["models"].get("judge"), code_only=not cfg["models"].get("judge"))
    replaced = {}
    for rule in cfg.get("replace", []):  # a regenerated slice (regen.py): old rows out, new root's passing rows in
        old = [s for s in rows if s["bucket"] == rule["bucket"] and s["complexity"] == rule["tier"]]
        new = [s for s in validate.passed(root / rule["dir"], cfg["models"].get("judge"),
                                          code_only=not cfg["models"].get("judge"))
               if s["bucket"] == rule["bucket"] and s["complexity"] == rule["tier"]]
        rows = [s for s in rows if not (s["bucket"] == rule["bucket"] and s["complexity"] == rule["tier"])] + new
        replaced[f"{rule['bucket']}/{rule['tier']}"] = {"old_dropped": len(old), "new": len(new)}
    seen, kept, dropped = set(), [], Counter()
    evals = eval_questions()
    trainable = {"template"} | {m for m, r in or_models().items() if r.get("terms") == "ok"}
    for s in rows:
        if s["model"] not in trainable:  # Claude rows, unknown models, and `terms: check` until it is cleared
            dropped[f"model not cleared for training: {s['model']}"] += 1
            continue
        norm = (s["doc"], re.sub(r"\W+", " ", s["question"].lower()).strip())
        if norm in seen:
            dropped["duplicate question"] += 1
            continue
        seen.add(norm)
        if evals and contaminated(content(s["question"]), evals):
            dropped["near an eval question"] += 1
            continue
        tier = s["complexity"][:2]
        split_key = s["title"] if s["model"] == "template" else s["doc"]
        kept.append({**s, "curriculum_stage": STAGE[tier],
                     "split": "val" if zlib.crc32(split_key.encode()) % 1000 < cfg["val_share"] * 1000 else "train",
                     "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s["question"]},
                                  {"role": "assistant", "content": assistant(s)}]})
    train = [s for s in kept if s["split"] == "train"]
    val = [s for s in kept if s["split"] == "val"]
    rng = random.Random(cfg["seed"])
    rng.shuffle(train)
    out = root / "final"
    write_atomic(out / "train.jsonl", curriculum(train, rng))
    write_atomic(out / "train_shuffled.jsonl", train)
    write_atomic(out / "val.jsonl", val)
    for n in (6000, 12000):
        write_atomic(out / f"train_{n // 1000}k.jsonl", train[:n])  # prefixes of the shuffled set
    stats = {"train": len(train), "val": len(val), "dropped": dict(dropped), "replaced": replaced,
             "eval_questions": len(evals),
             "by_bucket": dict(Counter(s["bucket"] for s in kept)),
             "by_tier": dict(Counter(s["complexity"] for s in kept)),
             "by_persona": dict(Counter(s["persona"] for s in kept)),
             "by_model": dict(Counter(s["model"] for s in kept))}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats

"""Assemble Dataset C (R5, plan 44): five parts -> one train.jsonl in the Dataset C row schema, with the report.

Plain English: read C1-C5, give them one row shape (C1/C2 were built in the older Dataset A shape), fix the format
leftovers R4 deferred (`##` headings inside JSON answers, C4's out-of-date S2a system prompt), and refuse anything that
would teach bad format. Later steps (drops, weighting, step order, probe) build on `load()`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from functools import cache
from pathlib import Path

from pokesage.agents import prompts
from pokesage.eval import data as eval_data
from pokesage.agents.contract import Answer
from pokesage.finetune import contract_mix, data, qwen_format
from pokesage.merge.novelty import content
from pokesage.synth import build, context, manifest

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "data" / "synth" / "c"
PARTS = {"C1": [C / "c1.jsonl"], "C2": [C / "c2_qwen" / "c2.jsonl"], "C3": [C / "c3.jsonl"],
         "C4": [C / "c4_deepseek-1017" / "c4.jsonl"],
         "C5": [C / "c5" / f"c5_{q}_export.screened.jsonl" for q in ("q1", "q2", "q3q4")]}
# dataset_C.md §18: the re-screened C5 files R5 must take, by sha256 prefix
C5_SHA = {"c5_q1_export.screened.jsonl": "6c6d89227649", "c5_q2_export.screened.jsonl": "52a8588af507",
          "c5_q3q4_export.screened.jsonl": "6a32dc9911e5"}
SHAPE = {"C1": "closed_book", "C2": "naive_rag"}
NOTE = "\n\nWhen you give your final answer"   # the client's schema note, appended after the react_agent body
REACT_START = "You are PokéSage, an expert on the Pokémon games"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_c_row(row: dict) -> dict:
    """A C1/C2 row (Dataset A shape: row-level `train_think`, no `thinking`) -> the Dataset C schema `render_turns`
    reads. C1 keeps its think in `reasoning`, C2 in the last turn's `reasoning_content`; a thinking-off row carries
    none (else check_row flags it). C3-C5 rows already have `thinking` and pass through."""
    if "thinking" in row:
        return row
    on = bool(row["train_think"])
    msgs = [dict(m) for m in row["messages"]]
    if on and row.get("reasoning"):
        msgs[-1]["reasoning_content"] = row["reasoning"]
    if not on:
        msgs[-1].pop("reasoning_content", None)
    out = {k: v for k, v in row.items() if k != "reasoning"}
    return {**out, "shape": SHAPE[row["part"]], "thinking": on, "tools": None, "messages": msgs}


def fix_headings(row: dict) -> bool:
    """Strip markdown heading markers (`## `) at line starts inside JSON answers; the JSON is re-serialised in the
    compact form every answer uses (all 11,584 round-trip byte-exact, measured 2026-12-01)."""
    changed = False
    for m in row["messages"]:
        if m["role"] != "assistant" or not (m.get("content") or "").startswith("{"):
            continue
        obj = json.loads(m["content"])
        if isinstance(obj.get("answer"), str) and qwen_format.HEADING.search(obj["answer"]):
            obj["answer"] = qwen_format.HEADING.sub("", obj["answer"])
            m["content"] = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            changed = True
    return changed


def sync_react(row: dict, body: str) -> bool:
    """Give an S2a row the current react_agent body (C4 and C5 Q1 lag 1.3.0 by three added instructions; tools and the
    schema note are identical, measured 2026-12-01). Only the system message's body changes."""
    m = row["messages"][0]
    if m["role"] != "system" or not m["content"].startswith(REACT_START) or NOTE not in m["content"]:
        return False
    new = body + m["content"][m["content"].index(NOTE):]
    if new == m["content"]:
        return False
    row["messages"][0] = {**m, "content": new}
    return True


def check_index(row: dict) -> None:
    """F21: C5 was run on the pplx index, C2-C4 on the Qwen index; a row saying otherwise is a wiring bug."""
    idx = row.get("index")
    if (row["part"] == "C5") != (idx == "pplx"):
        raise ValueError(f"{row['id']}: part {row['part']} with index {idx!r}")


def load(parts: dict[str, list[Path]] = PARTS) -> tuple[list[dict], dict]:
    """Every row of every part in the Dataset C schema, cleaned; and the counts. A row that still fails check_row is
    dropped and counted; more than 1% dropped that way is a bug, not data, and raises."""
    for p in parts.get("C5", []):
        if p.name in C5_SHA and not sha256(p).startswith(C5_SHA[p.name]):
            raise ValueError(f"{p}: sha256 is not dataset_C §18's {C5_SHA[p.name]}")
    body = prompts.load("react_agent").render()
    rows, stats = [], {"rows_in": Counter(), "headings_fixed": Counter(), "react_synced": Counter(),
                       "format_dropped": Counter()}
    for part, files in parts.items():
        for f in files:
            for line in f.open(encoding="utf-8"):
                r = to_c_row({**json.loads(line), "part": part})
                stats["rows_in"][part] += 1
                check_index(r)
                stats["headings_fixed"][part] += fix_headings(r)
                stats["react_synced"][part] += sync_react(r, body)
                probs = qwen_format.check_row(r)
                if probs:
                    stats["format_dropped"][f"{part}:{','.join(probs)}"] += 1
                    continue
                rows.append(r)
    dropped = sum(stats["format_dropped"].values())
    if dropped > 0.01 * sum(stats["rows_in"].values()):
        raise ValueError(f"{dropped} rows fail check_row after cleaning (> 1%): {dict(stats['format_dropped'])}")
    return rows, {k: dict(v) for k, v in stats.items()}


# ---- Drops: held-out games, eval overlap, length (Task 3) ------------------------------------------------------------
SEEDS = [C / "c5_seeds.jsonl", C / "seeds.jsonl", ROOT / "data" / "synth" / "eval_v3" / "skills-train.jsonl"]


def qid(row: dict) -> str:
    """The question (seed) id a row was built from: `c1/<qid>`, `c4/<kind>/<qid>[/tN]`, `c5/<qid>/<node>/<k>` or
    `c5/<qid>/off`."""
    i = row["id"]
    if row["part"] == "C4":
        return re.sub(r"/t\d+$", "", i.split("/", 2)[2])
    if row["part"] == "C5":
        return i.split("/", 1)[1].rsplit("/", 1 if row.get("shape") == "agent_off" else 2)[0]
    return i.split("/", 1)[1]


@cache
def seed_questions() -> dict[str, str]:
    return {r["id"]: r["question"] for f in SEEDS for r in map(json.loads, f.open(encoding="utf-8"))}


def question_of(row: dict) -> str:
    """C1-C3 store the question; C4/C5 rows take it from their seed (S2 node turns never see it verbatim). C4's fresh
    skill rows (trajectories.skill_rows, made in code, in no file) are S2a runs: the first user turn is the question."""
    q = row.get("question") or seed_questions().get(qid(row))
    if q is None and row["part"] == "C4":
        q = next(m["content"] for m in row["messages"] if m["role"] == "user")
    if q is None:
        raise KeyError(f"{row['id']}: no question for seed {qid(row)}")
    return q


def _final_answer(row: dict) -> dict | None:
    for m in reversed(row["messages"]):
        if m["role"] == "assistant" and (m.get("content") or "").startswith("{"):
            return json.loads(m["content"])
    return None


def held_out_class(row: dict) -> str:
    """'only' / 'mixed' / 'none' by the final answer's `game_assumed` (dataset_C §16's definition). An entry is held out
    if it is a `holdout_games` key or matches context.holdout(): R4's count used the regex alone and missed the
    `legends-za` slug (C1 mixed 3 -> 30, measured 2026-12-01). Rows without a JSON answer (tool turns) are 'none'."""
    a = _final_answer(row)
    keys, rx = set(context.config()["holdout_games"]), context.holdout()
    hits = [str(g).lower() in keys or bool(rx.search(str(g))) for g in (a or {}).get("game_assumed") or []]
    return "only" if hits and all(hits) else "mixed" if any(hits) else "none"


def held_out_name(row: dict) -> bool:
    """A held-out name in the supervised last turn (think or answer), whatever `game_assumed` says."""
    m = row["messages"][-1]
    return bool(context.holdout().search((m.get("content") or "") + (m.get("reasoning_content") or "")))


def eval_overlap(rows: list[dict], evals: list[set[str]] | None = None) -> dict[str, str]:
    """Row id -> why it touches the eval: 'eval_id' (its seed is an eval row, or a v3 skill), 'v3_page', 'near_eval'
    (word Jaccard >= 0.6 to a prose eval question: build.eval_questions, which skips label files and code-graded skill
    rows; skills are caught by id). C1 rows whose id is an eval v2 id are kept by
    the user's decision (134, 2026-12-01) and not reported."""
    ids, pages = eval_data.eval_ids(), eval_data.v3_pages()
    eval_sets = evals if evals is not None else build.eval_questions()
    near: dict[str, bool] = {}
    out = {}
    for r in rows:
        q = qid(r)
        if r["part"] == "C1" and q in ids:
            continue
        if q in ids:
            out[r["id"]] = "eval_id"
        elif (r.get("doc") or q.split("#")[0]) in pages:
            out[r["id"]] = "v3_page"
        else:
            text = question_of(r)
            if text not in near:
                near[text] = build.contaminated(content(text), eval_sets)
            if near[text]:
                out[r["id"]] = "near_eval"
    return out


def drop_long(rows: list[dict], lengths: list[int], max_len: int, limit: float = 0.03) -> tuple[list[dict], int]:
    """Rows whose longest rendered item exceeds max_len are dropped and counted; more than `limit` of all rows is a
    failed build (plan 31: shrink payloads instead), never a silent cut."""
    keep = [r for r, n in zip(rows, lengths) if n <= max_len]
    dropped = len(rows) - len(keep)
    if dropped > limit * len(rows):
        raise ValueError(f"{dropped} of {len(rows)} rows exceed max_len {max_len} (> {limit:.0%})")
    return keep, dropped


def measure(row: dict, tok) -> dict:
    """Real token counts of one row as `data.prepare` will render it: rendered items (a thinking-off row may fall back
    to one per turn), all tokens, the longest item, and supervised think / answer tokens."""
    items = data.render_turns(row, tok)
    think = sum(b - a for it in items for a, b in it["think_spans"])
    sup = sum(x != -100 for it in items for x in it["labels"])
    return {"items": len(items), "tokens": sum(len(it["input_ids"]) for it in items),
            "longest": max(len(it["input_ids"]) for it in items), "think": think, "answer": sup - think}


Q1_FILE = "c5_q1_export.screened.jsonl"


def _current_prompt(shape: str):
    """`critic_final` -> critic, `knowledge_tool` -> knowledge_agent, ..."""
    name = shape.rsplit("_", 1)[0]
    return prompts.load(name if (prompts.HERE / f"{name}.md").exists() else f"{name}_agent")


def stale_q1_ids(parts: dict[str, list[Path]] = PARTS) -> set[str]:
    """C5 Q1 S2-node rows whose first message lacks a static piece (> 40 chars between variables) of the node's current
    prompt: Q1 ran before the 8 prompt edits (critic rewritten, planner/router/specialist rules). S2a rows are synced by
    sync_react instead. Kept or dropped by the user (checkpoint A)."""
    q1 = next(p for p in parts["C5"] if p.name == Q1_FILE)
    out = set()
    for r in map(json.loads, q1.open(encoding="utf-8")):
        if r.get("node_group") == "s2a":
            continue
        pieces = [x for x in prompts.VAR.split(_current_prompt(r["shape"]).body)[::2] if len(x.strip()) > 40]
        if not all(x in r["messages"][0]["content"] for x in pieces):
            out.add(r["id"])
    return out


def review(rows: list[dict], out: Path) -> dict[str, int]:
    """Write the lists the user decides at checkpoint A: rows naming held-out games among others (`mixed`), rows with a
    held-out name in the trained turn but none in `game_assumed`, and C5 Q1's stale-prompt S2 rows. Nothing is dropped
    here."""
    stale, rx = stale_q1_ids(), context.holdout()
    lists: dict[str, list[dict]] = {"mixed_held_out": [], "held_out_name": [], "stale_prompt_q1": []}
    for r in rows:
        c = held_out_class(r)
        key = ("mixed_held_out" if c == "mixed" else "held_out_name" if c == "none" and held_out_name(r)
               else "stale_prompt_q1" if r["id"] in stale else None)
        if key:
            last = r["messages"][-1]
            text = (last.get("reasoning_content") or "") + "\n" + (last.get("content") or "")
            lists[key].append({"id": r["id"], "part": r["part"], "shape": r.get("shape"), "question": question_of(r),
                               "game_assumed": (_final_answer(r) or {}).get("game_assumed"),
                               "names": sorted(set(rx.findall(text))), "turn": text[-1500:]})
    out.mkdir(parents=True, exist_ok=True)
    for k, v in lists.items():
        (out / f"{k}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in v), encoding="utf-8")
    return {k: len(v) for k, v in lists.items()}


# ---- Weighting, step order, build (Task 4) ------------------------------------------------------------------------
def weighted_shares(counts: list[dict], w_think: float | dict[str, float]) -> dict:
    """Each part's share of the weighted supervised tokens (answer + w x think) and the think share, in percent."""
    w = (lambda p: w_think[p]) if isinstance(w_think, dict) else (lambda p: w_think)
    by, think = Counter(), 0.0
    for c in counts:
        by[c["part"]] += c["answer"] + w(c["part"]) * c["think"]
        think += w(c["part"]) * c["think"]
    total = sum(by.values())
    return {"parts": {p: round(100 * v / total, 1) for p, v in sorted(by.items())}, "think": round(100 * think / total, 1)}


def order(rows: list[dict], lengths: list[int], step: int = 32, seed: int = 3407) -> list[dict]:
    """Shuffle each part, then fill each `step`-row optimizer step with floor(expected) rows per part and give the spare
    slots to the parts furthest behind their global share: every full step holds the part mix +- 1. Each step is sorted
    longest first, and nothing moves across steps (plan 32: sorting wider windows made all-short and all-long steps)."""
    import random
    rng, by = random.Random(seed), {}
    for r, n in zip(rows, lengths):
        by.setdefault(r["part"], []).append((r, n))
    for v in by.values():
        rng.shuffle(v)
    total, taken, out = len(rows), Counter(), []
    while len(out) < total:
        size, end = min(step, total - len(out)), len(out) + min(step, total - len(out))
        q = {p: min(len(v) * size // total, len(v) - taken[p]) for p, v in by.items()}
        behind = sorted((p for p in by if taken[p] + q[p] < len(by[p])),
                        key=lambda p: (taken[p] + q[p]) - len(by[p]) * end / total)
        for i in range(size - sum(q.values())):
            q[behind[i % len(behind)]] += 1
        chunk = [x for p in by for x in by[p][taken[p]:taken[p] + q[p]]]
        assert len(chunk) == size, (len(out), q)   # a spare slot handed to a part with no rows left
        taken.update(q)
        out += [r for r, _ in sorted(chunk, key=lambda x: -x[1])]
    return out


def drops(rows: list[dict], cfg: dict) -> dict[str, str]:
    """Row id -> drop reason: held-out-only rows (always), mixed held-out rows of the parts the user chose, eval overlap."""
    mixed = set(cfg.get("drop_mixed_held_out") or [])
    out = {}
    for r in rows:
        c = held_out_class(r)
        if c == "only" or (c == "mixed" and r["part"] in mixed):
            out[r["id"]] = f"held_out_{c}"
    return {**eval_overlap([r for r in rows if r["id"] not in out]), **out}


def build_c(out: Path, tok, cfg, token_budget: int = 80_000_000, seed: int = 3407) -> dict:
    """data/synth/c/final/train.jsonl + stats.json from the five parts and the user's decisions in `cfg`
    (configs/finetune.yaml: w_think, assemble, max_len)."""
    rows, st = load()
    gone = drops(rows, cfg.assemble)
    rows = [r for r in rows if r["id"] not in gone]
    counts = [{"part": r["part"], **measure(r, tok)} for r in rows]
    keep_idx = [i for i, c in enumerate(counts) if c["longest"] <= cfg.max_len]
    _, n_long = drop_long(rows, [c["longest"] for c in counts], cfg.max_len)
    rows, counts = [rows[i] for i in keep_idx], [counts[i] for i in keep_idx]
    tokens = sum(c["tokens"] for c in counts)
    if tokens > token_budget:   # shortcut: no proportional scaling (43M of 80M on 2026-12-01); add it if a part grows past budget
        raise ValueError(f"{tokens} tokens > budget {token_budget}")
    train = order(rows, [c["tokens"] for c in counts], cfg.batch_size, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")
    raw = {p: {"rows": sum(c["part"] == p for c in counts), "tokens": sum(c["tokens"] for c in counts if c["part"] == p),
               "think": sum(c["think"] for c in counts if c["part"] == p),
               "answer": sum(c["answer"] for c in counts if c["part"] == p)} for p in sorted({c["part"] for c in counts})}
    gis = [r["gold_in_sources"] for r in rows if "gold_in_sources" in r]
    st.update({"rows": len(train), "tokens": tokens, "steps": -(-len(train) // cfg.batch_size), "parts": raw,
               "w_think": cfg.w_think, "weighted": weighted_shares(counts, cfg.w_think),
               "dropped": dict(Counter(gone.values())) | {"over_max_len": n_long},
               "fallback_rows": sum(c["items"] > 1 for c in counts), "longest": max(c["longest"] for c in counts),
               "gold_in_sources": round(sum(gis) / len(gis), 3) if gis else None, "quality_gates": "dataset_C.md §17 W12",
               "inputs": {str(f.relative_to(ROOT)): sha256(f)[:12] for fs in PARTS.values() for f in fs}})
    (out / "stats.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return st


# ---- Probe set and val (Task 5) -------------------------------------------------------------------------------------
A_VAL = ROOT / "data" / "synth" / "final" / "val.jsonl"           # Dataset A val: 2% of pages, never trained
SKILLS_TRAIN = ROOT / "data" / "synth" / "eval_v3" / "skills-train.jsonl"
CALC = {"skill_damage", "skill_damage_ko", "skill_stat", "skill_turn_order", "skill_catch"}   # S0/NaiveRAG skip these
DIFFICULTY = {"L1": "D1", "L2": "D2", "L3": "D3", "L4": "D3"}   # shortcut: tier -> difficulty is approximate (v3 tags by construction)
MIX = {"D1": 0.25, "D2": 0.40, "D3": 0.35}                      # eval v3's difficulty mix


def _games(r: dict) -> list[str]:
    return [str(g) for g in (r["games"] if isinstance(r["games"], list) else [r["games"]])]


def _usable_val(rows: list[dict]) -> list[dict]:
    """Dataset A val rows that may be probed or validated on: no eval id, no v3 page, no held-out game, not near an eval
    question."""
    ids, pages, evals, rx = eval_data.eval_ids(), eval_data.v3_pages(), build.eval_questions(), context.holdout()
    cfg = context.config()
    return [r for r in rows if r["id"] not in ids and r["doc"] not in pages
            and not manifest.held_out_only(_games(r), cfg) and not rx.search(r["question"] + " " + r["answer"])
            and not build.contaminated(content(r["question"]), evals)]


def _qtype(r: dict, inverse: dict[str, str]) -> str:
    # shortcut: bucket -> first matching v3 type (configs/synth.yaml pilot_eval3.qtype_buckets); trickster rows are epistemic
    return "epistemic" if r.get("persona") == "P5_skeptic_trickster" else inverse.get(r["bucket"], "declarative")


def probe(out: Path, train: list[dict], n_knowledge: int = 150, n_skill: int = 50, seed: int = 3407) -> dict:
    """data/synth/c/final/probe.jsonl in eval-row format (`eval run --dataset`): 150 judge rows from Dataset A val pages
    at v3's difficulty mix (gold = the Dataset A answer, graded by GLM in R7) + 50 code rows from the train-split
    skills that no train row used, spread over the strata; `calc` marks the rows S0/NaiveRAG skip."""
    import random
    rng = random.Random(seed)
    inverse: dict[str, str] = {}
    for qt, buckets in context.config()["pilot_eval3"]["qtype_buckets"].items():
        for b in buckets:
            inverse.setdefault(b, qt)
    pool = _usable_val([json.loads(x) for x in A_VAL.open(encoding="utf-8")])
    rows = []
    for d, share in MIX.items():
        cand = sorted((r for r in pool if DIFFICULTY[r["complexity"][:2]] == d), key=lambda r: r["id"])
        for r in rng.sample(cand, round(n_knowledge * share)):
            rows.append({"id": r["id"], "split": "probe", "stratum": "probe_val_page", "grader": "judge",
                         "question": r["question"], "reasoning": "", "answer": r["answer"], "tier": r["complexity"][:2],
                         "persona": r.get("persona"), "premise": r.get("premise"), "doc": r["doc"], "games": _games(r),
                         "gens": r.get("gens"), "bucket": r["bucket"], "evidence": "", "qtype": _qtype(r, inverse),
                         "difficulty": d, "calc": False})
    used = {qid(r) for r in train if r["part"] in ("C4", "C5")}
    by: dict[str, list[dict]] = {}
    for r in map(json.loads, SKILLS_TRAIN.open(encoding="utf-8")):
        if r["id"] not in used:
            by.setdefault(r["stratum"], []).append(r)
    order_ = [x for k in sorted(by) for x in [rng.sample(by[k], len(by[k]))]]
    picked, i = [], 0
    while len(picked) < n_skill and any(order_):   # round-robin over strata
        lst = order_[i % len(order_)]
        if lst:
            picked.append(lst.pop())
        i += 1
    rows += [{**r, "split": "probe", "calc": r["stratum"] in CALC} for r in picked]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"rows": len(rows), "judge": n_knowledge, "code": len(picked), "calc": sum(r["calc"] for r in rows),
            "difficulty": dict(Counter(r["difficulty"] for r in rows)), "qtype": dict(Counter(r["qtype"] for r in rows))}


def val(out: Path, exclude: set[str]) -> dict:
    """data/synth/c/final/val.jsonl: the usable Dataset A val rows not in the probe, in the C1 shape (S0's request,
    Answer JSON, thinking off) for the trainer's validation loss.
    shortcut: no C2-shape val (needs retrieval); add it if a val loss on sources rows is wanted."""
    p = prompts.load("answer_closed_book")
    rows = [to_c_row(contract_mix.c1_row(r["id"], r["question"], Answer(answer_type="answer", answer=r["answer"],
                                                                       game_assumed=_games(r), confidence="high"),
                                          r["complexity"], r["doc"], p))
            for r in _usable_val([json.loads(x) for x in A_VAL.open(encoding="utf-8")]) if r["id"] not in exclude]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"rows": len(rows)}


if __name__ == "__main__":
    import sys

    from pokesage import settings
    from pokesage.finetune.tokenizer import QwenTokenizer
    OUT = C / "final"
    if sys.argv[1:] == ["review"]:
        print(json.dumps(review(load()[0], OUT / "review")))
    elif sys.argv[1:] == ["build"]:
        st = build_c(OUT, QwenTokenizer(), settings.load("finetune"))
        train = [json.loads(x) for x in (OUT / "train.jsonl").open(encoding="utf-8")]
        st["probe"] = probe(OUT / "probe.jsonl", train)
        st["val"] = val(OUT / "val.jsonl", {json.loads(x)["id"] for x in (OUT / "probe.jsonl").open(encoding="utf-8")})
        (OUT / "stats.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
        print(json.dumps(st, indent=1))
    else:
        sys.exit("usage: python -m pokesage.finetune.assemble review|build")

"""The contingency training file (plan 15 D4): train.jsonl with 10% of rows, stratified by tier, rewritten into the
closed-book answer contract. Trained only if the fine-tuned model fails the tool/JSON gate.

A rewritten row is what S0 and `llm.check` send: the answer_closed_book prompt filled with the question as the only
(user) turn, and the Answer JSON after the row's own think block. Row order is kept.

    python -m pokesage.finetune.contract_mix data/synth/final/train.jsonl data/synth/final/train_contract_mix.jsonl
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pokesage.agents import prompts
from pokesage.agents.contract import Answer

THINK_END = "</think>\n\n"


def contract_row(row: dict, prompt) -> dict:
    content = row["messages"][-1]["content"]
    head = content[:content.index(THINK_END) + len(THINK_END)]
    # value stays null: it is for short code-gradable answers, and graders read it before the prose
    ans = Answer(answer_type="answer", answer=row["answer"], value=None, game_assumed=row["games"], confidence="high")
    return {**row, "contract": True,
            "messages": [{"role": "user", "content": prompt.render(question=row["question"])},
                         {"role": "assistant", "content": head + ans.model_dump_json()}]}


def build(src: Path, out: Path, frac: float = 0.10, seed: int = 3407) -> dict:
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    by_tier = defaultdict(list)
    for i, r in enumerate(rows):
        by_tier[r["complexity"]].append(i)
    rng = random.Random(seed)
    pick = {i for t in sorted(by_tier) for i in rng.sample(by_tier[t], round(frac * len(by_tier[t])))}
    p = prompts.load("answer_closed_book")
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as w:
        for i, r in enumerate(rows):
            w.write(json.dumps(contract_row(r, p) if i in pick else r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    return {"rows": len(rows), "contract": len(pick),
            "by_tier": {t: sum(i in pick for i in ix) for t, ix in sorted(by_tier.items())}}


# ---- R4 C1: closed-book rows curated from Dataset A (plan 37 Task 2) -------------------------------------------
CONCEPT = ("structured:types", "structured:abilities", "structured:evolution", "structured:matchups")  # kept templates
HARD = ("L3_temporal_or_trap", "L4_strategic_cot")   # all that survive; L2 then L1 fill the rest of the prose quota


def flagged_ids(reviews_dir: Path) -> set[str]:
    """Row ids a hand review marked fail: session-verdicts-X.jsonl codes mapped through blind-X.map.json."""
    out: set[str] = set()
    for f in Path(reviews_dir).glob("session-verdicts-*.jsonl"):
        m = Path(reviews_dir) / f"blind-{f.stem.removeprefix('session-verdicts-')}.map.json"
        if m.exists():
            codes = json.loads(m.read_text(encoding="utf-8"))
            out |= {codes[v["code"]] for v in map(json.loads, f.open(encoding="utf-8"))
                    if v["verdict"] == "fail" and v["code"] in codes}
    return out


def curate_a(rows: list[dict], reviews_dir: Path, quotas: dict, pages_v3: frozenset = frozenset(),
             seed: int = 7) -> tuple[list[dict], dict[str, int]]:
    """Kept Dataset A rows for C1 and the drop count by reason. Drops: Luna-written rows, numeric templates, walkthrough
    rows (retrieval's job), rows a review failed, rows on a frozen v3 page. Prose: all L3/L4, then L1 and L2 split by quotas["l1_share_of_rest"] up to
    quotas["prose"]; twins (same slot_key) stay together. Concept templates: quotas["concept_per_family"] each.
    shortcut: no heuristic for weak-L4 patterns (one-fact L4, rate lists), upgrade if a spot check finds them."""
    bad, drops, prose, concept = flagged_ids(reviews_dir), Counter(), [], defaultdict(list)
    for r in rows:
        why = ("luna" if r["model"] == "luna-cc" else
               "numeric_template" if r["model"] == "template" and r["doc"] not in CONCEPT else
               "walkthrough" if r["bucket"] == "walkthrough" else "review_fail" if r["id"] in bad else
               "v3_page" if r["doc"] in pages_v3 else None)
        if why:
            drops[why] += 1
        elif r["model"] == "template":
            concept[r["doc"]].append(r)
        else:
            prose.append(r)
    rng, groups = random.Random(seed), defaultdict(list)
    for r in prose:
        groups[r["slot_key"] if str(r.get("twin")) == "True" else r["id"]].append(r)
    gs = sorted(groups.values(), key=lambda g: g[0]["id"])
    rng.shuffle(gs)
    kept: list[dict] = []
    taken: set[int] = set()

    def fill(tiers: tuple, limit: int) -> None:   # whole groups of these tiers until `limit` rows
        for k, g in enumerate(gs):
            if k not in taken and len(kept) < limit and g[0]["complexity"] in tiers:
                kept.extend(g)
                taken.add(k)

    fill(HARD, quotas["prose"])   # all hard rows, then the rest split L1 : L2 (L2 alone would crowd the short L1 rows out)
    fill(("L1_atomic",), len(kept) + round((quotas["prose"] - len(kept)) * quotas["l1_share_of_rest"]))
    fill(("L2_multi_attribute",), quotas["prose"])
    fill(("L1_atomic",), quotas["prose"])
    drops["over_quota"] = len(prose) - len(kept)
    for fam in sorted(concept):
        pick = rng.sample(sorted(concept[fam], key=lambda r: r["id"]), min(quotas["concept_per_family"], len(concept[fam])))
        kept += pick
        drops["over_quota"] += len(concept[fam]) - len(pick)
    return kept, dict(drops)


def c1_row(rid: str, question: str, ans: Answer, complexity: str, doc: str, prompt, think_target: bool = False) -> dict:
    """One C1 row: S0's exact request (answer_closed_book filled with the question) and the Answer JSON. `reasoning` stays
    empty here; Task 3 fills it for the think_target rows, and qwen_format renders the turn (the teacher never writes markup)."""
    return {"id": f"c1/{rid}", "part": "C1", "complexity": complexity, "doc": doc, "question": question, "gold": ans.answer,
            "reasoning": "", "train_think": False,
            "think_target": think_target, "value_source": "none",   # shortcut: value stays null (null beats junk); upgrade with a per-family exact field
            "messages": [{"role": "user", "content": prompt.render(question=question)},
                         {"role": "assistant", "content": ans.model_dump_json()}]}


def build_c1(src: Path, out: Path, quotas: dict, reviews_dir: Path, pages_v3: frozenset = frozenset(), seed: int = 7) -> dict:
    """data/synth/c/c1_base.jsonl: curated prose + concept templates + made-up-game abstentions (no LLM). Clarify rows are
    left out: every agent prompt says "never clarify" in benchmark mode, so training them would teach disobedience."""
    from pokesage.synth import templates
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    kept, drops = curate_a(rows, reviews_dir, quotas, pages_v3, seed)
    p, rng = prompts.load("answer_closed_book"), random.Random(seed)
    think = {r["id"] for r in rng.sample([r for r in kept if r["model"] != "template" and r["complexity"] != "L1_atomic"],
                                         quotas["think_on"])}
    games = lambda r: [str(g) for g in (r["games"] if isinstance(r["games"], list) else [r["games"]])]  # noqa: E731
    out_rows = [c1_row(r["id"], r["question"], Answer(answer_type="answer", answer=r["answer"], game_assumed=games(r),
                                                    confidence="high"), r["complexity"], r["doc"], p, r["id"] in think)
                for r in kept]
    for i, (q, a) in enumerate(templates.abstain_rows(rng, quotas["abstain"])):
        out_rows.append(c1_row(f"abstain/{i}", q, Answer(answer_type="abstain", answer=a, confidence="medium"),
                               "L1_atomic", "synthetic:abstain", p))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as w:
        w.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    os.replace(tmp, out)
    return {"rows": len(out_rows), "think_target": len(think), "drops": drops,
            "by_part": dict(Counter("abstain" if r["doc"] == "synthetic:abstain" else "concept" if r["doc"] in CONCEPT else "prose"
                                    for r in out_rows))}


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1]), Path(sys.argv[2]))))

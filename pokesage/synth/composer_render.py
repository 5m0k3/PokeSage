"""R4 Task 7 (plans 37, 38): C3 rows. A kept C2 row (the teacher answered NaiveRAG's request from 7 sources) is re-shown the way
S2's composer sees evidence: the top 5 sources as chunk items E1..E5 (the order and ids NaiveRAG used, so citations stay
valid), rendered by `composer.render_evidence`, in the user message `Composer.compose` builds. The route comes from the code
rules (`route_rules` + `narrow_strategy`), not a model call. A row is dropped when its think or answer leans on E6/E7 or on
NaiveRAG-only rendering. `c3_select` then picks the 1,000 rows at 80% thinking-on / 20% thinking-off.

    python -m pokesage.synth.composer_render build [N]   # data/synth/c/c2.jsonl + retrieved.jsonl -> data/synth/c/c3.jsonl
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.agents.graph.composer import render_evidence
from pokesage.agents.graph.router import narrow_strategy, route_rules
from pokesage.agents.graph.state import EvidenceItem, Route
from pokesage.finetune import qwen_format

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "data" / "synth" / "c"
TOP = 5
BEYOND = re.compile(r"\bE(?:[6-9]|\d{2,})\b")
NAIVE_ONLY = re.compile(r"\(page:|Summary of the page", re.I)


def route_for(question: str, analyser=None) -> Route:
    """S2's route without the router's model call: the rules, then the strategy narrowing (benchmark mode)."""
    if analyser is None:
        from pokesage.tools.knowledge import retriever
        analyser = retriever().analyse
    q = analyser(question)
    return narrow_strategy(route_rules(question, q), question, q)


def evidence(contexts: list[dict]) -> list[EvidenceItem]:
    """The top 5 sources as S2 chunk items (content = header + root + text, as the knowledge tool returns a parent)."""
    return [EvidenceItem(id=f"E{i}", step_id="s1", kind="chunk", name=c["doc"], args={"parent_id": c.get("section_id", "")}, ok=True,
                         content=f"{c['header']}\n\n" + ((c["root"] + "\n\n") if c.get("root") else "") + c["text"])
            for i, c in enumerate(contexts[:TOP], 1)]


def request(question: str, contexts: list[dict], route: Route, mode: str = "benchmark") -> list[dict]:
    """[system, user] exactly as Composer.compose sends them (first draft, no critique)."""
    p = prompts.load("composer", pinned=settings.load("agents").prompts)
    user = (f"Question: {question}\nMode: {mode}\n"
            f"Route: intents={route.intents} games={route.games} gens={route.gens} game_dependent={route.game_dependent}\n\n"
            f"Evidence:\n{render_evidence(evidence(contexts))}")
    return [{"role": "system", "content": p.render()}, {"role": "user", "content": user}]


def to_composer(c2_row: dict, contexts: list[dict], question: str, route: Route) -> dict | None:
    """The C3 row for a kept C2 row, or None when it cannot be shown with 5 sources."""
    content = c2_row["messages"][-1]["content"]
    ans = Answer.model_validate_json(content)
    think = c2_row.get("reasoning", "")
    if BEYOND.search(think) or BEYOND.search(ans.answer) or NAIVE_ONLY.search(think):
        return None
    if any(c.strip("[] ").upper() not in {f"E{i}" for i in range(1, TOP + 1)} for c in ans.citations):
        return None
    return {**{k: v for k, v in c2_row.items() if k not in ("messages", "drop")}, "id": "c3/" + c2_row["id"].split("/", 1)[1], "part": "C3",
            "shape": "composer", "thinking": bool(c2_row["train_think"]), "tools": None,
            "messages": [*request(question, contexts, route), qwen_format.assistant_turn(think, None, content)]}


def c3_select(rows: list[dict], n: int = 1000, on_share: float = 0.8, seed: int = 7) -> list[dict]:
    """n rows at on_share thinking-on (fewer if a pool runs short; the other pool never fills the gap)."""
    rng = random.Random(seed)
    on, off = [r for r in rows if r["train_think"]], [r for r in rows if not r["train_think"]]
    k_on = min(len(on), round(n * on_share))
    k_off = min(len(off), round(k_on * (1 - on_share) / on_share))
    return rng.sample(on, k_on) + rng.sample(off, k_off)


def build(c2_file: Path, retrieved: Path, out: Path, n: int = 1000) -> dict:
    ctx = {r["id"]: r["contexts"] for r in map(json.loads, retrieved.open(encoding="utf-8"))}
    rows, dropped = [], 0
    for r in map(json.loads, c2_file.open(encoding="utf-8")):
        sid = r["id"].split("/", 1)[1]
        row = to_composer(r, ctx[sid], r["question"], route_for(r["question"]))
        rows.append(row) if row else None
        dropped += row is None
    picked = c3_select(rows, n)
    bad = [p for r in picked for p in qwen_format.check_row(r) if p != "heading_in_answer"]
    if bad:
        raise ValueError(f"C3 qwen_format violations: {sorted(set(bad))}")
    head_n = sum("heading_in_answer" in qwen_format.check_row(r) for r in picked)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    on = sum(r["train_think"] for r in picked)
    return {"c2_rows": len(rows) + dropped, "usable": len(rows), "dropped_e6_e7_or_render": dropped, "written": len(picked),
            "think_on": on, "think_off": len(picked) - on, "shortfall": max(0, n - len(picked)),
            "heading_in_answer_deferred_r5": head_n}


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "build":
        from pokesage.synth import teacher
        c2_dir = C / f"c2_{teacher.teacher('c2')[0]}"
        print(json.dumps(build(c2_dir / "c2.jsonl", C / "retrieved.jsonl", C / "c3.jsonl", int(sys.argv[2]) if len(sys.argv) > 2 else 1000)))

"""Systems the harness can run (roadmap 6). Each returns the answer contract plus a meta dict
(tokens_in, tokens_out, cost_usd, tool_calls, flags). M3: s0, naive_rag, naive_rag_slice (in
pokesage/agents/naive_rag.py); M4 s2a (pokesage/agents/react.py); M5 s2.

`oracle` and `null` check the harness itself (roadmap 6.4): the oracle answers from the gold and must score 100% on
code rows; null abstains and must score 0%.
"""

from __future__ import annotations

from typing import Protocol

from pokesage.agents.contract import Answer
from pokesage.eval import data


class System(Protocol):
    name: str

    def answer(self, row: dict) -> tuple[Answer, dict]: ...


def _a(text: str, value=None) -> Answer:
    return Answer(answer_type="answer", answer=text, value=value, confidence="high")


class Null:
    name = "null"

    def answer(self, row: dict) -> tuple[Answer, dict]:
        return Answer(answer_type="abstain", answer="I don't know.", confidence="low"), {}


class Oracle:
    name = "oracle"

    def answer(self, row: dict) -> tuple[Answer, dict]:
        s, g = row["stratum"], row.get("gold") or {}
        tg = (data.gold().get(row["id"]) or {}).get("gold") or {}
        if s == "skill_legality":
            how = ", ".join(g.get("methods") or [])
            return _a(f"Yes, by {how}." if g["legal"] else "No, it cannot.", "yes" if g["legal"] else "no"), {}
        if s in ("skill_multi_hop", "skill_multi_hop3", "skill_team"):
            v = g.get("value", g.get("answer", g.get("multiplier")))
            return _a(f"{v}", v), {}
        if s == "skill_clarify":
            return _a("; ".join(f"{', '.join(f'Gen {x}' for x in gens)}: {v}" for gens, v in g["runs"])), {}
        if s == "skill_walkthrough_next":
            return _a(f"Next is {g['next']}.", g["next"]), {}
        if s == "skill_damage":
            lo, hi = tg["percent"]
            return _a(f"{lo} - {hi}% of its HP."), {}
        if s in ("skill_stat",):
            return _a(str(tg["value"]), tg["value"]), {}
        if s == "skill_catch":
            return _a(f"{tg['percent']}%", tg["percent"]), {}
        if s == "skill_turn_order":
            speeds = ", ".join(f"{k} {v}" for k, v in tg["speeds"].items())
            return _a(f"{tg['first']} moves first ({tg['first_move']}); priority {tg['priorities']}; Speeds {speeds}.",
                      tg["first"]), {}
        if s == "skill_table_fact":
            return _a(", ".join(map(str, tg["values"]))), {}
        if s == "skill_version_fact":
            return _a(", ".join(map(str, g["values"]))), {}
        if s == "skill_damage_ko":
            return _a("Yes." if tg["ko_possible"] else "No.", "yes" if tg["ko_possible"] else "no"), {}
        return _a(row.get("answer") or ""), {}   # knowledge rows: the reference answer itself


def _lazy(module: str, name: str, **kw):
    def make():
        import importlib
        return getattr(importlib.import_module(f"pokesage.agents.{module}"), name)(**kw)
    return make


# factories, so importing the registry builds no model client or retriever
SYSTEMS = {"oracle": Oracle, "null": Null, "s0": _lazy("naive_rag", "ClosedBook"), "naive_rag": _lazy("naive_rag", "NaiveRAG"),
           "naive_rag_slice": _lazy("naive_rag", "NaiveRAG", exclude_held_out=True), "s2a": _lazy("react", "ReactAgent"),
           "s2": _lazy("graph.orchestrator", "S2")}

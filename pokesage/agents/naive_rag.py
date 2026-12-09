"""The two baselines of roadmap M3: S0 and NaiveRAG. Both make one model call (plus the client's one repair call)
and return the answer contract with a meta dict for the report.

S0 (`ClosedBook`): the agent model answers from its own knowledge. The floor.
NaiveRAG: one `Retriever.search(question)` with the shipped settings, the top parent sections rendered as evidence
E1..En, one call. The baseline the agentic systems must beat (gate G2).

Failures (roadmap 7, 10.1): the client retries transient errors; when it gives up, or the JSON is still invalid after
the repair call, the exception reaches the runner, which records the row as a failure (scored wrong, never a guess).
A refusal is a PolicyStop and stops the run. A search that lost one side goes on and flags the answer.
"""

from __future__ import annotations

from pokesage import settings, tracing
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.kb import games
from pokesage.llm.client import LLMReply, get_client
from pokesage.retrieval.retriever import render


def _prompt(name: str):
    return prompts.load(name, pinned=settings.load("agents").prompts)


def _meta(r: LLMReply, ans: Answer, n_sources: int) -> dict:
    valid = {f"E{i}" for i in range(1, n_sources + 1)}
    return {"tokens_in": r.usage.get("input_tokens", 0), "tokens_out": r.usage.get("output_tokens", 0),
            "reasoning_tokens": r.usage.get("reasoning_tokens", 0), "length_cutoffs": r.usage.get("length_cutoffs", 0),
            "cost_usd": r.cost_usd, "tool_calls": 0, "schema_first_try": not r.repaired, "repaired": r.repaired,
            # "[E1]" or "e1" name the same evidence; only an id that was never given is invalid
            "citations_valid": all(c.strip("[] ").upper() in valid for c in ans.citations)}


class _OneCall:
    name = ""
    prompt_name = ""

    def __init__(self, client=None):
        self.client = client or get_client("pokesage-agent")
        self.prompt = _prompt(self.prompt_name)
        self.models = {"pokesage-agent": f"{self.client.backend_name}/{self.client.model}"}
        self.prompts = [self.prompt.id]

    def _ask(self, row: dict, **values: str) -> tuple[Answer, LLMReply]:
        r = self.client.chat([{"role": "user", "content": self.prompt.render(**values)}], output=Answer,
                             prompt_id=self.prompt.id, node=self.name, question_id=row["id"])
        if r.parsed is None:
            raise ValueError(f"schema invalid after repair: {r.parse_error}")
        return r.parsed, r


class ClosedBook(_OneCall):
    name = "s0"
    prompt_name = "answer_closed_book"

    def answer(self, row: dict) -> tuple[Answer, dict]:
        ans, r = self._ask(row, question=row["question"])
        return ans, _meta(r, ans, 0)


class NaiveRAG(_OneCall):
    prompt_name = "answer_with_context"

    def __init__(self, client=None, retriever=None, exclude_held_out: bool = False):
        super().__init__(client)
        if retriever is None:
            from pokesage.tools.knowledge import retriever as shared   # the one cached Retriever per process
            retriever = shared()
        self.retriever = retriever
        # the abstention slice (roadmap 6.3): the held-out games' pages are kept out of retrieval
        self.excludes_held_out = exclude_held_out
        self.filters = {"exclude_games": sorted(games.FRESH_GAMES)} if exclude_held_out else None
        self.name = "naive_rag_slice" if exclude_held_out else "naive_rag"

    def answer(self, row: dict) -> tuple[Answer, dict]:
        with tracing.span("retrieve", kind="retriever", question_id=row["id"], input=row["question"]) as s:
            res = self.retriever.search(row["question"], self.filters)   # both sides down -> RuntimeError -> failure
            s.set(n_sources=len(res.contexts), degraded=res.degraded)
        sources = render(res.contexts, label="E") if res.contexts else "(no sources found)"
        ans, r = self._ask(row, sources=sources, question=row["question"])
        # a lost search side is kept on the answer, so the report can count degraded answers
        ans.flags = [*ans.flags, *(f"degraded:{d.split(':')[0]}" for d in res.degraded)]
        meta = _meta(r, ans, len(res.contexts))
        meta.update(n_sources=len(res.contexts), context_tokens=sum(c.get("tokens", 0) for c in res.contexts))
        return ans, meta

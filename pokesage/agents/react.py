"""S2a, the single ReAct agent of roadmap M4: one model in a loop with every M1 tool.

Each turn sends the conversation, the tools and the answer-contract schema together (mode A; the M4 probe showed
CommandCode and GPT-6 Luna accept both in one request). The model either calls tools or replies with the contract:
- tool calls run through the M1 `Runner` (argument validation, typed errors, the duplicate guard); each call gets an
  evidence id E1, E2… in call order, and its result goes back as a `tool` message;
- a reply without tool calls is the answer (the client validates it and makes one repair call if needed).

Budgets (configs/agents.yaml, roadmap 10.2) are the stop rule: tool calls (malformed ones count), model turns, and the
wall-clock fuse (checked before each turn, so a slow last call can overrun it). The tool budget is hit when
a call is refused, not when the last allowed call is made. When one runs out, one last call with tool_choice "none" forces an answer, flagged `budget_hit`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict

from pokesage import settings, tracing
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.cache.base import NullCache, cached_call, tool_key
from pokesage.llm.client import LLMReply, compose_model, get_client
from pokesage.tools.base import ToolResult

FORCE = "Budget reached: no more tools. Answer now from the evidence above, and say in the answer what is missing."


def spec(tool) -> dict:
    """An M1 tool as the client's tool spec."""
    return {"name": tool.name, "description": tool.description,
            "parameters": {k: v for k, v in tool.json_schema.items() if k != "title"}}


class ReactAgent:
    name = "s2a"

    def __init__(self, client=None, tools: dict | None = None, budgets=None):
        from pokesage.tools.registry import all_tools
        self.client = client or get_client("pokesage-agent")
        cfg = settings.agents_for(self.client.thinking, self.client.backend_name)
        self.tools = tools if tools is not None else all_tools()
        self.budgets = budgets or cfg.budgets
        self.prompt = prompts.load("react_agent", pinned=cfg.prompts)
        self.specs = [spec(t) for t in self.tools.values()]
        self.models = {"pokesage-agent": f"{self.client.backend_name}/{self.client.model}"}
        if compose_model():
            self.models["compose"] = f"{self.client.backend_name}/{compose_model()}"
        self.prompts = [self.prompt.id]
        self.cache = NullCache()   # the roadmap 10.3 hook: Phase 7 swaps in a real tool cache

    def answer(self, row: dict) -> tuple[Answer, dict]:
        from pokesage.tools.registry import Runner
        b, t0 = self.budgets, time.monotonic()
        runner = Runner(self.tools)
        msgs = [{"role": "system", "content": self.prompt.render()}, {"role": "user", "content": row["question"]}]
        meta = {"tokens_in": 0, "tokens_out": 0, "reasoning_tokens": 0, "length_cutoffs": 0, "cost_usd": 0.0, "tool_calls": 0, "tool_calls_ok": 0,
                "malformed_calls": 0, "turns": 0, "evidence": [], "truncated_results": 0, "budget": None}

        def ask(extra: dict | None = None) -> LLMReply:
            r = self.client.chat(msgs, tools=self.specs, output=Answer, prompt_id=self.prompt.id, node=self.name,
                                 question_id=row["id"], **(extra or {}))
            meta["turns"] += 1
            meta["tokens_in"] += r.usage.get("input_tokens", 0)
            meta["tokens_out"] += r.usage.get("output_tokens", 0)
            meta["reasoning_tokens"] += r.usage.get("reasoning_tokens", 0)
            meta["length_cutoffs"] += r.usage.get("length_cutoffs", 0)
            meta["cost_usd"] += r.cost_usd
            return r

        try:
            return self._loop(row, runner, msgs, meta, ask, t0)
        except Exception as e:   # a failed question keeps its turns, evidence and cost for the report
            e.meta = meta
            raise

    def _loop(self, row, runner, msgs, meta, ask, t0) -> tuple[Answer, dict]:
        b, final = self.budgets, None
        for _ in range(b.model_turns):
            if time.monotonic() - t0 > b.wall_clock_s:
                meta["budget"] = "wall_clock"
                break
            r = ask()
            if not r.tool_calls:
                final = r
                break
            msgs.append({"role": "assistant", "content": r.text or None, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw}}
                for c in r.tool_calls], **({"reasoning_content": r.reasoning} if r.reasoning else {})})
            refused = 0
            for c in r.tool_calls:
                content, ran = self._run(c, runner, meta, row)
                refused += not ran
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": content})
            if refused:   # the model wanted more calls than the budget allows: stop and force the answer
                meta["budget"] = "tool_calls"
                break
        else:
            meta["budget"] = "model_turns"
        cm = {"model": compose_model()} if compose_model() else {}
        if final is None:   # a budget ran out: one forced answer, no tools
            msgs.append({"role": "user", "content": FORCE})
            final = ask({"tool_choice": "none", **cm})
        elif cm:   # the hybrid (plan 29): the agent model stopped searching; the compose model writes the answer
            final = ask({"tool_choice": "none", **cm})
        if final.parsed is None:
            raise ValueError(f"schema invalid after repair: {final.parse_error}")
        ans = final.parsed
        if meta["budget"]:
            ans.flags = [*ans.flags, "budget_hit", f"budget:{meta['budget']}"]
        ids = {e["id"] for e in meta["evidence"]}
        meta.update(cost_usd=round(meta["cost_usd"], 8), schema_first_try=not final.repaired, repaired=final.repaired,
                    citations_valid=all(c.strip("[] ").upper() in ids for c in ans.citations))
        return ans, meta

    def _run(self, c, runner, meta: dict, row: dict) -> tuple[str, bool]:
        """One tool call -> (the `tool` message content as JSON, whether it ran). Every call the model makes counts
        against the budget, malformed ones included; calls past the budget are refused, not run."""
        if meta["tool_calls"] >= self.budgets.tool_calls:
            return json.dumps({"error": "budget", "message": "tool budget used up; answer now from the evidence"}), False
        meta["tool_calls"] += 1
        eid = f"E{meta['tool_calls']}"
        content, res, cut = run_tool(c, runner, eid, self.budgets.tool_result_chars, self.cache, row["id"])
        meta["malformed_calls"] += bool(c.error)
        meta["tool_calls_ok"] += res.ok
        meta["truncated_results"] += cut
        meta["evidence"].append({"id": eid, "tool": c.name, "args": c.arguments, "ok": res.ok, "error": res.error})
        return content, True


def run_tool(c, runner, eid: str, cap: int, cache, qid: str) -> tuple[str, ToolResult, bool]:
    """One tool call that is allowed to run -> (the `tool` message content as JSON, the result, whether it was cut).
    Shared by S2a and the S2 specialists so both see identical spans, malformed-call handling and truncation."""
    with tracing.span(f"tool {c.name}", kind="tool", question_id=qid, input=c.arguments or c.raw) as s:
        if c.error:   # arguments that were not valid JSON
            res = ToolResult(ok=False, error="bad_argument", message=c.error, source=c.name)
        else:
            res = cached_call(cache, tool_key(c.name, c.arguments, None),
                              lambda: runner.call(c.name, c.arguments, eid))
        s.set(ok=res.ok, error=res.error, evidence_id=eid)
    content = json.dumps({"evidence_id": eid, **asdict(res)}, ensure_ascii=False, default=str)
    cut = len(content) > cap
    if cut:
        # shortcut: a plain cut of the serialised result; revisit if the pilot cuts > 5% of results (plan 9)
        content = json.dumps({"evidence_id": eid, "ok": res.ok, "truncated": True,
                              "partial": content[:max(cap - 200, 0)]}, ensure_ascii=False)
    return content, res, cut

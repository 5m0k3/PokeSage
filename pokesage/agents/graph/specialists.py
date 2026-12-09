"""The four S2 workers (M5): data, calc, knowledge, strategist. Each is a short S2a-style loop over its own tool
subset, with its own call quota and at most `budgets.specialist_turns` model calls, ending in a typed SpecialistReport.
The orchestrator calls `run_specialist` once per plan step (possibly in parallel threads) with one shared Runner."""

from __future__ import annotations

import json

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.graph.state import BranchResult, EvidenceItem, Specialist, SpecialistReport, Step
from pokesage.agents.react import run_tool, spec
from pokesage.cache.base import NullCache
from pokesage.tools.base import ToolResult

# specialist -> (prompt name, tool names it may call)
SPECIALISTS: dict[Specialist, tuple[str, list[str]]] = {
    "data": ("data_agent", ["get_pokemon", "get_move", "can_learn", "get_learnset", "ability_legal",
                            "type_effectiveness", "where_to_find", "find_pokemon"]),
    "calc": ("calc_agent", ["damage_calc", "stat_value", "stat_ranges", "turn_order", "catch_probability",
                            "get_pokemon", "can_learn"]),
    "knowledge": ("knowledge_agent", ["search_knowledge", "walkthrough_next"]),
    "strategist": ("strategist", ["get_usage", "search_knowledge", "can_learn", "ability_legal", "get_pokemon",
                                  "type_effectiveness", "get_move"]),
}
FORCE = "Turn or call budget reached: no more tools. Give the report now from the evidence above, and say what is missing."
TOP_PARENTS = 5   # parents promoted per search: the named ones first, then rank order (score-loss plan C3: measured, N=5)


def run_specialist(kind: Specialist, step: Step, question: str, context: str, quota: int, runner, client, budgets,
                   qid: str) -> BranchResult:
    pname, names = SPECIALISTS[kind]
    prompt = prompts.load(pname, pinned=settings.load("agents").prompts)
    # the shared Runner holds every tool, so the subset is enforced here (and only offered to the model for the specs)
    specs = [spec(runner.tools[n]) for n in names if n in runner.tools]
    msgs = [{"role": "system", "content": prompt.render()},
            {"role": "user", "content": f"Question: {question}\n\nYour step ({step.id}): {step.goal}\n\n"
                                        f"Context:\n{context}\n\nTool call quota: {quota}."}]
    out = BranchResult(step_id=step.id, wave=0, items=[])
    cache, final, searches = NullCache(), None, []   # searches: (item, parents) pairs for the promotion pass
    for turn in range(budgets.specialist_turns):
        forced = out.budget_hit or turn == budgets.specialist_turns - 1
        r = client.chat(msgs, tools=specs, output=SpecialistReport, prompt_id=prompt.id, node=kind, question_id=qid,
                        **({"tool_choice": "none"} if forced else {}))
        out.turns += 1
        out.tokens_in += r.usage.get("input_tokens", 0)
        out.tokens_out += r.usage.get("output_tokens", 0)
        out.cost_usd += r.cost_usd
        if not r.tool_calls or forced:   # a tool call on the forced turn is just an invalid report
            final, out.budget_hit = r, out.budget_hit or forced
            break
        msgs.append({"role": "assistant", "content": r.text or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw}} for c in r.tool_calls],
            **({"reasoning_content": r.reasoning} if r.reasoning else {})})
        for c in r.tool_calls:
            if out.calls >= quota:   # refused, not run, not counted; the next call is the forced report
                out.budget_hit = True
                content = json.dumps({"error": "budget", "message": "tool budget used up; answer now from the evidence"})
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": content})
                continue
            out.calls += 1
            eid = f"{step.id}.{out.calls}"
            if c.name not in names:
                res = ToolResult(ok=False, error="bad_argument", message=f"unknown tool {c.name!r} for the {kind} agent",
                                 hint=f"tools: {', '.join(names)}", source=c.name)
                content = json.dumps({"evidence_id": eid, **res.__dict__}, ensure_ascii=False, default=str)
                cut = False
            else:
                content, res, cut = run_tool(c, runner, eid, budgets.tool_result_chars, cache, qid)
            out.calls_ok += res.ok
            out.malformed += bool(c.error)
            out.truncated += cut
            item = EvidenceItem(id=eid, step_id=step.id, kind="tool", name=c.name, args=c.arguments or {},
                                content=content, ok=res.ok, error=res.error)
            out.items.append(item)
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": content})
            if c.name == "search_knowledge" and res.ok and isinstance(res.data, dict):
                searches.append((item, res.data.get("parents") or []))
        if out.budget_hit:
            msgs.append({"role": "user", "content": FORCE})
    out.report = final.parsed if final is not None else None
    wanted = set(out.report.promote) if out.report and out.report.promote else None
    for item, parents in searches:   # promotion: named parents first, rank-order fill to TOP_PARENTS; raw search item stays out
        item.promoted = False
        # named ids that match nothing here (the model may cite evidence ids) just add nothing: pure rank order
        named = [p for p in parents if wanted and p["parent_id"] in wanted]
        rest = [p for p in parents if p not in named]
        for p in named + rest[:max(0, TOP_PARENTS - len(named))]:
            out.items.append(EvidenceItem(id=f"{step.id}.{len(out.items) + 1}", step_id=step.id, kind="chunk",
                                          name=p["doc"], args={"parent_id": p["parent_id"]}, ok=True,
                                          content=f"{p['header']}\n\n{p['text']}"))
    out.cost_usd = round(out.cost_usd, 8)
    return out

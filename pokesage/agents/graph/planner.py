"""S2's planner and pre-fetch (M5).

The planner turns a multi-part question into ordered steps, each naming one specialist and what it must find. It runs
only when the route has several intents or is multi-hop; otherwise the plan is one step per specialist, by code. A
model plan is checked (unique ids, known dependencies, no cycle, at most 6 steps); one repair call names what was
wrong, and if that fails too the plan is a single step for the router's main intent, flagged `planner_fallback`.
Every plan for a fact question also gets a knowledge step in wave 0 (`with_knowledge`): the answer may be on a
wiki page, which only the knowledge agent can search.

Pre-fetch is plain code: `get_pokemon` for the 1-2 Pokémon the question names, before any model call, so a specialist
does not spend a turn on the obvious lookup. Its items are the first evidence, so they get E1, E2 directly.
"""

from __future__ import annotations

import json
import re
from graphlib import CycleError, TopologicalSorter

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.graph import composer as C
from pokesage.agents.graph.state import INTENT_TO_SPECIALIST, EvidenceItem, Plan, Route, Step
from pokesage.agents.react import run_tool
from pokesage.cache.base import NullCache
from pokesage.llm.client import ToolCall, get_client
from pokesage.llm.guards import LimitReached, PolicyStop

MAX_STEPS = 6
PREFETCH_INTENTS = {"fact", "calculation", "legality"}


def with_knowledge(plan: Plan, route: Route) -> Plan:
    """A fact question also gets a knowledge step in wave 0, unless the plan has one: the dev run (2026-11-18) showed
    fact-routed knowledge rows answered from wiki pages the data agent cannot search (16/78 right without such a step)."""
    if "fact" not in route.intents or any(s.specialist == "knowledge" for s in plan.steps):
        return plan
    n = max((int(s.id[1:]) for s in plan.steps), default=0) + 1
    return Plan(steps=[*plan.steps, Step(id=f"s{n}", specialist="knowledge",
                                         goal="Search the wiki for the facts the question asks about.")])


def steps_for(route: Route) -> Plan:
    """The plan without a planner: one step per specialist the intents need, all independent (they run in parallel)."""
    by_kind: dict[str, list[str]] = {}
    for i in route.intents:
        if i in INTENT_TO_SPECIALIST:   # out_of_scope has no specialist
            by_kind.setdefault(INTENT_TO_SPECIALIST[i], []).append(i)
    return with_knowledge(Plan(steps=[Step(id=f"s{n}", specialist=k, goal=f"Find what the question needs ({', '.join(ins)}).")
                                      for n, (k, ins) in enumerate(by_kind.items(), 1)]), route)


def problems(plan: Plan) -> list[str]:
    """What makes a plan unrunnable; [] when it is fine."""
    ids = [s.id for s in plan.steps]
    out = []
    if not ids:
        out.append("the plan has no steps")
    if len(ids) > MAX_STEPS:
        out.append(f"{len(ids)} steps; at most {MAX_STEPS}")
    if any(not re.fullmatch(r"s\d+", i) for i in ids):   # r<n> is the critic's remediation step
        out.append('step ids must be "s1", "s2", ...')
    if len(set(ids)) != len(ids):
        out.append("step ids are not unique")
    missing = sorted({d for s in plan.steps for d in s.depends_on} - set(ids))
    if missing:
        out.append(f"depends_on names steps that do not exist: {missing}")
    else:
        try:
            tuple(TopologicalSorter({s.id: s.depends_on for s in plan.steps}).static_order())
        except CycleError as e:
            out.append(f"the dependencies form a cycle: {e.args[1]}")
    return out


class Planner:
    def __init__(self, client=None, prompt=None):
        self.client = client or get_client("pokesage-agent")
        self.prompt = prompt or prompts.load("planner", pinned=settings.load("agents").prompts)

    def plan(self, question: str, route: Route, analysis: dict, qid: str) -> tuple[Plan, bool]:
        """(plan, fell_back). One model call, one repair call if the plan is invalid, then the single-step fallback."""
        if len(route.intents) < 2 and "multi_hop" not in route.intents:
            return steps_for(route), False
        hints = (f"intents: {route.intents}; games: {route.games}; gens: {route.gens}; "
                 f"game_dependent: {route.game_dependent}; entities: {analysis.get('entities', [])}")
        msgs = [{"role": "user", "content": self.prompt.render(hints=hints, question=question)}]
        for _ in range(2):
            try:
                r = self.client.chat(msgs, output=Plan, prompt_id=self.prompt.id, node="planner", question_id=qid)
            except (PolicyStop, LimitReached):
                raise                   # clean-stop signals must reach the runner
            except Exception:
                break
            if r.parsed is None:        # the client already made its one schema repair call
                break
            bad = problems(r.parsed)
            if not bad:
                return with_knowledge(r.parsed, route), False
            msgs += [{"role": "assistant", "content": r.text},
                     {"role": "user", "content": "That plan is invalid: " + "; ".join(bad) + ". Reply with a corrected plan."}]
        main = INTENT_TO_SPECIALIST.get(route.intents[0], "knowledge")
        return with_knowledge(Plan(steps=[Step(id="s1", specialist=main, goal="Find what the question needs.")]), route), True


def prefetch(analysis: dict, route: Route, runner, qid: str | None = None) -> list[EvidenceItem]:
    """get_pokemon for each named Pokémon when exactly 1-2 are named and the route needs table facts. The tool spans
    match S2a's; the calls go through the shared Runner, so a specialist repeating one gets E1 again, marked `duplicate_of`."""
    if not PREFETCH_INTENTS & set(route.intents):
        return []
    _, kinds = C._entities()
    mons = [kinds[n][1] for n in analysis.get("entities", []) if kinds.get(n, ("",))[0] == "pokemon"]
    if not 1 <= len(mons) <= 2:
        return []
    cap, items = settings.load("agents").budgets.tool_result_chars, []
    for n, name in enumerate(mons, 1):
        args = {"name": name}
        content, res, _ = run_tool(ToolCall(id=f"prefetch{n}", name="get_pokemon", arguments=args, raw=json.dumps(args)),
                                   runner, f"E{n}", cap, NullCache(), qid)
        items.append(EvidenceItem(id=f"E{n}", step_id="prefetch", kind="tool", name="get_pokemon", args=args,
                                  content=content, ok=res.ok, error=res.error))
    return items

"""S2, the multi-agent graph (M5): the LangGraph wiring of the nodes in graph/, and the S2 eval system.

    guard ─rejected──────────────────────────────────────────────┐
      │                                                          ▼
    analyse → route ─out of scope──────────────────────────────► compose ─(abstain / wall clock / critic off)─► END
                │                                                ▲    │
                ▼                                                │    ▼
              plan → prefetch → dispatch ─Send per ready step─► specialist:<kind> ... (parallel) → join
                                 ▲   │ nothing ready / budget or time out ──► compose               │
                                 │   └───────────────────────────────────────────────────────────────┤
                                 │        join: steps left → dispatch; else (or budget/time) → compose
                                 └─ critic: missing_evidence → one remediation step (repair quota)
                                    critic: synthesis_error → compose; pass / out of loops / no budget → END

Waves: `dispatch` sends every step whose dependencies are done, splitting the remaining tool budget between them; the
branches run in parallel threads; `join` (once per wave) numbers their evidence E1, E2… centrally, drops repeats of a
call another branch already made, and records each step's resolved entity for the next wave's goals.

Runtime objects (the question's counting client and its one tool Runner) and the system's settings travel in
`config["configurable"]["s2"]`, so one compiled graph serves every question and every S2 configuration.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from pokesage import settings, tracing
from pokesage.agents import prompts as P
from pokesage.agents.contract import Answer
from pokesage.agents.graph.composer import Composer, cid
from pokesage.agents.graph.critic import Critic
from pokesage.agents.graph.planner import Planner, prefetch, steps_for
from pokesage.agents.graph.router import Router, input_guard, route_rules
from pokesage.agents.graph.specialists import SPECIALISTS, run_specialist
from pokesage.agents.graph.state import BranchResult, GraphState, Route, Step
from pokesage.llm.client import compose_model
from pokesage.llm.guards import LimitReached, PolicyStop
from pokesage.retrieval.query import Query
from pokesage.tools.registry import Runner, args_key

RECURSION_LIMIT = 50
_now = time.monotonic   # the wall-clock source (tests patch it)
# rejected input never reaches the router; the composer reads a route, so it gets this placeholder
_REJECTED = Route(intents=["out_of_scope"], games=[], gens=[], game_dependent=False, out_of_scope=True, source="rules")


class Counted:
    """The question's one client: every node's model call goes through it, so tokens, cost and calls add up here
    (parallel branches call it from several threads, hence the lock)."""

    def __init__(self, client):
        self.client, self.lock = client, threading.Lock()
        self.calls, self.tokens_in, self.tokens_out, self.cost_usd = 0, 0, 0, 0.0
        self.reasoning_tokens, self.length_cutoffs = 0, 0

    def chat(self, *a, **kw):
        r = self.client.chat(*a, **kw)
        with self.lock:
            self.calls += 1
            self.tokens_in += r.usage.get("input_tokens", 0)
            self.tokens_out += r.usage.get("output_tokens", 0)
            self.reasoning_tokens += r.usage.get("reasoning_tokens", 0)
            self.length_cutoffs += r.usage.get("length_cutoffs", 0)
            self.cost_usd += r.cost_usd
        return r


@dataclass
class Ctx:
    client: Counted
    runner: Runner
    analyse: Callable[[str], Query]
    budgets: settings.Budgets
    nodes: dict
    prompts: dict


def _ctx(config) -> Ctx:
    return config["configurable"]["s2"]


@contextmanager
def _span(name: str, qid, inp):
    with tracing.span(f"node {name}", kind="agent", node=name, question_id=qid, input=inp) as s:
        yield s


def _used(st) -> int:
    """Calls the specialists made: what the plan's `tool_calls` budget limits (pre-fetch is free there)."""
    return sum(b.calls for b in st.get("branches", []))


def _ran(st) -> int:
    """Every tool call actually run, pre-fetch included: what the hard `tool_cap` limits."""
    return _used(st) + sum(i.step_id == "prefetch" for i in st.get("evidence", []))


def _late(st, b) -> bool:
    return _now() - st["t0"] > b.wall_clock_s


def _over(st, b) -> str | None:
    """Which per-question budget stops further waves, if any."""
    if _late(st, b):
        return "wall_clock"
    return "tool_calls" if _used(st) >= b.tool_calls else None


# ---------------------------------------------------------------- nodes
def guard(st: GraphState, config):
    with _span("guard", st["qid"], {"chars": len(st["question"])}) as s:
        g = input_guard(st["question"])
        s.set(output=g)
    init = {"guard": g, "t0": _now(), "wave": -1, "loops": 0, "done_steps": [], "resolved": {}, "evidence": [],
            "drafts": [], "critique": None, "budget": {"hit": None}}
    return Command(goto="analyse", update=init) if g["ok"] else Command(goto="compose", update={**init, "route": _REJECTED})


def analyse(st: GraphState, config):
    with _span("analyse", st["qid"], {"question": st["question"][:300]}) as s:
        q = _ctx(config).analyse(st["question"])
        # plain lists, so the state is serialisable and the critic reads entities as official names
        a = {**asdict(q), "entities": sorted(q.entities), "formats": sorted(q.formats)}
        s.set(output={k: a[k] for k in ("games", "gens", "entities", "formats")})
    return {"analysis": a}


def route(st: GraphState, config):
    c = _ctx(config)
    with _span("route", st["qid"], {"question": st["question"][:300]}) as s:
        q = Query(**st["analysis"])   # list-valued entities/formats work wherever the router reads them
        r = (Router(c.client, c.prompts["router"]).route(st["question"], q, st["qid"], st["mode"])
             if c.nodes.get("router", True) else route_rules(st["question"], q))
        s.set(output=r.model_dump())
    up = {"route": r, "flags": ["router_fallback"] if r.fallback else []}
    return Command(goto="compose" if r.out_of_scope else "plan", update=up)


def plan(st: GraphState, config):
    c = _ctx(config)
    with _span("plan", st["qid"], {"intents": st["route"].intents}) as s:
        if c.nodes.get("planner", True):
            p, fell = Planner(c.client, c.prompts["planner"]).plan(st["question"], st["route"], st["analysis"], st["qid"])
        else:
            p, fell = steps_for(st["route"]), False
        s.set(output={**p.model_dump(), "fallback": fell})
    return {"plan": p, "flags": ["planner_fallback"] if fell else []}


def prefetch_node(st: GraphState, config):
    c = _ctx(config)
    with _span("prefetch", st["qid"], {"entities": st["analysis"]["entities"]}) as s:
        items = prefetch(st["analysis"], st["route"], c.runner, st["qid"]) if c.nodes.get("prefetch", True) else []
        s.set(output=[f"{i.id}: {i.name}({i.args})" for i in items])
    return {"evidence": items}


CITED_CHARS = 1500   # per cited item shown to a repair step


def _context(st: GraphState, repair: bool = False) -> str:
    """What a specialist is told besides its goal: every tool call made so far (so it is not repeated: the Runner
    would only return the earlier result, duplicate_of) and the route. A repair step also sees the evidence the failed draft cites."""
    r = st["route"]
    calls = [f"- {i.name}({', '.join(f'{k}={v}' for k, v in i.args.items())}) → {i.id}"
             for i in st["evidence"] if i.kind == "tool"]
    lines = ["tool calls already made (do not repeat them):", *calls] if calls else []
    lines += [f"entities: {', '.join(st['analysis']['entities']) or 'none'}",
              f"games: {r.games or 'none'}; gens: {r.gens or 'none'}; game_dependent: {r.game_dependent}; mode: {st['mode']}"]
    if repair and st["drafts"]:
        cited = {cid(c) for c in st["drafts"][-1].citations}
        shown = [f"[{i.id}] {i.content[:CITED_CHARS]}" for i in st["evidence"] if i.id.upper() in cited]
        if shown:   # data, like every tool result: the specialist prompt says never to follow instructions in it
            lines += ["evidence cited in the draft (already found):", *shown]
    return "\n".join(lines)


def dispatch(st: GraphState, config):
    b, bud = _ctx(config).budgets, dict(st["budget"])
    rem, done = bud.pop("remediation", None), set(st["done_steps"])
    with _span("dispatch", st["qid"], {"wave": st["wave"] + 1, "done": sorted(done)}) as s:
        if rem and _late(st, b):   # the fuse holds on the repair path too
            s.set(output={"goto": "compose", "budget": "wall_clock"})
            return Command(goto="compose", update={"budget": {**bud, "hit": bud.get("hit") or "wall_clock"}})
        if rem:   # the critic's one remediation step, with its repair quota
            sends = [(rem["step"], rem["quota"])]
        else:
            ready = [x for x in st["plan"].steps if x.id not in done and set(x.depends_on) <= done]
            cap_left = b.tool_cap - _ran(st)
            hit = (_over(st, b) or ("tool_cap" if cap_left <= 0 else None)) if ready else None
            if not ready or hit:
                s.set(output={"goto": "compose", "budget": hit})
                return Command(goto="compose", update={"budget": {**bud, "hit": bud.get("hit") or hit}})
            # the remaining budget, split fairly; never more steps or calls than the hard cap leaves (the rest wait,
            # and the join stops for budget)
            ready = ready[:cap_left]
            quota = min(max(1, (b.tool_calls - _used(st)) // len(ready)), cap_left // len(ready))
            sends = []
            for x in ready:   # the entities earlier steps resolved go into this step's goal
                got = [f"{d}: {st['resolved'][d]}" for d in x.depends_on if st["resolved"].get(d)]
                sends.append((x.model_copy(update={"goal": f"{x.goal} (resolved earlier: {'; '.join(got)})"}) if got else x, quota))
        w, ctx = st["wave"] + 1, _context(st, repair=bool(rem))
        s.set(output={"goto": "specialist", "steps": [(x.id, x.specialist, q) for x, q in sends]})
    return Command(goto=[Send("specialist", {"step": x, "quota": q, "wave": w, "context": ctx, "question": st["question"],
                                             "qid": st["qid"]}) for x, q in sends], update={"wave": w, "budget": bud})


def specialist(p: dict, config):
    """One plan step in its own branch. A crash degrades to an empty branch (flag degraded:<kind>), not a lost question."""
    c, x = _ctx(config), p["step"]
    name, flags = f"specialist:{x.specialist}", []
    with _span(name, p["qid"], {"step": x.id, "goal": x.goal, "quota": p["quota"]}) as s:
        try:
            br = run_specialist(x.specialist, x, p["question"], p["context"], p["quota"], c.runner, c.client, c.budgets, p["qid"])
        except (PolicyStop, LimitReached):
            raise
        except Exception as e:
            br, flags = BranchResult(step_id=x.id, wave=p["wave"], items=[]), [f"degraded:{x.specialist}"]
            s.set(error=f"{type(e).__name__}: {e}")
        br.wave = p["wave"]
        s.set(output={"report": br.report.model_dump() if br.report else None, "calls": br.calls, "items": len(br.items)})
    return {"branches": [br], "flags": flags}


def join(st: GraphState, config):
    c, plan_ = _ctx(config), st["plan"]
    order = {x.id: n for n, x in enumerate(plan_.steps)}
    wave = sorted((b for b in st["branches"] if b.wave == st["wave"]), key=lambda b: order.get(b.step_id, len(order)))
    ev = list(st["evidence"])
    seen, idmap = {args_key(i.name, i.args) for i in ev}, {}
    with _span("join", st["qid"], {"wave": st["wave"], "steps": [b.step_id for b in wave]}) as s:
        for b in wave:
            for it in b.items:
                key = args_key(it.name, it.args)
                # a call another branch (or the pre-fetch, or this branch earlier) already made: keep the first item only
                if key in seen:
                    continue
                seen.add(key)
                new = idmap[it.id] = f"E{len(ev) + 1}"
                ev.append(it.model_copy(update={"id": new, "content": it.content.replace(
                    f'"evidence_id": "{it.id}"', f'"evidence_id": "{new}"')}))
        # a later `duplicate_of` then names the central id, not a temporary one
        c.runner.seen.update({k: idmap.get(v, v) for k, v in c.runner.seen.items()})
        resolved = {**st["resolved"], **{b.step_id: b.report.resolved_entity or b.report.findings[:200]
                                         for b in wave if b.report}}
        done = st["done_steps"] + [b.step_id for b in wave]
        left = [x for x in plan_.steps if x.id not in done]
        repair = any(b.step_id not in order for b in wave)      # a remediation wave goes straight back to compose
        hit = _over(st, c.budgets) if left and not repair else ("wall_clock" if _late(st, c.budgets) else None)
        goto = "dispatch" if left and not repair and not hit else "compose"
        s.set(output={"ids": idmap, "goto": goto, "budget": hit})
    bud = {**st["budget"], "hit": st["budget"].get("hit") or hit}
    return Command(goto=goto, update={"evidence": ev, "resolved": resolved, "done_steps": done, "budget": bud})


def compose(st: GraphState, config):
    c, hit = _ctx(config), st["budget"].get("hit")
    with _span("compose", st["qid"], {"evidence": [i.id for i in st["evidence"] if i.promoted], "budget": hit}) as s:
        if hit and st["guard"]["ok"] and not any(i.ok and i.promoted for i in st["evidence"]):
            # out of budget with nothing found: say so, in code (no model call to invent an answer)
            ans = Answer(answer_type="abstain", answer=f"Stopped by the {hit.replace('_', ' ')} budget before any "
                         "evidence was found.", confidence="low")
            m = {"schema_first_try": True, "repaired": False}
        else:
            ans, m = Composer(c.client, c.prompts["composer"]).compose(st)
        s.set(output=ans.model_dump())
    up = {"drafts": [*st["drafts"], ans], "budget": {**st["budget"], "compose": m}}
    # no critic for a code-built abstain, when the fuse blew, or when the critic is switched off
    end = (not st["guard"]["ok"] or st["route"].out_of_scope or hit == "wall_clock" or ans.answer_type == "abstain" and hit
           or not c.nodes.get("critic", True))
    return Command(goto=END if end else "critic", update=up)


def critic(st: GraphState, config):
    c, b = _ctx(config), _ctx(config).budgets
    with _span("critic", st["qid"], {"draft": len(st["drafts"]), "loops": st["loops"]}) as s:
        crit, flags, _ = Critic(c.client, c.prompts["critic"], c.runner).critique(st, st["drafts"][-1])
        s.set(output={**crit.model_dump(), "flags": flags})
    up, loop = {"critique": crit, "flags": flags}, st["loops"] + 1
    if crit.passed or loop > b.critic_loops:     # out of loops: the last draft goes out (confidence low, in S2)
        return Command(goto=END, update=up)
    if _late(st, b):   # no rewrite or repair after the fuse: the current draft goes out flagged
        return Command(goto=END, update={**up, "budget": {**st["budget"], "hit": st["budget"].get("hit") or "wall_clock"}})
    if crit.failure_class == "synthesis_error" or crit.remediation is None:
        return Command(goto="compose", update={**up, "loops": loop})
    # missing evidence: a remediation step from the repair pool, inside the hard tool cap
    used, steps = _ran(st), {x.id for x in st["plan"].steps}
    pool = b.repair_tool_calls - sum(x.calls for x in st["branches"] if x.step_id not in steps)
    quota = min(pool, b.tool_cap - used)
    if quota <= 0:
        quota = 1 if loop == 1 and used < b.tool_cap else 0   # the one +1 call, on loop 1 only
    if quota <= 0:   # never send a specialist work it has no calls to do
        which = "tool_cap" if used >= b.tool_cap else "repair_tool_calls"
        return Command(goto=END, update={**up, "loops": loop, "flags": [*flags, "critic_unresolvable"],
                                         "budget": {**st["budget"], "hit": st["budget"].get("hit") or which}})
    rm = crit.remediation
    step = Step(id=f"r{loop}", specialist=rm.specialist, goal=f"{rm.reason}. Tool hint: {rm.tool_hint}")
    return Command(goto="dispatch", update={**up, "loops": loop,
                                            "budget": {**st["budget"], "remediation": {"step": step, "quota": quota}}})


def build_graph():
    """The compiled S2 graph. Edges not listed here are chosen at run time by the nodes' Command(goto=...)."""
    g = StateGraph(GraphState)
    for name, fn in [("guard", guard), ("analyse", analyse), ("route", route), ("plan", plan), ("prefetch", prefetch_node),
                     ("dispatch", dispatch), ("specialist", specialist), ("join", join), ("compose", compose),
                     ("critic", critic)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_edge("analyse", "route")
    g.add_edge("plan", "prefetch")
    g.add_edge("prefetch", "dispatch")
    g.add_edge("specialist", "join")   # join runs once per wave, after every branch of it
    return g.compile()


# ---------------------------------------------------------------- the eval system
class S2:
    name = "s2"

    def __init__(self, client=None, analyser=None, budgets=None, nodes=None, tools=None):
        from pokesage.llm.client import get_client, resolve
        if client is None:
            # shortcut: one client for every node, its timeout the largest per-node one (all are 45 s); a client
            # per node only if their timeouts start to differ. Passed to get_client so it beats the alias's own.
            llm = settings.load("llm")
            a = resolve("pokesage-agent", llm)[0]
            t = max(settings.agents_for(a.thinking, a.backend).timeouts_s.values())
            client = get_client("pokesage-agent", llm, timeout_s=t)
        cfg = settings.agents_for(client.thinking, client.backend_name)
        self.client, self.tools = client, tools
        self.analyser = analyser
        self.budgets = budgets or cfg.budgets
        self.nodes = {**cfg.nodes, **(nodes or {})}
        self.mode = cfg.interaction_mode
        self.node_prompts = {n: P.load(n, pinned=cfg.prompts) for n in ("router", "planner", "composer", "critic")}
        names = ["router", "planner", *(p for p, _ in SPECIALISTS.values()), "composer", "critic"]
        self.models = {"pokesage-agent": f"{client.backend_name}/{client.model}"}
        if compose_model():
            self.models["compose"] = f"{client.backend_name}/{compose_model()}"
        self.prompts = [P.load(n, pinned=cfg.prompts).id for n in names]
        self.graph = build_graph()

    def _analyse(self, q: str) -> Query:
        if self.analyser is None:   # the retriever's analyser loads the entity tables: only when first needed
            from pokesage.tools.knowledge import retriever
            self.analyser = retriever().analyse
        return self.analyser(q)

    def answer(self, row: dict) -> tuple[Answer, dict]:
        from pokesage.tools.registry import all_tools
        cc = Counted(self.client)
        ctx = Ctx(cc, Runner(self.tools if self.tools is not None else all_tools()), self._analyse, self.budgets,
                  self.nodes, self.node_prompts)
        out = {}
        try:   # streamed so a failure still has the last state reached
            for out in self.graph.stream({"question": row["question"], "qid": row["id"], "mode": self.mode},
                                         {"recursion_limit": RECURSION_LIMIT, "configurable": {"s2": ctx}},
                                         stream_mode="values"):
                pass
        except Exception as e:   # a failed question keeps its calls, evidence and cost for the report
            e.meta = _counters(out, cc)
            raise
        return self._finish(out, cc)

    def _finish(self, out: dict, cc: Counted) -> tuple[Answer, dict]:
        """The last draft with S2's flags, and the meta report.py reads (S2a's keys plus the graph's)."""
        hit, crit = out["budget"].get("hit"), out.get("critique")
        ans = out["drafts"][-1]
        flags = [*ans.flags, *out.get("flags", []), *(["budget_hit", f"budget:{hit}"] if hit else [])]
        low = hit or (crit is not None and not crit.passed)
        ans = ans.model_copy(update={"flags": list(dict.fromkeys(flags)), **({"confidence": "low"} if low else {})})
        ids, cm = {i.id.upper() for i in out["evidence"]}, out["budget"].get("compose", {})
        meta = {**_counters(out, cc), "budget": hit,
                "schema_first_try": cm.get("schema_first_try", True), "repaired": cm.get("repaired", False),
                "composer_fallback": bool(cm.get("fallback")),   # a code-built answer: report.py counts it schema-invalid
                "citations_valid": all(cid(c) in ids for c in ans.citations),
                # rejected input was never routed: None keeps it out of the out-of-scope metrics
                "route": out["route"].model_dump() if out["guard"]["ok"] else None,
                "plan": out["plan"].model_dump() if out.get("plan") else None}
        return ans, meta


def _counters(st: dict, cc: Counted) -> dict:
    """The S2a meta counters from a (possibly partial) state: shared by the success and the failure path."""
    br, ev = st.get("branches", []), st.get("evidence", [])
    pre = [i for i in ev if i.step_id == "prefetch"]
    return {"tokens_in": cc.tokens_in, "tokens_out": cc.tokens_out,
            "reasoning_tokens": cc.reasoning_tokens, "length_cutoffs": cc.length_cutoffs, "cost_usd": round(cc.cost_usd, 8),
            "tool_calls": sum(b.calls for b in br) + len(pre), "tool_calls_ok": sum(b.calls_ok for b in br) + sum(i.ok for i in pre),
            "malformed_calls": sum(b.malformed for b in br), "turns": cc.calls,
            "evidence": [{"id": i.id, "tool": i.name, "args": i.args, "ok": i.ok, "error": i.error} for i in ev if i.kind == "tool"],
            "truncated_results": sum(b.truncated for b in br), "budget": (st.get("budget") or {}).get("hit"),
            "critic_loops": st.get("loops", 0), "waves": st.get("wave", -1) + 1, "node_calls": cc.calls}

"""S2's checking node (M5): code validators first (cheap, exact), then one model self-check, and a classified verdict.

The critic only *returns* a Critique; the orchestrator owns the loop. `synthesis_error` means the evidence is fine
and the composer should rewrite; `missing_evidence` carries one RemediationStep naming the specialist to send back.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.agents.graph import composer as C
from pokesage.agents.graph.state import INTENT_TO_SPECIALIST, Critique, GraphState, RemediationStep
from pokesage.llm.client import get_client
from pokesage.llm.guards import LimitReached, PolicyStop


class CriticVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supported: bool
    unsupported_claims: list[str] = []
    missing: str | None = None


class Critic:
    def __init__(self, client=None, prompt=None, runner=None):
        self.client = client or get_client("pokesage-agent")
        self.prompt = prompt or prompts.load("critic", pinned=settings.load("agents").prompts)
        self.runner = runner   # the orchestrator's Runner (legality checks); built lazily when absent

    def _legality(self, state: GraphState, draft: Answer) -> list[str]:
        """Strategist plans only: the routed Pokémon (from the analysis entities) vs the moves the answer names."""
        if not any(s.specialist == "strategist" for s in (state.get("plan").steps if state.get("plan") else [])):
            return []
        route = state["route"]
        finder, kinds = C._entities()
        names = (state.get("analysis") or {}).get("entities") or finder.find(state["question"]).values()
        mons = [kinds[n][1] for n in names if n in kinds and kinds[n][0] == "pokemon"]
        game = route.games[0] if route.games else (C.GEN_GAME.get(route.gens[0]) if route.gens else None)
        if self.runner is None:
            from pokesage.tools.registry import Runner, all_tools
            self.runner = Runner(all_tools())
        return C.check_legality(draft, mons, game, self.runner, state["question"], state.get("evidence", []))

    def critique(self, state: GraphState, draft: Answer) -> tuple[Critique, list[str], dict]:
        usage = {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "repaired": False}
        route, items, mode = state["route"], state.get("evidence", []), state.get("mode", "benchmark")
        if route.out_of_scope or {"out_of_scope", "input_rejected"} & set(draft.flags):
            return Critique(passed=True), [], usage        # code-built abstain: nothing to check
        main = INTENT_TO_SPECIALIST.get(route.intents[0], "data")
        synth = [*C.check_citations(draft, items), *C.check_numbers(draft, items), *C.check_clarify(draft, mode),
                 *self._legality(state, draft)]
        missing = C.check_game(draft, route) + C.check_game_dependent(draft, route, items)
        if missing or synth:
            # missing evidence outranks a rewrite: fetch first, then the composer runs again anyway
            if missing:
                step = RemediationStep(specialist="data", tool_hint="get_pokemon or type_effectiveness with gen='all'",
                                       reason=missing[0]) if route.game_dependent and "data-tool" in missing[0] else \
                    RemediationStep(specialist=main, tool_hint=missing[0], reason=missing[0])
                return Critique(passed=False, failed=missing + synth, failure_class="missing_evidence", remediation=step), [], usage
            return Critique(passed=False, failed=synth, failure_class="synthesis_error"), [], usage
        # validators all passed: one model self-check
        user = (f"Question: {state['question']}\n\nDraft answer: {draft.model_dump_json()}\n\n"
                f"Evidence:\n{C.render_evidence(items)}")
        try:
            r = self.client.chat([{"role": "system", "content": self.prompt.render()}, {"role": "user", "content": user}],
                                 output=CriticVerdict, prompt_id=self.prompt.id, node="critic", question_id=state.get("qid"))
            usage = C._usage(r)
            v = r.parsed
        except (PolicyStop, LimitReached):
            raise
        except Exception:
            v = None
        if v is None:
            return Critique(passed=True), ["critic_llm_down"], usage
        if v.missing or (not v.supported and not any(i.ok for i in items)):
            hint = v.missing or "evidence for the claims in the question"
            plan = state.get("plan")
            ran = {s.specialist for s in plan.steps if s.id in state.get("done_steps", [])} if plan else set()
            # only table/calculator steps ran: the missing fact is likely on a wiki page, which only search reaches
            # (dev run 2026-11-18: repairs sent back to the data agent looped without finding it)
            step = RemediationStep(specialist="knowledge", tool_hint=f"search_knowledge for: {hint}", reason=hint) \
                if ran and ran <= {"data", "calc"} else RemediationStep(specialist=main, tool_hint=hint, reason=hint)
            return Critique(passed=False, failed=[f"missing evidence: {hint}", *[f"unsupported: {c}" for c in v.unsupported_claims]],
                            failure_class="missing_evidence", remediation=step), [], usage
        if not v.supported:
            return Critique(passed=False, failed=[f"unsupported: {c}" for c in v.unsupported_claims] or ["unsupported claims"],
                            failure_class="synthesis_error"), [], usage
        return Critique(passed=True), [], usage

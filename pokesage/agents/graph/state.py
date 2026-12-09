"""The one typed "clipboard" every S2 node reads and writes (M5 plan). Pydantic models cross node boundaries (and
are what the LLM is asked for); GraphState is the LangGraph channel set. Fields without a reducer are overwritten
by the node that owns them; `branches` and `flags` use operator.add so parallel branches can append safely."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from pokesage.agents.contract import Answer

Intent = Literal["fact", "legality", "multi_hop", "calculation", "walkthrough", "strategy", "mechanic",
                 "knowledge", "out_of_scope"]
Specialist = Literal["data", "calc", "knowledge", "strategist"]

# out_of_scope has no specialist on purpose: nothing runs for it, the composer declines.
INTENT_TO_SPECIALIST: dict[Intent, Specialist] = {
    "fact": "data", "legality": "data", "multi_hop": "data", "calculation": "calc",
    "walkthrough": "knowledge", "mechanic": "knowledge", "knowledge": "knowledge", "strategy": "strategist"}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Route(_M):
    """Router output: what kind of question, which games/gens it names, and whether it needs a clarification."""
    intents: list[Intent] = Field(min_length=1)   # empty from the model = a schema failure -> router fallback
    games: list[str]
    gens: list[int]
    game_dependent: bool
    out_of_scope: bool
    source: Literal["rules", "llm"]
    confident: bool = True
    fallback: bool = False        # True when the router failed and a default route was used


class Step(_M):
    id: str
    specialist: Specialist
    goal: str
    depends_on: list[str] = []


class Plan(_M):
    steps: list[Step]


class EvidenceItem(_M):
    """One tool result or retrieved chunk. `promoted` False keeps it out of the composer's view."""
    id: str
    step_id: str
    kind: Literal["tool", "chunk"]
    name: str
    args: dict
    content: str
    ok: bool
    error: str | None = None
    promoted: bool = True


class SpecialistReport(_M):
    findings: str
    resolved_entity: str | None = None
    promote: list[str] = []       # parent ids (parent_id values from search_knowledge results) the composer should see


class RemediationStep(_M):
    specialist: Specialist
    tool_hint: str
    reason: str


class Critique(_M):
    passed: bool
    failed: list[str] = []
    failure_class: Literal["synthesis_error", "missing_evidence"] | None = None
    remediation: RemediationStep | None = None


@dataclass
class BranchResult:
    """What one specialist branch hands back; evidence ids are temporary until the merge node renumbers them."""
    step_id: str
    wave: int
    items: list[EvidenceItem]
    report: SpecialistReport | None = None
    calls: int = 0
    calls_ok: int = 0
    malformed: int = 0
    truncated: int = 0
    turns: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    budget_hit: bool = False


class GraphState(TypedDict, total=False):
    question: str
    qid: str
    mode: str
    guard: dict
    analysis: dict
    route: Route
    plan: Plan
    wave: int
    done_steps: list[str]
    resolved: dict[str, str]
    evidence: list[EvidenceItem]
    branches: Annotated[list[BranchResult], operator.add]
    flags: Annotated[list[str], operator.add]
    drafts: list[Answer]
    critique: Critique | None
    loops: int
    budget: dict
    t0: float

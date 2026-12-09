"""The answer contract every system returns, S0 to S2 (roadmap section 2). Code graders read `value`, the judge
reads `answer`. ANSWER_SCHEMA is what the model is asked for (structured output, or in the prompt)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from pokesage.llm.client import strict_schema


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer_type: Literal["answer", "clarify", "abstain"]
    answer: str
    value: float | str | list[str] | None = None   # number, list or short text for code grading
    game_assumed: list[str] = []
    assumptions: list[str] = []
    citations: list[str] = []                        # evidence ids, e.g. "E3"
    confidence: Literal["high", "medium", "low"]
    flags: list[str] = []                            # e.g. "budget_hit", "degraded:dense"


ANSWER_SCHEMA = strict_schema(Answer)

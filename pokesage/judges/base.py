"""The Judge interface (roadmap 3.1 / 6.2): ProgrammaticJudge and LLMJudge implement it in M2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass
class Verdict:
    label: Literal["correct", "partially_correct", "incorrect"]
    abstained: bool = False
    false_premise_corrected: bool | None = None
    reason: str = ""
    grader: str = ""   # "programmatic", or the judge's prompt identity and model
    lenient: bool | None = None   # code rows: the lenient grade beside the strict `label` (roadmap 6.1)


class Judge(Protocol):
    def grade(self, row: dict, answer: dict) -> Verdict: ...

"""ProgrammaticJudge (roadmap 6.2, first rung of the ladder): the code graders behind the Judge interface."""

from __future__ import annotations

from pokesage.agents.contract import Answer
from pokesage.eval.graders import grade
from pokesage.judges.base import Verdict


class ProgrammaticJudge:
    def __init__(self, gold: dict[str, dict], errata: dict[str, dict], mode: str = "benchmark"):
        self.gold, self.errata, self.mode = gold, errata, mode   # gold: id -> gold_tools.jsonl row

    def grade(self, row: dict, answer: Answer) -> Verdict:
        g = grade(row, answer, (self.gold.get(row["id"]) or {}).get("gold"), self.errata.get(row["id"]), self.mode)
        return Verdict(label="correct" if g.strict else "incorrect", abstained=answer.answer_type == "abstain",
                       reason=g.reason, grader="programmatic", lenient=g.lenient)

"""LLMJudge (roadmap 6.2): grades knowledge answers against the reference with the `pokesage-judge` model.

The judge sees the question, the evidence, the reference answer and the answer to grade, never which system wrote
it. Verdicts are cached by (row id, answer hash, judge model, prompt identity, order), so re-grading is free.
`order` puts the reference or the answer first, for the swap-order bias check.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.cache.base import Cache, _h, cached_call
from pokesage.judges.base import Verdict


class JudgeOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["correct", "partially_correct", "incorrect"]
    abstained: bool
    false_premise_corrected: bool | None
    reason: str


# The row's `premise` is a flag ("false" | "true" | None), never the premise text. 1.0.0 printed the bare flag under
# "False premise in the question", so a true-premise row read as a false one (R3 E4, 2026-11-26).
PREMISE = {"false": "The question rests on a FALSE premise. A correct answer points out that it is false "
                    "(the evidence shows what is actually true).",
           "true": "The question states a surprising but TRUE premise. A correct answer confirms it; it must not "
                   "'correct' it."}


class LLMJudge:
    def __init__(self, client, cache: Cache, order: Literal["gold_first", "answer_first"] = "gold_first",
                 model_id: str | None = None):
        self.client, self.cache, self.order = client, cache, order
        self.model = model_id or client.model
        self.prompt = prompts.load("judge", pinned=settings.load("agents").prompts)

    def grade(self, row: dict, answer: Answer) -> Verdict:
        sha = hashlib.sha256(answer.answer.encode()).hexdigest()[:16]
        key = "judge:" + _h([row["id"], sha, self.model, self.prompt.id, self.order])
        out = cached_call(self.cache, key, lambda: self._ask(row, answer))
        return Verdict(**out, grader=f"{self.prompt.id} {self.model} {self.order}")

    def _ask(self, row: dict, answer: Answer) -> dict:
        gold = f"Reference answer:\n{row.get('answer') or ''}\n"
        ans = f"Answer to grade:\n{answer.answer}\n"
        a, b = (gold, ans) if self.order == "gold_first" else (ans, gold)
        text = self.prompt.render(question=row["question"], evidence=row.get("evidence") or "(none)",
                                  premise=PREMISE.get(str(row.get("premise")).lower(), "(none)"), block_a=a, block_b=b)
        r = self.client.chat([{"role": "user", "content": text}], output=JudgeOut, prompt_id=self.prompt.id,
                             node="judge", question_id=row["id"])
        if r.parsed is None:
            raise ValueError(f"judge reply did not parse: {r.parse_error}")
        return r.parsed.model_dump()

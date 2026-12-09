"""ReplayLLM: answers from a recorded run's trace.jsonl (roadmap 10.6 "replay tests"). Every LLM span keeps, per
request sent (the call and any repair), the request's hash and the raw response. A replayed request with the same
hash gets the same response, so parsing and control-flow regressions show up without calling a model. An
unrecorded request is an error, never a guess."""

from __future__ import annotations

import json
from pathlib import Path

from pokesage.llm.client import BaseClient, body_hash


class ReplayLLM(BaseClient):
    backend_name = "replay"

    def __init__(self, trace: Path, model: str = "replay", **kw) -> None:
        super().__init__(model=model, base_delay=0, **kw)
        self.responses: dict[str, list[dict]] = {}
        for line in Path(trace).open(encoding="utf-8"):
            for send in json.loads(line)["attrs"].get("sends") or []:
                self.responses.setdefault(send["hash"], []).append(send["response"])

    def _send(self, body: dict) -> dict:
        h = body_hash(body)
        if not self.responses.get(h):
            raise KeyError(f"no recorded response for request {h[:12]}")
        return self.responses[h].pop(0)

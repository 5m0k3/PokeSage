"""FakeLLM: scripted replies for tests (roadmap 10.6). It runs through BaseClient, so a test exercises the same
span, ledger, parse, repair and policy-stop code as a live call; only the network is replaced."""

from __future__ import annotations

import json
from typing import Any, Callable

from pokesage.llm.client import BaseClient


def reply(content: str = "", tool_calls: list[dict] | None = None, finish: str = "stop",
          prompt_tokens: int = 10, completion_tokens: int = 5, **msg: Any) -> dict:
    """An OpenAI-style response dict. tool_calls: [{"name": ..., "arguments": dict or raw str}]."""
    tcs = [{"id": f"call_{i}", "type": "function",
            "function": {"name": t["name"], "arguments": t["arguments"] if isinstance(t["arguments"], str)
                         else json.dumps(t["arguments"])}} for i, t in enumerate(tool_calls or [])]
    return {"model": "fake", "choices": [{"finish_reason": finish, "message": {
        "role": "assistant", "content": content, "tool_calls": tcs or None, **msg}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}}


class FakeLLM(BaseClient):
    """script: response dicts (see reply()), exceptions to raise, or callables body -> dict, used in order."""
    backend_name = "fake"

    def __init__(self, script: list[dict | Exception | Callable[[dict], dict]], model: str = "fake-model", **kw) -> None:
        super().__init__(model=model, base_delay=0, **kw)
        self.script = list(script)
        self.calls: list[dict] = []   # every request body sent

    def _send(self, body: dict) -> dict:
        self.calls.append(body)
        if not self.script:
            raise AssertionError("FakeLLM script exhausted")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(body) if callable(step) else step

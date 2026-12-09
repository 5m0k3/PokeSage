"""The Tool interface (roadmap 3.1 / 5.2). A tool never raises into the agent: every failure is a typed result
that goes into the evidence as-is. The tools themselves arrive in M1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

ToolError = Literal["not_found", "bad_argument", "unsupported_game", "service_down"]


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: ToolError | None = None
    message: str = ""             # human-readable detail for an error
    hint: str = ""                # e.g. "did you mean: Landorus-Therian, Landorus?" (roadmap 5.2)
    data_version: str | None = None
    source: str | None = None     # the table or file the answer came from
    duplicate_of: str | None = None   # an exact repeat of this evidence id's call: the same result is returned again


class Tool(Protocol):
    name: str
    json_schema: dict             # the arguments the model may pass (OpenAI function "parameters")

    def run(self, args: dict) -> ToolResult: ...

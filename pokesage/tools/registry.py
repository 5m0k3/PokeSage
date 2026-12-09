"""How a tool is defined and run (roadmap 5.2, 5.3, 10.1).

- A tool is a function plus a pydantic model of its arguments. The model gives the JSON schema the agent sees
  (`json_schema`) and validates what the agent sends back, so a bad call becomes `bad_argument`, never an exception.
- A tool function returns `(data, source)` or raises `ToolFail(error, message, hint)`. `FnTool.run` turns both into a
  `ToolResult`; any other exception becomes `service_down` with the message, so nothing escapes into the agent.
- `Runner` holds one question's calls: the same tool with the same (folded) arguments a second time returns
  the first call's result again, marked `duplicate_of` the earlier evidence id, instead of running again (small models
  retry calls verbatim; they get the answer, not an empty error).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, ValidationError

from pokesage.tools.base import ToolError, ToolResult


class Args(BaseModel):
    """Base for tool argument models: unknown keys are an error the agent is told about."""
    model_config = ConfigDict(extra="forbid")


class ToolFail(Exception):
    def __init__(self, error: ToolError, message: str = "", hint: str = ""):
        super().__init__(message)
        self.error, self.message, self.hint = error, message, hint


def _version() -> str | None:
    try:
        from pokesage.kb import duck
        return duck.version()
    except Exception:   # no database (formula-only use): results carry no data version
        return None


@dataclass
class FnTool:
    name: str
    description: str
    args: type[Args]
    fn: Callable[[Any], tuple[Any, str]]
    uses_data: bool = True   # False for pure formulas: no data_version

    @property
    def json_schema(self) -> dict:
        return self.args.model_json_schema()

    def openai(self) -> dict:
        """The tool as an OpenAI `tools` entry."""
        schema = {k: v for k, v in self.json_schema.items() if k != "title"}
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": schema}}

    def run(self, args: dict) -> ToolResult:
        try:
            parsed = _validate_decoding(self.args, args or {})
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'args'}: {x['msg']}" for x in e.errors())
            return ToolResult(ok=False, error="bad_argument", message=msg, source=self.name)
        try:
            data, source = self.fn(parsed)
        except ToolFail as f:
            return ToolResult(ok=False, error=f.error, message=f.message, hint=f.hint, source=self.name)
        except Exception as e:  # a tool bug must not crash the agent; it shows up in the evidence and the trace
            return ToolResult(ok=False, error="service_down", message=f"{type(e).__name__}: {e}", source=self.name)
        return ToolResult(ok=True, data=data, data_version=_version() if self.uses_data else None, source=source)


def _decoded(v):
    """A string holding a JSON object or array -> that object, else the value unchanged."""
    if isinstance(v, str) and v.lstrip()[:1] in ("{", "["):
        try:
            d = json.loads(v)
            return d if isinstance(d, (dict, list)) else v
        except ValueError:
            return v
    return v


def _validate_decoding(model: type[BaseModel], args: dict) -> BaseModel:
    """Validate; if that fails, retry once with stringified JSON objects decoded. Small models send nested objects
    as JSON text (Qwen 3.5 9B: every damage_calc and turn_order call, S2a 2026-11-20). Valid input never takes the
    retry, and a retry that still fails reports the original error."""
    try:
        return model.model_validate(args)
    except ValidationError:
        fixed = {k: _decoded(v) for k, v in args.items()}
        if fixed == args:
            raise
        try:
            return model.model_validate(fixed)
        except ValidationError:
            pass
        return model.model_validate(args)   # re-raise the original error


def args_key(name: str, args: dict) -> str:
    """(tool, arguments) with strings folded, so "Dugtrio" and "dugtrio" count as the same call."""
    from pokesage.tools.normalize import fold

    def norm(v):
        if isinstance(v, str):
            return fold(v)
        if isinstance(v, dict):
            return {k: norm(x) for k, x in sorted(v.items())}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v
    return name + json.dumps(norm(args or {}), sort_keys=True)


@dataclass
class Runner:
    """One question's tool calls: looks tools up by name and blocks exact repeats."""
    tools: dict[str, FnTool]
    seen: dict[str, str] = field(default_factory=dict)   # args_key -> evidence id of the first call
    first: dict[str, ToolResult] = field(default_factory=dict)   # args_key -> the first call's result

    def call(self, name: str, args: dict, evidence_id: str | None = None) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error="bad_argument", message=f"unknown tool {name!r}",
                              hint=f"tools: {', '.join(sorted(self.tools))}")
        key = args_key(name, args)
        if key in self.seen:
            # a repeat from another thread may arrive before the first call stored its result: run it again (a read-only lookup)
            return replace(self.first.get(key) or tool.run(args), duplicate_of=self.seen[key])
        self.seen[key] = evidence_id or f"call{len(self.seen) + 1}"
        self.first[key] = tool.run(args)
        return self.first[key]


def all_tools() -> dict[str, FnTool]:
    """Every M1 tool by name."""
    from pokesage.tools import calc, data, formulas, knowledge
    tools = [*data.TOOLS, *formulas.TOOLS, *calc.TOOLS, *knowledge.TOOLS]
    return {t.name: t for t in tools}

"""The model client every agent uses (roadmap 3.1, 3.2). Agent code names only an alias ("pokesage-agent");
configs/llm.yaml maps it to a backend and model, so moving to the fine-tuned model is a config change.

BaseClient does everything that must be the same for every backend: the policy stop, the spending guard, one
trace span per call, the cost ledger, tool-call parsing, JSON parsing and one repair call. A backend only sends
an OpenAI-style request and returns the OpenAI-style response dict (`_send`). Backends: OpenAICompatClient
(CommandCode, vLLM), FakeLLM (scripted, for tests), ReplayLLM (recorded calls).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from pokesage import settings
from pokesage.llm import guards
from pokesage.tracing import current_run, span

JSON_OBJ = re.compile(r"\{.*\}", re.S)  # some models fence or preamble the JSON
THINK = re.compile(r"^\s*<think>(?:.*?</think>|.*$)\s*", re.S)  # leading reasoning block, closed or cut off


def strip_think(text: str) -> str:
    """The answer without a leading <think>…</think> block (a server without a reasoning parser leaves it in
    content). An unclosed block (cut by max_tokens) leaves nothing: its words are reasoning, never an answer
    or a refusal."""
    return THINK.sub("", text, count=1)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None   # None when the model's arguments were not valid JSON
    raw: str = ""
    error: str | None = None


@dataclass
class LLMReply:
    text: str
    reasoning: str = ""             # the model's reasoning text (vLLM `reasoning`, OpenRouter `reasoning_content`), kept for traces
    tool_calls: list[ToolCall] = field(default_factory=list)
    parsed: Any = None             # the validated `output` model instance, when one was asked for
    parse_error: str | None = None  # why the reply did not validate (after the repair call, if any)
    repaired: bool = False          # the first reply was invalid and a repair call fixed it
    usage: dict = field(default_factory=dict)  # input_tokens, output_tokens, cached_tokens, reasoning_tokens
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str | None = None
    prompt_id: str | None = None
    thinking: bool = False
    retries: int = 0
    metrics: dict | None = None          # vLLM --enable-per-request-metrics: queue / TTFT / decode times of this request
    metrics_repair: dict | None = None   # the repair call's, kept apart (two requests, not one)


class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None, output: type[BaseModel] | None = None, *,
             prompt_id: str | None = None, node: str | None = None, thinking: bool | None = None,
             question_id: str | None = None, **params: Any) -> LLMReply: ...


def strict_schema(model: type[BaseModel]) -> dict:
    """A pydantic model's JSON schema in the form strict structured output wants: every property required, no
    extra keys, no defaults or titles."""
    def fix(s: dict) -> dict:
        if s.get("type") == "object" and "properties" in s:
            s["required"] = list(s["properties"])
            s["additionalProperties"] = False
            for p in s["properties"].values():
                fix(p)
        for k in ("default", "title"):
            s.pop(k, None)
        for p in s.get("anyOf", []):
            fix(p)
        if isinstance(s.get("items"), dict):
            fix(s["items"])
        for d in s.get("$defs", {}).values():
            fix(d)
        return s
    return fix(model.model_json_schema())


def messages_hash(messages: list[dict], tools: list[dict] | None, schema: dict | None) -> str:
    return hashlib.sha256(json.dumps([messages, tools, schema], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def body_hash(body: dict) -> str:
    """The identity of one request, without the model id (a replay may run under another model name)."""
    return hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "model"}, sort_keys=True,
                                     ensure_ascii=False, default=str).encode()).hexdigest()


def _system_note(messages: list[dict], note: str) -> list[dict]:
    """The note joins the leading system message (or becomes one). Qwen3.5's chat template, which vLLM applies, rejects
    a system message anywhere but first ("System message must be at the beginning": every S2a row on the M7 box,
    2026-11-22); OpenRouter's providers had accepted a trailing one."""
    if messages and messages[0]["role"] == "system":
        return [{**messages[0], "content": messages[0]["content"] + "\n\n" + note}, *messages[1:]]
    return [{"role": "system", "content": note}, *messages]


def _tool_specs(tools: list[dict]) -> list[dict]:
    """[{name, description, parameters}] -> the OpenAI `tools` field."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t["parameters"]}} for t in tools]


# thinking-off sampling, as bench.sh's agent() sends it for a thinking-off run (Qwen card; presence 1.5 from plan 23)
OFF_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}


class BaseClient:
    backend_name = "base"
    tool_mode = "native"
    structured = "json_schema"

    def __init__(self, model: str, rates: dict | None = None, caps: dict | None = None, thinking: bool = False,
                 thinking_on: dict | None = None, thinking_off: dict | None = None, max_tokens: int = 4096,
                 max_retries: int = 2, base_delay: float = 1.0, alias: str = "", extra_body: dict | None = None,
                 schema_with_tools: str = "response_format", sampling: dict | None = None,
                 echo_reasoning: bool = False, thinking_budget: int | None = None,
                 node_thinking: dict | None = None) -> None:
        if guards.banned(model):
            raise ValueError(f"model '{model}' is banned from automation (CLAUDE.md: no Claude in scripts)")
        self.model, self.rates, self.caps, self.alias = model, rates or {}, caps or {}, alias or model
        self.thinking, self.thinking_on, self.thinking_off = thinking, thinking_on or {}, thinking_off or {}
        self.max_tokens, self.max_retries, self.base_delay = max_tokens, max_retries, base_delay
        self.extra_body = extra_body or {}   # backend-wide fields (OpenRouter provider routing), under the thinking dict
        self.schema_with_tools = schema_with_tools   # "prompt": no response_format while a tool call is possible
        self.sampling = sampling or {}   # in the body, not SDK kwargs: top_k is not an OpenAI SDK parameter
        self.echo_reasoning = echo_reasoning   # else history reasoning is dropped: served Qwen history has none
        self.thinking_budget, self.node_thinking = thinking_budget, node_thinking or {}
        self._history: list | None = None   # account-wide spend, read once, then our own calls appended

    # ---- the one method a backend implements
    def _send(self, body: dict) -> dict:
        raise NotImplementedError

    # ---- guards
    def _guard(self) -> None:
        if guards.STOP_FILE.exists():
            raise guards.PolicyStop(f"{guards.STOP_FILE} exists: a policy event is unresolved. Read it, then delete it.")
        if cap := self.caps.get("cap_usd"):
            used = guards.spend_since(self.caps["cap_since"], self.caps["cap_backends"])
            if used >= cap:
                raise guards.LimitReached(f"spend cap: ${used:.2f} spent since {self.caps['cap_since']:%Y-%m-%d %H:%M} UTC of "
                                          f"our ${cap:.2f} cap (configs/llm.yaml spend_cap)")
        if self.caps.get("window_usd") or self.caps.get("week_usd"):
            if self._history is None:
                self._history = guards.account_spend()
            why = guards.window_block(self._history, self.backend_name, self.caps, datetime.now(timezone.utc))
            if why:
                raise guards.LimitReached(why)

    def _ledger(self, reply: LLMReply) -> None:
        if not reply.cost_usd:
            return
        now = datetime.now(timezone.utc)
        run = current_run()
        path = (run.dir if run else guards.RUNS / "no-run") / "ledger.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": now.isoformat(), "provider": self.backend_name, "model": self.model,
                                "cost_usd": reply.cost_usd, **reply.usage}) + "\n")
        if self._history is not None:
            self._history.append((now, self.backend_name, reply.cost_usd))
        guards.meter_add(self.backend_name, reply.cost_usd, now)

    def _stop(self, err: guards.PolicyStop, messages: list[dict], node: str | None) -> None:
        guards.write_stop({"backend": self.backend_name, "model": self.model, "alias": self.alias, "node": node,
                           "run": getattr(current_run(), "run_id", None)},
                          err, json.dumps(messages, ensure_ascii=False, indent=1))

    # ---- the call
    def chat(self, messages: list[dict], tools: list[dict] | None = None, output: type[BaseModel] | None = None, *,
             prompt_id: str | None = None, node: str | None = None, thinking: bool | None = None,
             question_id: str | None = None, repair: bool = True, **params: Any) -> LLMReply:
        if thinking is None and node in self.node_thinking:
            thinking = self.node_thinking[node]
            if self.thinking and not thinking:   # a node switched off gets the thinking-off settings (bench.sh agent())
                params = {"max_tokens": 4096, "extra_body": dict(OFF_SAMPLING), **params}
        thinking = self.thinking if thinking is None else thinking
        if not self.echo_reasoning:   # agents keep each turn's reasoning; only an echo alias sends it back
            messages = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
        schema = strict_schema(output) if output else None
        with span(f"llm {node or self.alias}", kind="generation", node=node, model=params.get("model") or self.model,
                  backend=self.backend_name, alias=self.alias, prompt=prompt_id, thinking=thinking,
                  question_id=question_id, messages_hash=messages_hash(messages, tools, schema),
                  input=messages) as s:
            sends: list[dict] = []  # every request body hash and raw response, for ReplayLLM
            try:
                reply = self._call(messages, tools, schema, thinking, params, sends)
                # a turn that calls tools is not the final answer yet: only a reply without tool calls must match
                # `output` (unless tools were forbidden: then a tool call is just an invalid answer)
                if output is not None and (not reply.tool_calls or params.get("tool_choice") == "none"):
                    self._validate(reply, output, messages, tools, schema, thinking, params, repair, sends)
            except guards.PolicyStop as e:
                self._stop(e, messages, node)
                raise
            reply.prompt_id = prompt_id
            # counted from every response sent, so a repair call that hit the cap counts too
            reply.usage["length_cutoffs"] = sum(x["response"]["choices"][0].get("finish_reason") == "length"
                                                for x in sends if x["response"].get("choices"))
            s.set(output={"text": reply.text, "reasoning": reply.reasoning, "tool_calls": [t.__dict__ for t in reply.tool_calls]},
                  finish_reason=reply.finish_reason, latency_ms=round(reply.latency_ms, 1), cost_usd=reply.cost_usd,
                  input_tokens=reply.usage.get("input_tokens", 0), output_tokens=reply.usage.get("output_tokens", 0),
                  reasoning_tokens=reply.usage.get("reasoning_tokens", 0), retries=reply.retries,
                  **({} if reply.usage.get("cached_tokens") is None else {"cached_tokens": reply.usage["cached_tokens"]}),
                  repaired=reply.repaired, parse_error=reply.parse_error,
                  tool_call_errors=sum(t.error is not None for t in reply.tool_calls), sends=sends,
                  vllm_metrics=reply.metrics,
                  **({"vllm_metrics_repair": reply.metrics_repair} if reply.metrics_repair else {}))
        return reply

    def _body(self, messages, tools, schema, thinking, params) -> dict:
        body = {"model": self.model, "messages": list(messages), "max_tokens": params.pop("max_tokens", self.max_tokens),
                **params}
        if tools:
            if self.tool_mode != "native":
                raise NotImplementedError("prompted tool calls: build PromptedToolAdapter (roadmap 3.2) if needed")
            body["tools"] = _tool_specs(tools)
        if schema is not None:
            # a provider that enforces response_format by constrained decoding makes a tool call impossible
            # (Qwen on DeepInfra: 0 tool calls in the S2a pilot, 2026-11-20); then the schema rides in the prompt
            # while tools are on offer, and _validate still checks (and repairs) the final answer
            if tools and self.schema_with_tools == "prompt" and params.get("tool_choice") != "none":
                body["messages"] = _system_note(body["messages"],
                                                "When you give your final answer (no tool call), return JSON (and nothing else) "
                                                "matching exactly this schema:\n" + json.dumps(schema, ensure_ascii=False))
            elif self.structured == "json_schema":
                body["response_format"] = {"type": "json_schema",
                                           "json_schema": {"name": "output", "strict": True, "schema": schema}}
            else:  # the schema rides in the prompt; JSON mode keeps the shape
                body["messages"] = _system_note(body["messages"], "Return JSON (and nothing else) matching exactly "
                                                "this schema:\n" + json.dumps(schema, ensure_ascii=False))
                body["response_format"] = {"type": "json_object"}
        extra = {**self.extra_body, **self.sampling, **(self.thinking_on if thinking else self.thinking_off),
                 **({"thinking_token_budget": self.thinking_budget} if thinking and self.thinking_budget else {})}
        if extra:
            body["extra_body"] = {**extra, **body.get("extra_body", {})}
        return body

    def _call(self, messages, tools, schema, thinking, params, sends: list) -> LLMReply:
        """One request, with back-off and jitter on transient errors (at most max_retries)."""
        self._guard()
        body = self._body(messages, tools, schema, thinking, dict(params))
        retries = 0
        while True:
            t0 = time.perf_counter()
            try:
                data = self._send(body)
                break
            except guards.PolicyStop:
                raise
            except guards.LimitReached:
                raise
            except Exception as e:
                if not getattr(e, "transient", False) or retries >= self.max_retries:
                    raise
                retries += 1
                time.sleep(self.base_delay * 2 ** (retries - 1) * (0.5 + _jitter()))
        sends.append({"hash": body_hash(body), "response": data})
        # refusal wording in a reply that skipped the tools is checked here only when no schema was asked for; with a
        # schema, _validate checks the text that fails to parse (a valid answer saying "cannot provide" is no refusal)
        reply = self._reply(data, (time.perf_counter() - t0) * 1000, thinking, tools is not None and schema is None)
        reply.retries = retries
        self._ledger(reply)
        return reply

    def _reply(self, data: dict, latency_ms: float, thinking: bool, wanted_tools: bool) -> LLMReply:
        if data.get("error"):
            raise guards.classify(200, json.dumps(data["error"]))
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        if ch.get("finish_reason") == "content_filter":   # a provider's filter: a full stop everywhere
            raise guards.PolicyStop(f"moderation refusal (finish={ch.get('finish_reason')}): {json.dumps(ch)}")
        if msg.get("refusal"):
            raise guards.refusal(f"moderation refusal (finish={ch.get('finish_reason')}): {json.dumps(ch)}")
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or ""
            try:
                args, err = json.loads(raw) if raw.strip() else {}, None
                if not isinstance(args, dict):
                    args, err = None, "arguments are not a JSON object"
            except json.JSONDecodeError as e:
                args, err = None, f"bad JSON arguments: {e}"
            calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""), arguments=args, raw=raw, error=err))
        text = strip_think((msg.get("content") or "").strip())
        if wanted_tools and not calls and _refused(text):
            raise guards.refusal(f"model refused (finish={ch.get('finish_reason')}): {json.dumps(ch)}")
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0),
                 # None = not reported (vLLM without --enable-prompt-tokens-details): not the same as a 0% hit
                 "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                 "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0}
        # a teacher may put its thinking in content (no reasoning parser): kept as reasoning, not lost (R2)
        lead = re.match(r"\s*<think>(.*?)</think>", msg.get("content") or "", re.S)
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or (lead.group(1).strip() if lead else "")
        return LLMReply(text=text, reasoning=reasoning, tool_calls=calls, usage=usage, cost_usd=u.get("cost") or guards.cost_usd(u, self.rates),  # OpenRouter reports cost
                        latency_ms=latency_ms, model=data.get("model") or self.model,
                        finish_reason=ch.get("finish_reason"), thinking=thinking, metrics=data.get("metrics"))

    def _validate(self, reply, output, messages, tools, schema, thinking, params, repair, sends) -> None:
        err = _parse_into(reply, output)
        if err is None:
            return
        if _refused(reply.text):  # no valid JSON and refusal wording: the project's full stop
            raise guards.refusal(f"model refused (finish={reply.finish_reason}): {reply.text}")
        if not repair:
            reply.parse_error = err
            return
        fix = [*messages, {"role": "assistant", "content": reply.text,
                           **({"reasoning_content": reply.reasoning} if self.echo_reasoning and reply.reasoning else {})},
               {"role": "user", "content": f"That reply was not valid for the required JSON schema ({err[:300]}). "
                                           "Reply again with only the corrected JSON object."}]
        # the repair must come back as JSON, not as another tool call
        second = self._call(fix, tools, schema, thinking, {**params, "tool_choice": "none"} if tools else params, sends)
        err2 = _parse_into(second, output)
        if err2 is None:
            reply.text, reply.parsed, reply.repaired = second.text, second.parsed, True
        else:
            reply.parse_error = err2
        for k, v in second.usage.items():  # the repair's tokens and cost are part of this call
            old = reply.usage.get(k)   # None = not reported (cached_tokens): stays None unless either side reported
            reply.usage[k] = None if old is None and v is None else (old or 0) + (v or 0)
        reply.reasoning = second.reasoning or reply.reasoning
        reply.metrics_repair = second.metrics
        reply.cost_usd += second.cost_usd
        reply.latency_ms += second.latency_ms


def _refused(text: str) -> bool:
    # a refusal is prose; a reply that opens a JSON object is an answer attempt and goes to repair (R12: an FP8 answer
    # about Dynamax Adventures failed the schema and its answer text tripped the refusal wording, 2026-12-07)
    return not text.lstrip().startswith("{") and bool(guards.SAFETY.search(text))


def _parse_into(reply: LLMReply, output: type[BaseModel]) -> str | None:
    m = JSON_OBJ.search(reply.text)
    try:
        reply.parsed = output.model_validate_json(m.group(0) if m else reply.text)
        return None
    except ValidationError as e:
        return str(e).replace("\n", " ")


def _jitter() -> float:
    import random
    return random.random()


_AGENT_OVERRIDE: dict | None = None


def set_agent_override(override: dict | None) -> None:
    """`eval run --agent`: fields merged over the `pokesage-agent` alias for every client built from now on."""
    global _AGENT_OVERRIDE
    _AGENT_OVERRIDE = override


_BATCH = False


def set_batch(on: bool) -> None:
    """`--batch`: from now on, aliases that have a `batch` block are sent through OpenRouter's Batch API."""
    global _BATCH
    _BATCH = on


def compose_model() -> str | None:
    """`--agent {"compose_model": NAME}` (plan 29, the hybrid): the served model that writes the final answer (S2a's last
    call, S2's composer); every other call stays on the agent model."""
    return (_AGENT_OVERRIDE or {}).get("compose_model")


def resolve(alias: str, cfg: settings.LLMCfg) -> tuple[settings.Alias, settings.Backend]:
    """cfg.resolve plus the `--agent` override for the agent alias (applies to any cfg passed in)."""
    a, b = cfg.resolve(alias)
    if alias == "pokesage-agent" and _AGENT_OVERRIDE:
        rest = dict(_AGENT_OVERRIDE)
        rest.pop("compose_model", None)   # read by the agents (compose_model()), not an alias field
        base, _ = cfg.resolve(rest.pop("base", alias))
        a = settings.Alias(**{**base.model_dump(), **rest})   # strict: an unknown key is an error
        b = cfg.backends[a.backend]
    return a, b


def get_client(alias: str, cfg: settings.LLMCfg | None = None, timeout_s: float | None = None) -> BaseClient:
    """The client for an alias in configs/llm.yaml. `timeout_s` (S2's node timeout) wins over the alias's own."""
    from pokesage.llm.openai_compat import OpenAICompatClient
    cfg = cfg or settings.load("llm")
    a, b = resolve(alias, cfg)
    price = cfg.prices.get(a.model)
    caps = {"window_usd": b.window_usd, "week_usd": b.week_usd}
    if (sc := cfg.spend_cap) and a.backend in sc.backends:
        caps.update(cap_usd=sc.usd, cap_since=sc.since, cap_backends=tuple(sc.backends))
    cls, extra = OpenAICompatClient, {}
    if _BATCH and a.batch:   # the batch provider replaces the live pin, so judge cache ids and traces name it
        from pokesage.llm.batch import BatchClient
        cls, extra = BatchClient, {"batch_provider": a.batch.provider}
        a = a.model_copy(update={"thinking_on": {**(a.thinking_on or b.thinking_on), "provider": {"only": [a.batch.provider]}}})
    return cls(
        **extra, backend_name=a.backend, base_url=b.base_url, key_env=b.key_env, tool_mode=b.tool_calls,
        structured=b.structured, timeout_s=timeout_s or a.timeout_s or cfg.timeout_s, model=a.model,
        rates=a.batch.rates.rates() if extra else price.rates() if price else {},
        caps=caps, thinking=a.thinking, thinking_on=a.thinking_on or b.thinking_on,
        thinking_off=a.thinking_off or b.thinking_off, max_tokens=a.max_tokens, max_retries=cfg.max_retries, alias=alias,
        extra_body=b.extra_body, schema_with_tools=b.schema_with_tools, sampling=a.sampling,
        echo_reasoning=a.echo_reasoning, thinking_budget=a.thinking_budget, node_thinking=a.node_thinking)

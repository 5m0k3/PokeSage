"""The Qwen format gatekeeper for Dataset C (R2, plan 35; docs/FT_roadmap_v2.md §0 rule 7).

A teacher (DeepSeek or Qwen3.8-Flash) supplies content only: its thinking, which tool with which arguments, the JSON
it answers with. All of it becomes plain structured messages here; every markup token in a training row is written
later by Qwen3.5-9B's own chat template (data.render_turns). Anything that does not parse is dropped, never repaired,
and `check_row` names every leak of a foreign format or voice.
"""

from __future__ import annotations

import copy
import json
import re

from pydantic import BaseModel, ValidationError

from pokesage.llm.client import JSON_OBJ, strip_think
from pokesage.tools.registry import _decoded, all_tools

DEEPSEEK_TOKEN = re.compile(r"<｜[^｜]{1,40}｜>")   # its special-token form, e.g. <｜tool▁calls▁begin｜>
SELF_ID = re.compile(r"(?i)\bas an ai\b|\bas a (?:large )?language model\b|\bI(?: am|'m) (?:an? )?(?:AI|assistant|language "
                     r"model)\b|\b(?:developed|created|trained|made) by (?:DeepSeek|OpenAI|Alibaba|Qwen)|\bDeepSeek\b")
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
HEADING = re.compile(r"(?m)^#{1,6} ")
MARKUP = ("<function=", "</function>", "<parameter=", "</parameter>")   # the template's tool-call XML, not added tokens
ADDED_VOCAB = frozenset((
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>",
    "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
    "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
    "<tool_response>", "</tool_response>", "<think>", "</think>",
    "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
    "<|audio_pad|>",
))


def normalize_output(raw: str, model_cls: type[BaseModel]) -> str:
    """The teacher's JSON (fenced, padded, after a think block) -> our own bytes: validated, then `model_dump_json()`."""
    text = strip_think(raw.strip())
    m = JSON_OBJ.search(text)
    try:
        return model_cls.model_validate_json(m.group(0) if m else text).model_dump_json()
    except ValidationError as e:
        raise ValueError(f"not a valid {model_cls.__name__}: {str(e)[:200]}") from e


def normalize_tool_call(name: str, arguments: str | dict, call_id: str) -> dict:
    """A tool call as the agents send it, arguments a dict (the template iterates `arguments|items`). Nested objects
    sent as JSON text become objects; the teacher's keys are kept (no defaults added). Unknown tool or bad args raise."""
    tool = all_tools().get(name)
    if tool is None:
        raise ValueError(f"unknown tool {name!r}")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as e:
            raise ValueError(f"{name}: arguments are not JSON: {e}") from e
    if not isinstance(arguments, dict):
        raise ValueError(f"{name}: arguments are not an object")
    args = {k: _decoded(v) for k, v in arguments.items()}
    try:
        tool.args.model_validate(args)
    except ValidationError as e:
        raise ValueError(f"{name}: invalid arguments: {str(e)[:200]}") from e
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


def assistant_turn(reasoning: str = "", tool_calls: list[dict] | None = None, output: str | None = None) -> dict:
    """One assistant message: content "" on a tool-call turn (base Qwen writes none on 99% of them)."""
    turn = {"role": "assistant", "content": "" if tool_calls else (output or "")}
    if tool_calls:
        turn["tool_calls"] = tool_calls
    if reasoning.strip():
        turn["reasoning_content"] = reasoning.strip()
    return turn


def row_from_request(body: dict, turn: dict, *, rid: str, part: str, shape: str) -> dict:
    """A Dataset C row from a request body as the agent sent it (system note merged, tools, thinking switch) plus the
    target assistant turn. History is kept as served: no reasoning on earlier assistant turns."""
    msgs = copy.deepcopy(body["messages"])
    for m in msgs:
        m.pop("reasoning_content", None)
        for tc in m.get("tool_calls") or []:   # vLLM's _postprocess_messages: JSON-text arguments -> dict ({} if bad)
            a = tc["function"].get("arguments")
            if isinstance(a, str):
                try:
                    a = json.loads(a) if a else {}
                except json.JSONDecodeError:
                    a = {}
            tc["function"]["arguments"] = a if isinstance(a, dict) else {}
    kw = {**(body.get("extra_body") or {}).get("chat_template_kwargs", {}), **body.get("chat_template_kwargs", {})}
    return {"id": rid, "part": part, "shape": shape, "thinking": kw.get("enable_thinking", True) is not False,
            "tools": body.get("tools") or None, "messages": [*msgs, copy.deepcopy(turn)]}


def _strings(m: dict) -> list[str]:
    out = [m.get("content") or "", m.get("reasoning_content") or ""]
    out += [json.dumps(tc["function"]["arguments"], ensure_ascii=False) for tc in m.get("tool_calls") or []]
    return out


def check_row(row: dict, added_vocab: set[str] | frozenset[str] = ADDED_VOCAB) -> list[str]:
    """Problem codes for one row; [] = clean. `added_vocab`: the Qwen tokenizer's added-token strings."""
    msgs, probs = row["messages"], []
    roles = [m["role"] for m in msgs]
    if roles.count("system") > 1 or ("system" in roles and roles[0] != "system"):
        probs.append("system_not_first_or_many")
    seen = "".join(s for m in msgs if m["role"] != "assistant" for s in _strings(m))
    said = [s for m in msgs if m["role"] == "assistant" for s in _strings(m)]
    if any(v in s for s in [*said, seen] for v in added_vocab) or any(DEEPSEEK_TOKEN.search(s) for s in said) \
            or any(x in s for s in said for x in MARKUP):
        probs.append("special_token")
    if any(SELF_ID.search(s) for s in said):
        probs.append("self_id")
    if set(CJK.findall("".join(said))) - set(CJK.findall(seen)):
        probs.append("cjk")
    for m in (m for m in msgs if m["role"] == "assistant"):
        if m.get("tool_calls") and (m.get("content") or "").strip():
            probs.append("content_on_tool_turn")
        try:
            ans = json.loads(m.get("content") or "").get("answer")
        except (ValueError, AttributeError):
            ans = None
        if isinstance(ans, str) and HEADING.search(ans):
            probs.append("heading_in_answer")
        if isinstance(ans, str) and "```" in ans:
            probs.append("fence_in_answer")
    history = [m for m in msgs[:-1] if m["role"] == "assistant"]
    if any(m.get("reasoning_content") for m in history) or (not row["thinking"] and msgs[-1].get("reasoning_content")):
        probs.append("reasoning_in_history")
    if row["thinking"] and not (msgs[-1].get("reasoning_content") or "").strip():
        probs.append("empty_think_on")   # an empty think under thinking on is token-identical to thinking off
    return sorted(set(probs))

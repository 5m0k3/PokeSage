"""Training rows as token ids, rendered exactly as Qwen3.5 sees them when serving. No torch here.

Dataset C rows (R2, plan 35; schema in qwen_format) go through `render_turns`: thinking on = one supervised turn (the
teacher's think, then the call or answer), thinking off = every assistant turn of one conversation. Dataset A rows
(Phase 2) keep `render`, unchanged.

The prompt is the model's own chat template with the generation prompt, which already ends in the think prefill
('<think>\\n' with thinking on, '<think>\\n\\n</think>\\n\\n' with it off). The completion is the rest of the assistant
turn plus <|im_end|>, so the loss never covers a <think> the server writes for the model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

ASSISTANT = "<|im_start|>assistant\n"
END = "<|im_end|>"


def render(row: dict, tokenizer, thinking: bool) -> tuple[list[int], list[int]]:
    """(input_ids, labels) for one row; labels are -100 on the prompt."""
    prompt = tokenizer.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, enable_thinking=thinking,
                                           tokenize=False)
    prefill = prompt[prompt.rindex(ASSISTANT) + len(ASSISTANT):]
    content = row["messages"][-1]["content"]
    if not content.startswith(prefill):
        raise ValueError(f"row {row['id']}: assistant turn does not start with the template's prefill {prefill!r}")
    p = tokenizer.encode(prompt, add_special_tokens=False)
    c = tokenizer.encode(content[len(prefill):] + END, add_special_tokens=False)
    return p + c, [-100] * len(p) + c


def _template(tokenizer, messages, tools, gen: bool, thinking: bool) -> str:
    return tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=gen, enable_thinking=thinking,
                                         tokenize=False)


def render_turns(row: dict, tokenizer) -> list[dict]:
    """A Dataset C row -> [{input_ids, labels, think_spans}]: one item, or one per turn after a thinking-off fallback.

    Completion k = the full conversation's text after the prompt the server builds for turn k (history as served, the
    generation prompt's think prefill), up to its <|im_end|>; raises if that prompt is not a prefix of the conversation.
    A thinking-on row supervises its last turn: think tokens (before `</think>`) go in `think_spans`, `</think>` and
    the rest get full weight. A thinking-off row supervises every assistant turn; its empty think is in the prompt.
    Thinking off keeps one multi-turn row only if each turn's served prompt extends the previous one and its ids equal
    the server's (the prompt text encoded alone); else one row per turn. Thinking-on rows are per turn already. An
    empty think on a thinking-on row raises.
    """
    msgs, tools, on = row["messages"], row.get("tools"), row["thinking"]
    turns = [len(msgs) - 1] if on else [k for k, m in enumerate(msgs) if m["role"] == "assistant"]
    if not turns or msgs[turns[-1]]["role"] != "assistant":
        raise ValueError(f"row {row['id']}: no assistant turn to supervise")
    enc = lambda t: tokenizer.encode(t, add_special_tokens=False)   # noqa: E731
    close = enc("</think>")
    if on and (len(close) != 1 or not (msgs[-1].get("reasoning_content") or "").strip()):
        raise ValueError(f"row {row['id']}: empty think on a thinking-on row (token-identical to thinking off), "
                         "or </think> is not one token")
    spans = []   # (prompt text, completion text) per supervised turn
    for k in turns:
        prompt, upto = _template(tokenizer, msgs[:k], tools, True, on), _template(tokenizer, msgs[:k + 1], tools, False, on)
        if not upto.startswith(prompt):
            raise ValueError(f"row {row['id']}: turn {k}'s served prompt is not a prefix of the conversation")
        spans.append((prompt, upto[len(prompt):upto.index(END, len(prompt)) + len(END)]))

    def item(prompt_ids: list[int], comp: str) -> dict:
        c = enc(comp)
        ids = prompt_ids + c
        think = []
        if on and len(close) == 1 and close[0] in c:
            think = [[len(ids) - len(c), len(ids) - len(c) + c.index(close[0])]]
        return {"input_ids": ids, "labels": [-100] * (len(ids) - len(c)) + c, "think_spans": think}
    if on:
        return [item(enc(spans[0][0]), spans[0][1])]
    # a user turn mid-conversation (budget FORCE, planner repair) re-renders earlier assistant turns without their
    # empty think, so later prompts don't extend earlier ones: then one row per turn, each exactly as served
    if any(not b[0].startswith(a[0] + a[1]) for a, b in zip(spans, spans[1:])):
        return [item(enc(p), c) for p, c in spans]
    ids, labels, prev = [], [], ""
    for prompt, comp in spans:
        gap = enc(prompt[len(prev):])
        ids, labels = ids + gap, labels + [-100] * len(gap)
        if ids != enc(prompt):   # this turn's prompt tokenises differently in context: per-turn rows instead
            return [item(enc(p), c) for p, c in spans]
        c = enc(comp)
        ids, labels, prev = ids + c, labels + c, prompt + comp
    return [{"input_ids": ids, "labels": labels, "think_spans": []}]


def w_think(think_tokens: int, answer_tokens: int, floor: float = 0.10) -> float:
    """The largest think weight that keeps think <= 50% of weighted supervised tokens (w*T <= A), never below `floor`
    (then think may reach <= 60%; length is controlled upstream, never by dropping long rows)."""
    return 1.0 if not think_tokens else min(1.0, max(floor, answer_tokens / think_tokens))


def token_weights(labels: list[int], think_spans: list[list[int]], w: float) -> list[float]:
    out = [0.0 if x == -100 else 1.0 for x in labels]
    for a, b in think_spans:
        out[a:b] = [w] * (b - a)
    return out


def token_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Micro-batches of one optimizer step: longest first, greedy, so rows x longest <= max_tokens (padding counted).
    Indices refer to `lengths`. A row longer than the budget is an error (max_len must be <= max_batch_tokens)."""
    if lengths and max(lengths) > max_tokens:
        raise ValueError(f"a {max(lengths)}-token row exceeds max_batch_tokens {max_tokens}")
    out: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if out and (len(out[-1]) + 1) * lengths[out[-1][0]] <= max_tokens:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def thinking_for(row: dict, rendering: Literal["all_on", "split"]) -> bool:
    """all_on: every row thinking on (empty think in the completion); split: thinking only when there is reasoning."""
    return rendering == "all_on" or bool(row["reasoning"])


def prepare(src: Path, out: Path, tokenizer, rendering: str, max_len: int = 1024, w_floor: float = 0.10) -> dict:
    """Render every row of src, in file order, into out. A row over max_len is an error, never a silent cut. Dataset C
    rows (they carry `thinking`) go through render_turns; the stats give think/answer tokens and the `w_think` the
    trainer uses, plus per-part counts and the thinking-off fallbacks."""
    rows = tokens = longest = think = answer = fallback = 0
    parts: dict[str, dict] = {}
    tmp = out.with_name(out.name + ".tmp")
    with open(src, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as w:
        for line in f:
            r = json.loads(line)
            if "thinking" in r:
                items = render_turns(r, tokenizer)
                fallback += len(items) > 1
            else:
                ids, labels = render(r, tokenizer, thinking_for(r, rendering))
                items = [{"input_ids": ids, "labels": labels, "think_spans": []}]
            for k, it in enumerate(items):
                ids = it["input_ids"]
                rid = r["id"] if len(items) == 1 else f"{r['id']}#t{k}"
                if len(ids) > max_len:
                    raise ValueError(f"row {rid}: {len(ids)} tokens > max_len {max_len}")
                t = sum(b - a for a, b in it["think_spans"])
                a = sum(x != -100 for x in it["labels"]) - t
                w.write(json.dumps({"id": rid, "input_ids": ids, "labels": it["labels"], "think_spans": it["think_spans"],
                                    "tier": r.get("complexity"), "part": r.get("part"), "epoch": r.get("epoch"),
                                    "stage": r.get("stage")}) + "\n")
                p = parts.setdefault(r.get("part") or "A", {"rows": 0, "think_tokens": 0, "answer_tokens": 0})
                p["rows"], p["think_tokens"], p["answer_tokens"] = p["rows"] + 1, p["think_tokens"] + t, p["answer_tokens"] + a
                rows, tokens, longest = rows + 1, tokens + len(ids), max(longest, len(ids))
                think, answer = think + t, answer + a
    os.replace(tmp, out)
    return {"rows": rows, "tokens": tokens, "max_tokens": longest, "think_tokens": think, "answer_tokens": answer,
            "w_think": w_think(think, answer, w_floor), "fallback_rows": fallback, "parts": parts}


def window_sort(lengths: list[int], window: int = 128) -> list[int]:
    """Row order with each consecutive window sorted longest first (stable), so the curriculum order survives."""
    return [i for s in range(0, len(lengths), window)
            for i in sorted(range(s, min(s + window, len(lengths))), key=lambda i: -lengths[i])]


def padded_tokens(lengths, batch: int = 16) -> int:
    """Tokens after padding each consecutive batch to its longest row."""
    return sum(max(lengths[s:s + batch]) * len(lengths[s:s + batch]) for s in range(0, len(lengths), batch))

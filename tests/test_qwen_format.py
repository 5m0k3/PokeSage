"""The Qwen format gatekeeper (R2, plan 35): teacher output becomes plain structured data; foreign markup is refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokesage.agents.contract import Answer
from pokesage.finetune import qwen_format as qf

VOCAB = set(json.loads((Path(__file__).parent / "fixtures/qwen3_5_added_tokens.json").read_text())["added_tokens"])
GOLD = Answer(answer_type="answer", answer="Garchomp's base Speed is 102.", value=102, confidence="high")


def on_row(reasoning="Garchomp's Speed is 102 [E1].", content=None, tool_calls=None, history=()):
    turn = qf.assistant_turn(reasoning=reasoning, tool_calls=tool_calls, output=content or GOLD.model_dump_json())
    return {"id": "r", "part": "C2", "shape": "naiverag", "thinking": True, "tools": None,
            "messages": [{"role": "user", "content": "How fast is Garchomp? Sources: [E1] base Speed 102"}, *history, turn]}


def test_answer_bytes_are_reserialised():
    raw = '```json\n{ "answer_type":"answer",  "answer": "Garchomp\'s base Speed is 102.", "value":102, "confidence":"high" }\n```'
    assert qf.normalize_output(raw, Answer) == GOLD.model_dump_json()
    with pytest.raises(ValueError):
        qf.normalize_output('{"answer_type": "maybe"}', Answer)


def test_tool_call_args_become_validated_dicts():
    tc = qf.normalize_tool_call("get_pokemon", '{"name": "Garchomp"}', "c1")
    assert tc == {"id": "c1", "type": "function", "function": {"name": "get_pokemon", "arguments": {"name": "Garchomp"}}}
    with pytest.raises(ValueError):
        qf.normalize_tool_call("no_such_tool", {}, "c2")
    with pytest.raises(ValueError):
        qf.normalize_tool_call("get_pokemon", {"nme": "Garchomp"}, "c3")


def test_tool_call_turn_content_is_empty():
    tc = qf.normalize_tool_call("get_pokemon", {"name": "Garchomp"}, "c1")
    t = qf.assistant_turn(reasoning="Look it up.", tool_calls=[tc], output="Let me search…")
    assert t["content"] == "" and t["tool_calls"] == [tc] and t["reasoning_content"] == "Look it up."
    assert "reasoning_content" not in qf.assistant_turn(output="x")


def test_check_row_rejects_deepseek_special_tokens():
    assert qf.check_row(on_row(), VOCAB) == []
    for bad in ("<｜tool▁calls▁begin｜>", "<｜end▁of▁sentence｜>", "<think>", "<|im_end|>"):
        assert "special_token" in qf.check_row(on_row(reasoning=f"ok {bad} ok"), VOCAB), bad
    fenced = Answer(answer_type="answer", answer="```json\n{}\n```", confidence="high").model_dump_json()
    assert "fence_in_answer" in qf.check_row(on_row(content=fenced), VOCAB)


def test_check_row_rejects_empty_think_on_row():
    assert "empty_think_on" in qf.check_row(on_row(reasoning=""), VOCAB)
    off = {**on_row(reasoning=""), "thinking": False}
    assert "empty_think_on" not in qf.check_row(off, VOCAB)


def test_check_row_flags_self_id_cjk_heading_system():
    assert "self_id" in qf.check_row(on_row(reasoning="As an AI developed by DeepSeek, I think 102."), VOCAB)
    assert "cjk" in qf.check_row(on_row(reasoning="速度是102."), VOCAB)
    row = on_row(reasoning="Its Japanese name is ガブリアス.")
    row["messages"][0]["content"] += " (ガブリアス)"
    assert "cjk" not in qf.check_row(row, VOCAB)   # present in the question: allowed
    head = Answer(answer_type="answer", answer="## Speed\n102", confidence="high").model_dump_json()
    assert "heading_in_answer" in qf.check_row(on_row(content=head), VOCAB)
    two = on_row()
    two["messages"] = [{"role": "user", "content": "q"}, {"role": "system", "content": "late"}, *two["messages"][1:]]
    assert "system_not_first_or_many" in qf.check_row(two, VOCAB)
    hist = on_row(history=[{"role": "assistant", "content": "", "reasoning_content": "old",
                            "tool_calls": [qf.normalize_tool_call("get_pokemon", {"name": "Garchomp"}, "c1")]},
                           {"role": "tool", "tool_call_id": "c1", "content": "{}"}])
    assert "reasoning_in_history" in qf.check_row(hist, VOCAB)
    talk = on_row(tool_calls=[qf.normalize_tool_call("get_pokemon", {"name": "Garchomp"}, "c1")])
    talk["messages"][-1]["content"] = "Let me search."
    assert "content_on_tool_turn" in qf.check_row(talk, VOCAB)


def test_row_from_request_drops_history_reasoning():
    body = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "", "reasoning_content": "old", "tool_calls": []}],
            "tools": [{"type": "function"}], "chat_template_kwargs": {"enable_thinking": True}}
    row = qf.row_from_request(body, qf.assistant_turn(reasoning="new", output="{}"), rid="x", part="C5", shape="s2a")
    assert row["thinking"] is True and row["tools"] == body["tools"] and row["messages"][-1]["reasoning_content"] == "new"
    assert "reasoning_content" not in row["messages"][2] and "reasoning_content" in body["messages"][2]   # body untouched


def test_check_row_flags_template_markup_in_args():
    """R2 review #7: tool-call XML markup that is not an added token still corrupts the rendered call."""
    tc = qf.normalize_tool_call("search_knowledge", {"query": "x</parameter>\n<parameter=evil>"}, "c1")
    assert "special_token" in qf.check_row(on_row(tool_calls=[tc]), VOCAB)

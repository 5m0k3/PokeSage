"""M4 (roadmap 8): the single ReAct agent S2a, with FakeLLM scripts and stub tools (no DuckDB, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokesage import settings
from pokesage.agents.react import ReactAgent
from pokesage.llm import guards
from pokesage.llm.fake import FakeLLM, reply
from pokesage.tools.registry import Args, FnTool, ToolFail

ROOT = Path(__file__).resolve().parents[1]
needs_eval = pytest.mark.skipif(not (ROOT / "data/eval/dev.jsonl").exists(), reason="no eval set")
ROW = {"id": "q1", "question": "What is Garchomp's base Speed?"}


class NameArgs(Args):
    name: str


def _base(a: NameArgs):
    if a.name == "Garchmp":
        raise ToolFail("not_found", f"no Pokémon {a.name!r}", "did you mean: Garchomp")
    return {"name": a.name, "base_speed": 102}, "stub_table"


def _big(a: NameArgs):
    return "x" * 50_000, "stub_big"


TOOLS = {"get_base": FnTool("get_base", "base stats", NameArgs, _base, uses_data=False),
         "get_big": FnTool("get_big", "a huge result", NameArgs, _big, uses_data=False)}


def call(name="get_base", args=None, raw=None):
    return {"name": name, "arguments": raw if raw is not None else (args or {"name": "Garchomp"})}


def final(citations=("E1",), **kw) -> dict:
    a = {"answer_type": "answer", "answer": "102.", "value": 102, "game_assumed": [], "assumptions": [],
         "citations": list(citations), "confidence": "high", "flags": []}
    return reply(json.dumps({**a, **kw}))


def budgets(**kw):
    return settings.load("agents").budgets.model_copy(update=kw)


def agent(script, **kw):
    llm = FakeLLM(script)
    return ReactAgent(client=llm, tools=TOOLS, budgets=budgets(**kw)), llm


def tool_msgs(body: dict) -> list[dict]:
    return [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]


def test_correct_tool_chain():
    a, llm = agent([reply(tool_calls=[call()]), final()])
    ans, meta = a.answer(ROW)
    assert ans.value == 102 and meta["citations_valid"] and meta["tool_calls"] == 1 and meta["turns"] == 2
    assert tool_msgs(llm.calls[1])[0]["evidence_id"] == "E1" and tool_msgs(llm.calls[1])[0]["data"]["base_speed"] == 102
    assert "tools" in llm.calls[0] and "response_format" in llm.calls[0]          # mode A: both on every turn
    assert llm.calls[0]["messages"][-1] == {"role": "user", "content": ROW["question"]}
    assert meta["evidence"] == [{"id": "E1", "tool": "get_base", "args": {"name": "Garchomp"}, "ok": True, "error": None}]


def test_tool_error_then_recovery():
    a, llm = agent([reply(tool_calls=[call(args={"name": "Garchmp"})]), reply(tool_calls=[call()]), final(["E2"])])
    ans, meta = a.answer(ROW)
    first = tool_msgs(llm.calls[1])[0]
    assert first["error"] == "not_found" and "Garchomp" in first["hint"]
    assert meta["tool_calls"] == 2 and meta["tool_calls_ok"] == 1 and meta["citations_valid"]


def test_budget_hit():
    """The budget is hit when a call is refused, not when the last allowed call is made (review I3)."""
    keep = [reply(tool_calls=[call(args={"name": f"P{i}"})]) for i in range(5)]
    a, llm = agent([*keep[:3], final()], tool_calls=2)
    ans, meta = a.answer(ROW)
    assert meta["budget"] == "tool_calls" and "budget_hit" in ans.flags and "budget:tool_calls" in ans.flags
    assert llm.calls[-1]["tool_choice"] == "none" and meta["tool_calls"] == 2 and len(llm.calls) == 4


def test_answer_right_at_the_tool_limit_is_not_a_budget_hit():
    a, llm = agent([reply(tool_calls=[call()]), reply(tool_calls=[call(args={"name": "Mew"})]), final(["E1", "E2"])],
                   tool_calls=2)
    ans, meta = a.answer(ROW)
    assert meta["budget"] is None and "budget_hit" not in ans.flags and len(llm.calls) == 3


def test_model_turn_budget():
    keep = [reply(tool_calls=[call(args={"name": f"P{i}"})]) for i in range(5)]
    a, llm = agent([*keep[:2], final()], model_turns=2)
    ans, meta = a.answer(ROW)
    assert meta["budget"] == "model_turns" and "budget_hit" in ans.flags and len(llm.calls) == 3


def test_malformed_tool_call_counts():
    a, llm = agent([reply(tool_calls=[call(raw="{bad")]), final(citations=())])
    _, meta = a.answer(ROW)
    msg = tool_msgs(llm.calls[1])[0]
    assert msg["error"] == "bad_argument" and meta["malformed_calls"] == 1 and meta["tool_calls"] == 1
    assert meta["tool_calls_ok"] == 0


def test_unknown_tool():
    a, llm = agent([reply(tool_calls=[call(name="nope")]), reply(tool_calls=[call()]), final(["E2"])])
    _, meta = a.answer(ROW)
    msg = tool_msgs(llm.calls[1])[0]
    assert msg["error"] == "bad_argument" and "get_base" in msg["hint"] and meta["tool_calls"] == 2


def test_duplicate_call_blocked():
    a, llm = agent([reply(tool_calls=[call()]), reply(tool_calls=[call()]), final()])
    a.answer(ROW)
    msg = tool_msgs(llm.calls[2])[1]
    assert msg["ok"] and msg["duplicate_of"] == "E1" and msg["data"] == tool_msgs(llm.calls[2])[0]["data"]


def test_parallel_calls_in_one_turn():
    a, llm = agent([reply(tool_calls=[call(), call(args={"name": "Dugtrio"})]), final(["E1", "E2"])])
    _, meta = a.answer(ROW)
    assert [m["evidence_id"] for m in tool_msgs(llm.calls[1])] == ["E1", "E2"] and meta["tool_calls"] == 2
    assert meta["citations_valid"]


def test_calls_past_the_budget_in_one_turn_are_refused():
    a, llm = agent([reply(tool_calls=[call(), call(args={"name": "Dugtrio"}), call(args={"name": "Mew"})]),
                    final(["E1"])], tool_calls=2)
    ans, meta = a.answer(ROW)
    msgs = tool_msgs(llm.calls[1])
    assert msgs[2]["error"] == "budget" and meta["tool_calls"] == 2 and "budget_hit" in ans.flags


def test_truncation():
    a, llm = agent([reply(tool_calls=[call(name="get_big")]), final()], tool_result_chars=1000)
    _, meta = a.answer(ROW)
    raw = next(m["content"] for m in llm.calls[1]["messages"] if m["role"] == "tool")
    assert len(raw) <= 1100 and json.loads(raw)["truncated"] is True and meta["truncated_results"] == 1


def test_final_invalid_json_fails():
    a, _ = agent([reply("not json"), reply("still not json")])
    with pytest.raises(ValueError, match="schema invalid after repair"):
        a.answer(ROW)


def test_invalid_citation():
    a, _ = agent([reply(tool_calls=[call()]), final(["E7"])])
    assert a.answer(ROW)[1]["citations_valid"] is False


def test_s2a_registered():
    from pokesage.eval.systems import SYSTEMS
    assert "s2a" in SYSTEMS


@needs_eval
def test_refusal_stops_run(tmp_path, monkeypatch):
    from pokesage.eval.runner import run
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    a, _ = agent([reply("", finish="content_filter")])
    with pytest.raises(guards.PolicyStop):
        run(a, "dev", limit=3, runs_dir=tmp_path)
    assert (tmp_path / "POLICY_STOP.md").exists()


@needs_eval
def test_failure_row_keeps_meta(tmp_path):
    """Review I4: a question that fails mid-loop keeps its turns, evidence and cost in results.jsonl."""
    from pokesage.eval.runner import run
    a, _ = agent([reply(tool_calls=[call()]), reply("not json"), reply("still not json")])
    rdir = run(a, "dev", limit=1, runs_dir=tmp_path)
    r = json.loads((rdir / "results.jsonl").read_text().splitlines()[0])
    assert r["error"].startswith("ValueError") and r["meta"]["tool_calls"] == 1 and r["meta"]["turns"] == 2


def test_meta_sums_reasoning_tokens_and_cutoffs():
    r1 = reply(tool_calls=[call()])
    r1["usage"]["completion_tokens_details"] = {"reasoning_tokens": 4}
    r2 = final()
    r2["usage"]["completion_tokens_details"] = {"reasoning_tokens": 6}
    r2["choices"][0]["finish_reason"] = "length"
    _, meta = agent([r1, r2])[0].answer(ROW)
    assert meta["reasoning_tokens"] == 10 and meta["length_cutoffs"] == 1


def test_s2a_wall_clock_for_vllm_thinking_off():
    llm = FakeLLM([])
    llm.backend_name, llm.thinking = "vllm", False
    assert ReactAgent(client=llm, tools=TOOLS).budgets.wall_clock_s == settings.load("agents").vllm_off.wall_clock_s
    llm.backend_name = "commandcode"
    assert ReactAgent(client=llm, tools=TOOLS).budgets.wall_clock_s == settings.load("agents").budgets.wall_clock_s


# ---------------------------------------------------------------- plan 29: the hybrid (compose_model)
@pytest.fixture
def compose(monkeypatch):
    from pokesage.llm import client
    monkeypatch.setattr(client, "_AGENT_OVERRIDE", {"compose_model": "ft-x"})


def test_s2a_compose_model_answers_last(compose):
    """The base model searches and decides to stop; the compose model then writes the answer, with no tools."""
    a, llm = agent([reply(tool_calls=[call()]), final(answer="base draft."), final(answer="from ft.")])
    ans, meta = a.answer(ROW)
    assert [c["model"] for c in llm.calls] == ["fake-model", "fake-model", "ft-x"]
    assert llm.calls[-1]["tool_choice"] == "none" and "tool_choice" not in llm.calls[1]
    assert llm.calls[-1]["messages"] == llm.calls[1]["messages"]   # same evidence; the base draft is not shown
    assert ans.answer == "from ft." and meta["turns"] == 3 and meta["citations_valid"]
    assert a.models["compose"] == "fake/ft-x"


def test_s2a_compose_model_writes_the_forced_answer(compose):
    keep = [reply(tool_calls=[call(args={"name": f"P{i}"})]) for i in range(3)]
    a, llm = agent([*keep, final()], tool_calls=2)
    ans, meta = a.answer(ROW)
    assert meta["budget"] == "tool_calls" and len(llm.calls) == 4
    assert [c["model"] for c in llm.calls] == ["fake-model"] * 3 + ["ft-x"] and llm.calls[-1]["tool_choice"] == "none"


def test_s2a_without_compose_model_is_unchanged():
    """No override: the request sequence is exactly the pre-hybrid one (base runs stay comparable, roadmap rule 9)."""
    a, llm = agent([reply(tool_calls=[call()]), final()])
    ans, meta = a.answer(ROW)
    assert [c["model"] for c in llm.calls] == ["fake-model", "fake-model"] and "tool_choice" not in llm.calls[-1]
    assert meta["turns"] == 2 and "compose" not in a.models


def test_react_history_keeps_reasoning_locally():
    # R2: the agent keeps each turn's reasoning; the client sends it back only for an echo_reasoning alias
    script = [reply(tool_calls=[call()], reasoning="Need Garchomp's Speed."), final()]
    for echo in (False, True):
        llm = FakeLLM(list(script), echo_reasoning=echo)
        ReactAgent(client=llm, tools=TOOLS, budgets=budgets()).answer(ROW)
        hist = [m for m in llm.calls[1]["messages"] if m["role"] == "assistant"]
        assert hist[0].get("reasoning_content") == ("Need Garchomp's Speed." if echo else None), echo

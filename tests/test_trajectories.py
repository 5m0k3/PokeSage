"""R4 Task 8 (plans 37, 38): C4 code-built agent runs. Fake tools stand in for the index; the request bodies are the real
vLLM client's."""
import json

import pytest

from pokesage.agents.contract import Answer
from pokesage.retrieval.query import Query
from pokesage.synth import trajectories as T, validate
from pokesage.tools.base import ToolResult
from pokesage.tools.registry import Runner, all_tools

ANS = {"answer_type": "answer", "answer": "Garchomp is Dragon/Ground [E1] and learns Earthquake [E3], [E4].", "value": None,
       "game_assumed": [], "assumptions": [], "citations": ["E1", "E3"], "confidence": "high", "flags": []}
SEARCH_TEXT = "Garchomp is a Dragon/Ground type Pokémon. Garchomp learns Earthquake."


class Tool:
    def __init__(self, data):
        self.data = data

    def run(self, args):
        return ToolResult(ok=True, data=self.data, source="fake")


def fake_tools(search=SEARCH_TEXT):
    return {"get_pokemon": Tool({"name": "Garchomp", "types": "Dragon/Ground"}), "search_knowledge": Tool({"parents": [{"text": search}]})}


def c2row(answer=ANS):
    return {"id": "c2/seed1", "question": "What type is Garchomp and does it learn Earthquake?",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": json.dumps(answer)}]}


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "unused")


def analyser(q):
    return Query(q, q.split(), entities={"Garchomp"})


def test_run_messages_replay_through_react_format():
    run = T.knowledge_run(c2row(), [], Runner(fake_tools()), 2, analyser)
    a, tool = run["messages"][2], run["messages"][3]
    assert a == {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function",
                                                                     "function": {"name": "get_pokemon", "arguments": {"name": "Garchomp"}}}]}
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_0" and json.loads(tool["content"])["evidence_id"] == "E1"


def test_knowledge_run_remaps_every_citation():
    run = T.knowledge_run(c2row(), [], Runner(fake_tools()), 2, analyser)
    a = Answer.model_validate_json(run["final"])
    assert a.citations == ["E2"] and "[E2]" in a.answer and "E1" not in a.answer and "E3" not in a.answer and "[E2], [E2]" not in a.answer


def test_knowledge_run_drops_answer_not_in_tool_output():
    unseen = {**ANS, "answer": "Garchomp is Dragon/Ground and learns Outrage [E1]."}   # Outrage: not in the question or the tool output
    assert T.knowledge_run(c2row(unseen), [], Runner(fake_tools()), 1, analyser) is None
    assert T.knowledge_run(c2row(), [], Runner(fake_tools()), 1, analyser) is not None


def test_two_hop_has_at_most_one_search():
    run = T.knowledge_run(c2row(), [], Runner(fake_tools()), 2, analyser)
    calls = [c["function"]["name"] for m in run["messages"] if m["role"] == "assistant" for c in m["tool_calls"]]
    assert calls == ["get_pokemon", "search_knowledge"] and run["kind"] == "two_hop"
    one = T.knowledge_run(c2row(), [], Runner(fake_tools()), 2, lambda q: Query(q, q.split()))   # nothing named: one search
    assert one["kind"] == "one_search" and Answer.model_validate_json(one["final"]).citations == ["E1"]


def test_skill_tool_names_mapped_or_dropped():
    row = {"id": "skills/x", "question": "What does Eevee evolve into?", "stratum": "skill_table_fact"}
    assert T.skill_run(row, {"tool": "evolutions", "args": {"from": "Eevee"}, "gold": {}}, Runner(fake_tools())) is None
    assert T.skill_run(row, {"tool": "get_pokemon", "args": {"name": "Eevee"}, "gold": {}}, Runner(fake_tools()))["kind"] == "skill"


def test_skill_run_final_answer_passes_code_grader():
    row = {"id": "skills/skill_stat/x", "question": "Garchomp's Speed at level 50?", "stratum": "skill_stat"}
    tools = {"stat_value": Tool({"value": 154})}
    run = {**T.skill_run(row, {"tool": "stat_value", "args": {"species": "Garchomp", "stat": "spe", "base": 102, "level": 50, "iv": 31, "ev": 0, "nature": "Hardy", "gen": 9}, "gold": {}}, Runner(tools)),
           "gold": {"value": 154}, "on": False}
    final = lambda v: {"turn_thinks": [], "final": {**ANS, "answer": f"Its Speed is {v} [E1].", "value": v, "citations": ["E1"]}}   # noqa: E731
    ok, p = T.check(run, {"ok": True, "content": json.dumps(final(154))})
    bad, q = T.check(run, {"ok": True, "content": json.dumps(final(160))})
    assert ok and p == [] and bad is None and "graded incorrect" in q[0]


def test_turn_think_rejects_unretrieved_numbers_and_meta():
    q = "What type is Garchomp?"
    assert validate.turn_think_problems("I should look Garchomp up with get_pokemon to see its typing. " * 4, [], q, 50, 800) == []
    assert any("number not seen" in p for p in validate.turn_think_problems("Garchomp has 102 Speed, so I check. " * 6, [], q, 50, 800))
    assert any(p.startswith("meta") for p in validate.turn_think_problems("The instructions say to look it up for Garchomp. " * 6, [], q, 50, 800))
    seen = ['{"evidence_id": "E1", "data": {"spe": 102}}']
    assert validate.turn_think_problems("E1 shows Garchomp has 102 Speed, so I can answer now. " * 9, seen, q, 100, 1000) == []


def test_no_answer_pseudo_tool_ever_and_nested_args_are_objects():
    run = T.knowledge_run(c2row(), [], Runner(fake_tools()), 2, analyser)
    run = {**run, "on": True, "thinks": ["I need Garchomp's typing first. " * 8] * 3}
    rows = T.rows(run)
    names = set(all_tools())
    assert [r["shape"] for r in rows] == ["tool_turn", "tool_turn", "final"] and all(r["thinking"] for r in rows)
    for r in rows:
        for m in r["messages"]:
            for c in m.get("tool_calls") or []:
                assert c["function"]["name"] in names and isinstance(c["function"]["arguments"], dict)
        assert "reasoning_content" not in json.dumps(r["messages"][:-1]) and r["messages"][-1]["reasoning_content"]
    assert "matching exactly this schema" in rows[0]["messages"][0]["content"]   # the vLLM client's system note, as served
    off = T.rows({**run, "on": False})
    assert len(off) == 1 and off[0]["thinking"] is False and "reasoning_content" not in off[0]["messages"][-1]


@pytest.mark.skipif(not (T.V3 / "gold_tools.jsonl").exists(), reason="R1 eval_v3 build files are Mac-only, not in the bundle")
def test_skill_rows_exclude_dev_test_entities():
    from pokesage.synth import skills
    rows = T.skill_rows(300)
    banned = {k for s in ("dev", "test") for r in map(json.loads, (T.V3 / f"skills-{s}.jsonl").open()) for k in skills.entities(r)}
    assert len(rows) == 300 and all(g["tool"] in all_tools() for _, g in rows)
    assert not any(skills.clash(skills.entities(r), banned) for r, _ in rows if r["id"] not in {x["id"] for x in map(json.loads, (T.V3 / "skills-train.jsonl").open())})


def test_off_knowledge_run_needs_no_teacher_and_folds(tmp_path):
    """Rehearsal 2026-11-26 found finish() crashing on an off knowledge run (no `thinks`): it must pass through untouched."""
    run = {**T.knowledge_run(c2row(), [], Runner(fake_tools()), 1, analyser), "on": False}
    ok, p = T.check(run, None)
    assert p == [] and ok["thinks"] == [] and len(T.rows(ok)) == 1


def test_c4_rows_render_through_qwen_template_and_finish_drops_special_tokens(tmp_path):
    from pokesage.finetune import data, qwen_format
    from test_finetune_data import FakeTok
    run = {**T.knowledge_run(c2row(), [], Runner(fake_tools()), 2, analyser), "on": True}
    t_tool = "I need Garchomp's typing and moveset first, so let me check the database and search for details. " * 4
    t_final = "E2 confirms Garchomp is Dragon/Ground and learns Earthquake, which covers every part of the question. " * 8
    (tmp_path / "runs.jsonl").write_text(json.dumps(run) + "\n")
    (tmp_path / "results.jsonl").write_text(json.dumps({
        "id": run["id"], "ok": True, "content": json.dumps({"turn_thinks": [t_tool, t_tool, t_final], "final": None}),
        "reasoning": "", "tool_calls": [], "usage": {}, "finish": "stop", "cost_usd": 0.0,
    }) + "\n")
    rep = T.finish(tmp_path, screen_fn=lambda items, d: {i["id"]: {"verdict": "pass", "reason": ""} for i in items})
    assert rep["rows"] == 3 and rep["qwen_format_rejected"] == {}
    for r in map(json.loads, (tmp_path / "c4.jsonl").open()):
        assert qwen_format.check_row(r) == []
        assert len(data.render_turns(r, FakeTok())) == 1
    # A leaked DeepSeek special token must be rejected by finish()
    (tmp_path / "results.jsonl").write_text(json.dumps({
        "id": run["id"], "ok": True, "content": json.dumps({"turn_thinks": [t_tool + "<｜end▁of▁sentence｜>", t_tool, t_final], "final": None}),
        "reasoning": "", "tool_calls": [], "usage": {}, "finish": "stop", "cost_usd": 0.0,
    }) + "\n")
    rep2 = T.finish(tmp_path, screen_fn=lambda items, d: {i["id"]: {"verdict": "pass", "reason": ""} for i in items})
    assert rep2["rows"] == 0 and rep2["qwen_format_rejected"] == {"special_token": 1}


def test_screen_falls_back_from_commandcode_limit_to_openrouter(tmp_path, monkeypatch):
    from pokesage.llm import guards
    from pokesage.llm.fake import FakeLLM, reply
    from pokesage.synth import screen
    calls = []

    class CC(FakeLLM):
        backend_name = "commandcode"
        def chat(self, *a, **kw):
            calls.append("cc")
            raise guards.LimitReached("API 402: insufficient credits")

    class OR(FakeLLM):
        backend_name = "openrouter-teacher"
        def chat(self, *a, **kw):
            calls.append("or")
            return super().chat(*a, **kw)

    monkeypatch.setattr("pokesage.llm.client.get_client", lambda alias: CC([]))
    items = [{"id": "x1", "notes": "n", "question": "q", "answer": "a", "think": "t"}]
    out = screen.screen(items, tmp_path, workers=1, cache_path=tmp_path / "cache.jsonl",
                        fallback_fn=lambda: OR([reply('{"verdict": "pass", "reason": ""}')]))
    assert calls == ["cc", "or"] and out == {"x1": {"verdict": "pass", "reason": ""}}


def test_skill_run_uses_question_generation_and_build_sets_strict_schema():
    row = {"id": "skills/skill_table_fact/abilities/Pineco", "question": "What abilities can Pineco have in gen 4?",
           "stratum": "skill_table_fact"}
    seen = []

    class CapTool:
        def run(self, args):
            seen.append(args)
            return ToolResult(ok=True, data={"forms": [{"runs": [{"value": {"abilities": ["Sturdy"]}}]}]}, source="fake")

    run = T.skill_run(row, {"tool": "get_pokemon", "args": {"name": "Pineco", "gen": 3}, "gold": {"family": "abilities", "values": ["Sturdy"]}},
                      Runner({"get_pokemon": CapTool()}))
    assert run is not None and seen == [{"name": "Pineco", "gen": 4}]
    b = T.build({"messages": [{"role": "user", "content": "x"}]})
    assert "schema" in b and "turn_thinks" in b["schema"]["properties"] and b["schema"]["additionalProperties"] is False
    long_out = "Z" * 10000
    j = T.think_job({**run, "outputs": [[long_out]], "final": None}, on=True)
    assert long_out in j["messages"][1]["content"]

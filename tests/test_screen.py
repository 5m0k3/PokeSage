"""R4: the GLM think screen (pokesage/synth/screen.py). FakeLLM goes through the real client: schema, parse, policy stop."""
import json

import pytest

from pokesage.llm import guards
from pokesage.llm.fake import FakeLLM, reply
from pokesage.synth import screen

ITEMS = [{"id": f"r{i}", "notes": "Oranguru learns Instruct.", "question": "q", "answer": "Yes.", "think": f"think {i}"} for i in range(12)]
PASS = reply(json.dumps({"verdict": "pass", "reason": ""}))
FAIL = reply(json.dumps({"verdict": "fail", "reason": "wrong type"}))


@pytest.fixture(autouse=True)
def no_stop_file(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")


def run(tmp_path, client, items=ITEMS):
    return screen.screen(items, tmp_path, workers=1, client=client, cache_path=tmp_path / "cache.jsonl")


def test_screen_returns_verdicts_asks_for_the_schema_and_resumes_from_cache(tmp_path):
    client = FakeLLM([FAIL] + [PASS] * 11)
    out = run(tmp_path, client)
    assert out["r0"] == {"verdict": "fail", "reason": "wrong type"} and sum(v["verdict"] == "pass" for v in out.values()) == 11
    body = client.calls[0]
    assert body["response_format"]["json_schema"]["strict"] and "think 0" in body["messages"][-1]["content"]
    assert len((tmp_path / "judge" / "screen.jsonl").read_text().splitlines()) == 12
    assert run(tmp_path, FakeLLM([])) == out   # a second run calls nothing


def test_screen_marks_one_unparsed_row_as_error_and_asks_again(tmp_path):
    out = run(tmp_path, FakeLLM([reply("not json"), reply("still not")] + [PASS] * 11))
    assert out["r0"]["verdict"] == "error"
    assert run(tmp_path, FakeLLM([PASS]))["r0"]["verdict"] == "pass"


def test_screen_fails_loudly_when_most_rows_error(tmp_path):
    with pytest.raises(RuntimeError, match="errored"):
        run(tmp_path, FakeLLM([reply("no")] * 24))


def test_screen_stops_everything_on_a_content_filter(tmp_path):
    client = FakeLLM([reply("", finish="content_filter")])
    with pytest.raises(guards.PolicyStop):
        run(tmp_path, client)
    assert len(client.calls) == 1 and guards.STOP_FILE.exists()


def test_smogon_audit_defaults_to_deepseek_on_wafer_and_the_think_screen_stays_glm(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    used = {}
    monkeypatch.setattr(screen, "_run_screen_pool", lambda items, d, **kw: used.setdefault(kw["prompt_id"], kw["client"]) and {})
    screen.screen_smogon(ITEMS[:1], tmp_path)
    c = used["smogon_audit@1"]
    assert c.model == "deepseek/deepseek-v4.1-flash-1017" and c.thinking_on["provider"]["only"] == ["Wafer"] and c.max_tokens == 16000
    from pokesage import settings
    al = settings.load("llm").aliases
    assert al["pokesage-train-judge"].model == "z-ai/glm-5.3-flash"
    assert al["pokesage-smogon-audit"].model != al["teacher-agent"].model

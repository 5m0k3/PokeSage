"""M0 foundations other than the client: configs, prompts, cache hook, tracing end to end, run manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pokesage import settings, tracing
from pokesage.agents import prompts
from pokesage.agents.contract import ANSWER_SCHEMA, Answer
from pokesage.cache.base import NullCache, cached_call, llm_key, tool_key
from pokesage.llm import guards
from pokesage.llm.fake import FakeLLM, reply
from pokesage.tracing.manifest import restore_configs, write_manifest


# ------------------------------------------------------------------ configs
@pytest.mark.parametrize("name", list(settings.MODELS))
def test_every_shipped_config_loads(name):
    settings.load(name)


def test_misspelt_key_is_an_error():
    with pytest.raises(ValidationError):
        settings.parse("tracing", "langfuse: true\nsample_rat: 0.5\n")
    with pytest.raises(ValidationError):
        settings.parse("agents", (settings.CONFIGS / "agents.yaml").read_text().replace("tool_calls: 8", "tool_cals: 8"))


# ------------------------------------------------------------------ prompts
def _write(tmp_path: Path, body: str, **meta) -> None:
    front = {"name": "p", "version": "1.2.0", "owner_node": "router", "variables": ["question"], **meta}
    (tmp_path / "p.md").write_text("---\n" + json.dumps(front) + "\n---\n" + body, encoding="utf-8")


def test_prompt_identity_changes_with_body(tmp_path):
    _write(tmp_path, "Q: {{question}}")
    a = prompts.load("p", root=tmp_path)
    assert a.id.startswith("p@1.2.0#") and len(a.id.split("#")[1]) == 8
    _write(tmp_path, "Question: {{question}}")
    assert prompts.load("p", root=tmp_path).id != a.id   # same version, different text: different identity
    assert a.render(question="Dugtrio?") == "Q: Dugtrio?"


def test_prompt_variables_are_checked(tmp_path):
    _write(tmp_path, "Q: {{question}}")
    p = prompts.load("p", root=tmp_path)
    with pytest.raises(ValueError, match="missing"):
        p.render()
    with pytest.raises(ValueError, match="unexpected"):
        p.render(question="x", game="y")
    _write(tmp_path, "Q: {{question}} in {{game}}")
    with pytest.raises(ValueError, match="declares"):
        prompts.load("p", root=tmp_path)


def test_prompt_pin_mismatch_is_an_error(tmp_path):
    _write(tmp_path, "Q: {{question}}")
    with pytest.raises(ValueError, match="pins"):
        prompts.load("p", pinned={"p": "1.1.0"}, root=tmp_path)


def test_shipped_prompts_match_their_pins():
    pins = settings.load("agents").prompts
    for name in pins:
        prompts.load(name, pinned=pins)


def test_answer_schema_is_strict():
    assert set(ANSWER_SCHEMA["required"]) == set(Answer.model_fields) and ANSWER_SCHEMA["additionalProperties"] is False


# ------------------------------------------------------------------ cache + tracing end to end
@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    monkeypatch.setattr(guards, "RUNS", tmp_path / "runs")
    r = tracing.start_run("s0", cfg=settings.TracingCfg(langfuse=False), runs_dir=tmp_path / "runs")
    yield r
    tracing.end_run()


def test_null_cache_always_calls_and_marks_miss(run):
    calls = []
    with tracing.span("tool get_pokemon", kind="tool"):
        for _ in range(2):
            assert cached_call(NullCache(), tool_key("get_pokemon", {"name": "Abra"}, "v1"), lambda: calls.append(1) or 7) == 7
    tracing.end_run()
    (sp,) = [json.loads(x) for x in run.trace_path.open()]
    assert len(calls) == 2 and sp["attrs"]["cache"] == "miss"
    assert tool_key("t", {"a": 1, "b": 2}, None) == tool_key("t", {"b": 2, "a": 1}, None)  # argument order ignored
    assert llm_key("m", "p@1#x", [], {}) != llm_key("m", "p@2#x", [], {})


def test_fake_call_traced_with_prompt_identity_and_tokens(run):
    p = prompts.load("answer_closed_book")
    good = {"answer_type": "answer", "answer": "120", "value": 120, "game_assumed": [], "assumptions": [],
            "citations": [], "confidence": "high", "flags": []}
    with tracing.span("question", kind="chain", question_id="dev-1"):
        FakeLLM([reply(json.dumps(good), prompt_tokens=321, completion_tokens=45)], rates={"in": 1, "out": 1}).chat(
            [{"role": "user", "content": p.render(question="Dugtrio's base Speed?")}], output=Answer,
            prompt_id=p.id, node="s0")
    tracing.end_run()
    spans = [json.loads(x) for x in run.trace_path.open()]
    llm, root = spans
    assert root["name"] == "question" and llm["parent_id"] == root["span_id"]   # nested in one trace
    a = llm["attrs"]
    assert a["prompt"] == p.id and a["input_tokens"] == 321 and a["output_tokens"] == 45
    assert a["run_id"] == run.run_id and a["system"] == "s0" and a["node"] == "s0"
    assert a["langfuse.observation.type"] == "generation" and a["langfuse.observation.usage_details"]["input"] == 321
    assert a["cost_usd"] == pytest.approx(366e-6)


def test_langfuse_off_without_keys(tmp_path, monkeypatch):
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.setenv(k, "")
    r = tracing.start_run("x", cfg=settings.TracingCfg(langfuse=True), runs_dir=tmp_path)
    assert r.langfuse is None and "no LANGFUSE" in r.langfuse_reason
    tracing.end_run()


# ------------------------------------------------------------------ manifest
def test_manifest_recreates_configs_exactly(tmp_path):
    m = write_manifest(tmp_path / "run1", system="s0", models={"pokesage-agent": "commandcode/z-ai/glm-5.3-flash"},
                       prompts=[prompts.load("answer_closed_book").id], eval_files=[Path("missing.jsonl")])
    assert m["git"]["sha"] and set(m["configs"]) == {*settings.MODELS, "retrieval"} and (m["index"] is None or m["index"]["embedding_model"])  # no index on a fresh clone
    out = tmp_path / "restored"
    parsed = restore_configs(tmp_path / "run1", out)
    for name in m["configs"]:
        assert (out / f"{name}.yaml").read_bytes() == (settings.CONFIGS / f"{name}.yaml").read_bytes()
    for name in settings.MODELS:
        assert parsed[name] == settings.load(name)


def test_git_sha_falls_back_to_bundle_file(tmp_path):
    from pokesage.tracing.manifest import git_sha
    assert git_sha(tmp_path) == ""   # no repo, no file
    (tmp_path / "GIT_SHA").write_text("abc123\n")
    assert git_sha(tmp_path) == "abc123"


def test_alias_thinking_off_overrides_backend(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "k")
    """Luna took reasoning_effort, not the backend's thinking.type (2026-11-13); the agent moved to Qwen on
    OpenRouter on 2026-11-20, so the override is checked on a copied config."""
    from pokesage.llm.client import get_client
    from pokesage.settings import Alias
    cfg = settings.load("llm").model_copy(deep=True)
    cfg.aliases["pokesage-agent"] = Alias(backend="vllm", model="gpt-6-luna", thinking_off={"reasoning_effort": "low"})
    assert cfg.backends["vllm"].thinking_off != {"reasoning_effort": "low"}
    assert get_client("pokesage-agent", cfg).thinking_off == {"reasoning_effort": "low"}


def test_alias_thinking_on_override(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "k")
    """M3 interim judge: GLM 5.3 Flash with thinking high; the switch is per model, like thinking_off."""
    from pokesage.llm.client import get_client
    from pokesage.settings import Alias
    cfg = settings.load("llm").model_copy(deep=True)
    cfg.aliases["pokesage-judge"] = Alias(backend="vllm", model="z-ai/glm-5.3-flash", thinking=True,
                                          thinking_on={"reasoning_effort": "high"})
    body = get_client("pokesage-judge", cfg)._body([{"role": "user", "content": "x"}], None, None, True, {})
    assert body["extra_body"] == {"reasoning_effort": "high"}


def test_usage_details_has_reasoning(run):
    r = reply("x")
    r["usage"]["completion_tokens_details"] = {"reasoning_tokens": 77}
    FakeLLM([r]).chat([{"role": "user", "content": "q"}])
    tracing.end_run()
    (llm,) = [json.loads(x) for x in run.trace_path.open()]
    assert llm["attrs"]["langfuse.observation.usage_details"] == {"input": 10, "output": 5, "reasoning": 77, "cached": 0}


def test_span_records_cached_tokens(run):
    # vLLM with --enable-prompt-tokens-details reports the prompt tokens served from its prefix cache (plan 48)
    r = reply("x")
    r["usage"]["prompt_tokens_details"] = {"cached_tokens": 576}
    FakeLLM([r]).chat([{"role": "user", "content": "q"}])
    tracing.end_run()
    (llm,) = [json.loads(x) for x in run.trace_path.open()]
    assert llm["attrs"]["cached_tokens"] == 576 and llm["attrs"]["langfuse.observation.usage_details"]["cached"] == 576


def test_span_leaves_cached_tokens_out_when_the_server_does_not_report_it(run):
    # null prompt_tokens_details (the flag off) is "not reported", never a 0% hit: progress.py says CACHE NOT REPORTED
    FakeLLM([reply("x")]).chat([{"role": "user", "content": "q"}])
    tracing.end_run()
    (llm,) = [json.loads(x) for x in run.trace_path.open()]
    assert "cached_tokens" not in llm["attrs"]


def test_agents_for_thinking_on_overrides_timeouts():
    off, on = settings.agents_for(False), settings.agents_for(True)
    assert off == settings.load("agents")   # thinking off: exactly today's config
    # the values come from the thinking_on block (set from measurements at Phase 1b: 634 s / 2,536 s on Japan), so a
    # re-measurement must not break this test (it pinned 600 / 2400 and went red at 8280a8a)
    t = settings.load("agents").thinking_on
    assert on.timeouts_s == t.timeouts_s and on.budgets.wall_clock_s == t.wall_clock_s != off.budgets.wall_clock_s
    assert on.budgets.tool_calls == off.budgets.tool_calls   # only the timeouts and the fuse change
    assert settings.agents_for(False, "commandcode") == off and settings.agents_for(False, "openrouter") == off
    assert settings.agents_for(True, "vllm") == on


def test_agents_for_vllm_thinking_off_has_its_own_timeouts():
    cfg, v = settings.load("agents"), settings.agents_for(False, "vllm")
    assert v.timeouts_s == cfg.vllm_off.timeouts_s and v.budgets.wall_clock_s == cfg.vllm_off.wall_clock_s
    assert v.timeouts_s != cfg.timeouts_s and v.budgets.tool_calls == cfg.budgets.tool_calls

"""The strict fake vLLM (tests/fakebox/fake_vllm.py) rejects what vLLM 0.34 rejects, answers in the shape the M7 box
recorded, and misbehaves on demand. Every request shape the client builds renders through the real Qwen3.5 template."""
import json
import urllib.request

import pytest

from fakebox.fake_vllm import RECORDED, render_or_error, start
from pokesage import settings, tracing
from pokesage.agents.contract import Answer
from pokesage.llm import guards
from pokesage.llm.client import get_client

TOOLS = [{"name": "get_base_stat", "description": "A Pokémon's base stat",
          "parameters": {"type": "object", "required": ["pokemon", "stat"], "additionalProperties": False,
                         "properties": {"pokemon": {"type": "string"}, "stat": {"type": "string"}}}}]
SYS, USER = {"role": "system", "content": "You are PokéSage."}, {"role": "user", "content": "Dugtrio speed?"}
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "get_base_stat", "arguments": '{"pokemon": "Dugtrio", "stat": "speed"}'}}]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "120"}


def client(url="http://127.0.0.1:9/v1", thinking=True):
    cfg = settings.load("llm")
    cfg.backends["vllm"].base_url = url
    c = get_client("pokesage-agent-vllm", cfg)
    c.thinking, c.base_delay, c.max_retries = thinking, 0, 0
    return c


def body(messages, tools=None, output=None, thinking=True, **params):
    from pokesage.llm.client import strict_schema
    return client(thinking=thinking)._body(messages, tools and TOOLS, strict_schema(output) if output else None,
                                           thinking, params)


def test_template_rejects_late_system_message():
    assert "System message must be at the beginning" in render_or_error({"messages": [SYS, USER, SYS]})
    assert "No user query found" in render_or_error({"messages": [SYS]})


def test_old_s2a_body_is_rejected_new_is_accepted():
    # before 975f611 the schema note was appended as a trailing system message (every S2a row: HTTP 400 on the box)
    new = body([SYS, USER], tools=True, output=Answer)
    old = {**new, "messages": [SYS, USER, {"role": "system", "content": "When you give your final answer ..."}]}
    assert "System message must be at the beginning" in render_or_error(old)
    assert render_or_error(new) is None


SHAPES = {
    "plain": ([SYS, USER], {}),
    "no_system": ([USER], {}),
    "tools": ([SYS, USER], {"tools": True}),
    "tools_schema_prompt_note": ([SYS, USER], {"tools": True, "output": Answer}),
    "tools_schema_no_system": ([USER], {"tools": True, "output": Answer}),
    "schema_json_schema": ([SYS, USER], {"output": Answer}),
    "tool_choice_none": ([SYS, USER], {"tools": True, "output": Answer, "tool_choice": "none"}),
    "after_tool_result": ([SYS, USER, CALL, RESULT], {"tools": True, "output": Answer}),
    "repair_turn": ([SYS, USER, {"role": "assistant", "content": "not json"},
                     {"role": "user", "content": "Reply again with only the corrected JSON object."}], {"output": Answer}),
    "malformed_args_in_history": ([SYS, USER, {**CALL, "tool_calls": [{**CALL["tool_calls"][0], "function": {
        "name": "get_base_stat", "arguments": '{"pokemon": '}}]}, RESULT], {"tools": True}),
}


@pytest.mark.parametrize("thinking", [True, False], ids=["on", "off"])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_client_shape_renders(shape, thinking):
    msgs, kw = SHAPES[shape]
    assert render_or_error(body(msgs, thinking=thinking, **kw)) is None


@pytest.fixture
def fake(tmp_path):
    procs = []

    def make(faults=None, *args):
        (tmp_path / "faults.json").write_text(json.dumps(faults or {}))
        p, port = start("serve", "Qwen/Qwen3.5-9B", "--port", "0", *args,
                        env={"FAKE_VLLM_FAULTS": str(tmp_path / "faults.json"), "FAKE_VLLM_LOG": str(tmp_path / "log")})
        procs.append(p)
        return f"http://127.0.0.1:{port}/v1"
    tracing.start_run("test", cfg=settings.TracingCfg(langfuse=False), runs_dir=tmp_path / "runs")
    yield make
    tracing.end_run()
    for p in procs:
        p.kill()


def keys(x):
    """The key structure of a JSON value (dict keys recursively, first list item)."""
    if isinstance(x, dict):
        return {k: keys(v) for k, v in x.items()}
    return [keys(x[0])] if isinstance(x, list) and x else None


def raw(url, b):
    req = urllib.request.Request(url + "/chat/completions", json.dumps(b).encode(), {
        "Content-Type": "application/json", "Authorization": f"Bearer {__import__('os').environ['VLLM_API_KEY']}"})
    return json.load(urllib.request.urlopen(req))


def test_fake_vllm_shapes_match_recorded(fake):
    url = fake()
    flat = lambda b: {**{k: v for k, v in b.items() if k != "extra_body"}, **b.get("extra_body", {})}   # as the SDK sends it
    call = raw(url, flat(body([SYS, USER], tools=True, output=Answer)))
    answer = raw(url, flat(body([SYS, USER, CALL, RESULT], tools=True, output=Answer)))
    assert keys(call) == keys(RECORDED["tool_call_thinking_on"])
    assert keys(answer)["choices"] == keys(RECORDED["answer_thinking_on"])["choices"]
    assert Answer.model_validate_json(answer["choices"][0]["message"]["content"])


def test_client_round_trip_tool_call_then_answer(fake):
    c = client(fake())
    r = c.chat([SYS, USER], tools=TOOLS, output=Answer)
    assert r.tool_calls[0].name == "get_base_stat" and r.tool_calls[0].arguments == {"pokemon": "x", "stat": "x"}
    r = c.chat([SYS, USER, CALL, RESULT], tools=TOOLS, output=Answer)
    assert r.parsed is not None and r.usage["reasoning_tokens"] > 0


def test_unknown_model_is_404(fake):
    c = client(fake())
    c.model = "ft-main"   # merged mode served only the base
    with pytest.raises(Exception, match="404.*does not exist"):
        c.chat([SYS, USER])


@pytest.mark.parametrize("faults,expect", [
    ({"status_all": 400}, "API 400"),
    ({"status_all": 500}, "API 500"),
])
def test_server_status_faults(fake, faults, expect):
    with pytest.raises(Exception, match=expect) as e:
        client(fake(faults)).chat([SYS, USER])
    assert not isinstance(e.value, guards.PolicyStop)


def test_server_dies_mid_run(fake):
    c = client(fake({"die_after": 1}))
    c.chat([SYS, USER])
    with pytest.raises(Exception) as e:
        c.chat([SYS, USER])
    assert getattr(e.value, "transient", False)   # a dropped connection is retried by the client, then the row errors


def test_content_filter_stops_everything(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    with pytest.raises(guards.PolicyStop):
        client(fake({"finish": "content_filter"})).chat([SYS, USER])
    assert (tmp_path / "POLICY_STOP.md").exists()


def test_long_prompt_is_400(fake):
    with pytest.raises(Exception, match="maximum context length"):
        client(fake({}, "--max-model-len", "50")).chat([SYS, {"role": "user", "content": "x " * 400}])


def test_wrong_key_is_401(fake, monkeypatch):
    url = fake()
    monkeypatch.setenv("VLLM_API_KEY", "not-the-servers-key")
    with pytest.raises(Exception, match="401"):
        client(url).chat([SYS, USER])


def test_cached_tokens_only_with_the_details_flag(fake):
    """vLLM reports prompt_tokens_details.cached_tokens only with --enable-prompt-tokens-details (null otherwise, as
    recorded); a repeated long prefix is served from cache in whole match units (576 for this hybrid model; plan 48)."""
    flat = lambda b: {**{k: v for k, v in b.items() if k != "extra_body"}, **b.get("extra_body", {})}   # noqa: E731
    long_user = {"role": "user", "content": "Pikachu " * 2000}
    for args, unit in (((), None), (("--enable-prompt-tokens-details",), 576),
                       (("--enable-prompt-tokens-details", "--prefix-match-unit", "64"), 64)):
        url = fake(None, *args)
        first = raw(url, flat(body([SYS, long_user])))
        again = raw(url, flat(body([SYS, long_user, {"role": "assistant", "content": "ok"}, USER])))
        if unit is None:
            assert again["usage"]["prompt_tokens_details"] is None
            continue
        assert first["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
        cached = again["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert cached > 0 and cached % unit == 0 and cached <= again["usage"]["prompt_tokens"]


def test_rejected_flag_stops_the_server(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_REJECT", "prefix-match-unit")
    with pytest.raises(AssertionError, match="did not start"):
        start("serve", "Qwen/Qwen3.5-9B", "--port", "0", "--prefix-match-unit", "64")


# ------------------------------------------------------------------ R12 (plan 55 Task 2)
METRIC_KEYS = {"time_to_first_token_ms", "generation_time_ms", "queue_time_ms", "mean_itl_ms", "tokens_per_second"}


def test_fake_vllm_metrics_fields(fake):
    c = client(fake({}, "--enable-per-request-metrics"))
    r = c.chat([SYS, USER])
    assert set(r.metrics) == METRIC_KEYS and r.metrics["generation_time_ms"] > 0
    assert client(fake()).chat([SYS, USER]).metrics is None          # the flag is off by default, as in vLLM


def test_fake_vllm_nometrics_fault(fake):
    assert client(fake({"nometrics": True}, "--enable-per-request-metrics")).chat([SYS, USER]).metrics is None


def test_fake_vllm_rejects_metrics_with_disable_log_stats():
    with pytest.raises(AssertionError, match="did not start"):
        start("serve", "Qwen/Qwen3.5-9B", "--port", "0", "--enable-per-request-metrics", "--disable-log-stats")


def test_fake_vllm_thinking_budget_caps_reasoning(fake):
    url = fake({"reasoning_tokens": 40})
    c = client(url)
    c.thinking_budget = 16
    assert c.chat([SYS, USER]).usage["reasoning_tokens"] == 16
    c.thinking_budget = None
    assert c.chat([SYS, USER]).usage["reasoning_tokens"] == 40
    c2 = client(fake({"reasoning_tokens": 40, "budget_ignored": True}))
    c2.thinking_budget = 16
    assert c2.chat([SYS, USER]).usage["reasoning_tokens"] == 40   # a build that ignores the budget


def test_fake_vllm_spec_counters(fake):
    url = fake({}, "--speculative-config", '{"method":"mtp","num_speculative_tokens":1}')
    client(url).chat([SYS, USER])
    m = urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/metrics").read().decode()
    for n in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
              "vllm:spec_decode_num_accepted_tokens_total"):
        assert n in m

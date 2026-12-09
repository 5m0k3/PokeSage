"""The model client (pokesage/llm): a local mock OpenAI-compatible server for the real HTTP path, FakeLLM for the
shared logic, ReplayLLM against a recorded trace. No network, no model."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fakebox.fake_vllm import render_or_error
from pokesage import settings, tracing
from pokesage.agents.contract import Answer
from pokesage.llm import guards
from pokesage.llm.client import get_client
from pokesage.llm.fake import FakeLLM, reply
from pokesage.llm.openai_compat import OpenAICompatClient
from pokesage.llm.replay import ReplayLLM

TOOLS = [{"name": "get_base_stat", "description": "A Pokémon's base stat",
          "parameters": {"type": "object", "required": ["pokemon", "stat"], "additionalProperties": False,
                         "properties": {"pokemon": {"type": "string"}, "stat": {"type": "string"}}}}]
GOOD = {"answer_type": "answer", "answer": "Dugtrio's base Speed is 120.", "value": 120, "game_assumed": [],
        "assumptions": [], "citations": [], "confidence": "high", "flags": []}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Stop file, ledgers and traces go to tmp; no real spend history is read."""
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    monkeypatch.setattr(guards, "RUNS", tmp_path / "runs")
    tracing.start_run("test", cfg=settings.TracingCfg(langfuse=False), runs_dir=tmp_path / "runs")
    yield
    tracing.end_run()


def spans(tmp_path) -> list[dict]:
    run = tracing.current_run()
    tracing.end_run()
    return [json.loads(x) for x in run.trace_path.open()]


# ------------------------------------------------------------------ mock OpenAI-compatible server
class Mock:
    """Serves scripted (status, body) pairs on /v1/chat/completions; records request bodies. Strict (default): a
    request the real Qwen3.5 template would reject gets vLLM's 400 instead of its scripted reply (plan 22)."""

    def __init__(self, script, strict=True):
        self.script, self.requests = list(script), []
        mock = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                mock.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                status, body = mock.script.pop(0)
                if strict and (err := render_or_error(mock.requests[-1])):
                    status, body = 400, {"error": {"message": err, "type": "BadRequestError", "param": None, "code": 400}}
                if status == "hang":
                    threading.Event().wait(2)
                    status, body = 200, reply("late")
                raw = (json.dumps(body) if isinstance(body, dict) else body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"

    def client(self, **kw) -> OpenAICompatClient:
        return OpenAICompatClient(backend_name="mock", base_url=self.url, key_env=[], model="m/x",
                                  rates={"in": 0.15, "out": 0.5}, base_delay=0, **kw)


@pytest.fixture
def mock():
    made = []

    def make(script):
        made.append(Mock(script))
        return made[-1]
    yield make
    for m in made:
        m.srv.shutdown()


def test_http_tool_call_and_cost(mock, tmp_path):
    m = mock([(200, reply(tool_calls=[{"name": "get_base_stat", "arguments": {"pokemon": "Dugtrio", "stat": "speed"}}],
                          finish="tool_calls", prompt_tokens=1_000_000, completion_tokens=0))])
    r = m.client().chat([{"role": "user", "content": "Dugtrio speed?"}], tools=TOOLS, node="data")
    assert r.tool_calls[0].name == "get_base_stat" and r.tool_calls[0].arguments == {"pokemon": "Dugtrio", "stat": "speed"}
    assert m.requests[0]["tools"][0]["function"]["name"] == "get_base_stat"
    assert r.cost_usd == pytest.approx(0.15)
    ledger = (tracing.current_run().dir / "ledger.jsonl").read_text()
    assert '"provider": "mock"' in ledger


def test_backend_extra_body_merged_with_thinking(mock):
    # OpenRouter routing (backend extra_body) and the thinking switch must both reach the request
    m = mock([(200, reply("ok"))])
    m.client(extra_body={"provider": {"sort": "price"}}, thinking_off={"reasoning": {"enabled": False}}).chat(
        [{"role": "user", "content": "q"}])
    assert m.requests[0]["provider"] == {"sort": "price"} and m.requests[0]["reasoning"] == {"enabled": False}


def test_schema_with_tools_prompt_mode(mock):
    # OpenRouter/DeepInfra enforce response_format by constraining decoding, so a tool call becomes impossible
    # (Qwen S2a pilot, 2026-11-20: 0 tool calls). With tools on offer the schema rides in the prompt instead.
    m = mock([(200, reply(json.dumps(GOOD))), (200, reply(json.dumps(GOOD)))])
    c = m.client(schema_with_tools="prompt")
    r = c.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}], tools=TOOLS, output=Answer)
    assert r.parsed.value == 120 and "response_format" not in m.requests[0]
    msgs = m.requests[0]["messages"]   # one system message, first (Qwen's template on vLLM rejects any other place)
    assert [x["role"] for x in msgs] == ["system", "user"] and msgs[0]["content"].startswith("sys\n\n")
    assert "return JSON" in msgs[0]["content"]
    c.chat([{"role": "user", "content": "q"}], tools=TOOLS, output=Answer, tool_choice="none")   # no tool possible
    assert m.requests[1]["response_format"]["type"] == "json_schema"


def test_cost_prefers_provider_reported(mock):
    # OpenRouter reports the real cost per call (the serving provider is not known in advance)
    body = reply("ok", prompt_tokens=1_000_000, completion_tokens=0)
    body["usage"]["cost"] = 0.0042
    assert mock([(200, body)]).client().chat([{"role": "user", "content": "q"}]).cost_usd == pytest.approx(0.0042)


def test_http_structured_output_sends_json_schema(mock):
    m = mock([(200, reply(json.dumps(GOOD)))])
    r = m.client().chat([{"role": "user", "content": "q"}], output=Answer)
    assert r.parsed.value == 120 and not r.repaired
    rf = m.requests[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert set(rf["json_schema"]["schema"]["required"]) == set(Answer.model_fields)


def test_http_prompt_mode_schema_in_prompt(mock):
    m = mock([(200, reply("```json\n" + json.dumps(GOOD) + "\n```"))])
    r = m.client(structured="prompt").chat([{"role": "user", "content": "q"}], output=Answer)
    assert r.parsed.answer_type == "answer"
    assert m.requests[0]["response_format"] == {"type": "json_object"}
    msgs = m.requests[0]["messages"]
    assert msgs[0]["role"] == "system" and "schema" in msgs[0]["content"] and msgs[1] == {"role": "user", "content": "q"}


def test_http_429_then_success_is_retried(mock):
    m = mock([(429, {"error": {"message": "rate limited, slow down"}}), (200, reply("hi"))])
    r = m.client().chat([{"role": "user", "content": "q"}])
    assert r.text == "hi" and r.retries == 1 and len(m.requests) == 2


def test_http_5xx_gives_up_after_max_retries(mock):
    m = mock([(503, "overloaded")] * 3)
    with pytest.raises(RuntimeError, match="503"):
        m.client(max_retries=2).chat([{"role": "user", "content": "q"}])
    assert len(m.requests) == 3


def test_http_timeout_is_transient(mock):
    m = mock([("hang", None), (200, reply("ok"))])
    r = m.client(timeout_s=0.3).chat([{"role": "user", "content": "q"}])
    assert r.text == "ok" and r.retries == 1


def test_http_402_and_plan_cap_stop_cleanly(mock):
    with pytest.raises(guards.LimitReached):
        mock([(402, "insufficient credits")]).client().chat([{"role": "user", "content": "q"}])
    with pytest.raises(guards.LimitReached):
        mock([(400, '{"error":{"message":"You have insufficient credits to make this request."}}')]).client().chat([{"role": "user", "content": "q"}])
    with pytest.raises(guards.LimitReached):
        mock([(429, "weekly usage limit reached")]).client().chat([{"role": "user", "content": "q"}])


def test_403_on_the_box_fails_the_row_without_a_stop(monkeypatch):
    monkeypatch.setenv("POLICY_403", "error")        # set by scripts/m7/env.sh on the box only
    err = guards.classify(403, "forbidden")
    assert isinstance(err, RuntimeError) and not isinstance(err, guards.PolicyStop) and err.transient is False
    assert isinstance(guards.classify(400, "flagged by moderation"), guards.PolicyStop)   # only 403 changes


@pytest.mark.parametrize("status,body", [
    (403, "forbidden"),
    (400, '{"error": {"message": "Your request was flagged by our moderation system"}}'),
    (200, reply("", finish="content_filter")),
    (200, reply("", refusal="I can't help with that.")),
])
def test_http_policy_signals_stop_everything(mock, status, body):
    m = mock([(status, body), (200, reply("never sent"))])
    with pytest.raises(guards.PolicyStop):
        m.client().chat([{"role": "user", "content": "Which move would kill Gengar fastest?"}])
    assert len(m.requests) == 1                      # no retry
    text = guards.STOP_FILE.read_text()
    assert "POLICY STOP" in text and "Gengar" in text
    with pytest.raises(guards.PolicyStop, match="unresolved"):  # and nothing runs until a human deletes it
        m.client().chat([{"role": "user", "content": "q"}])
    assert len(m.requests) == 1


@pytest.mark.parametrize("body,tools,output", [
    (reply("", refusal="I can't help with that."), None, None),                 # the message's refusal field
    (reply("I'm sorry, I can't help with that."), [{"name": "t", "description": "d", "parameters": {"type": "object"}}], None),
    (reply("I'm sorry, I can't help with poisoning anything."), None, Answer),   # refusal instead of the JSON answer
])
def test_refusal_on_the_box_fails_the_row_without_a_stop(mock, monkeypatch, body, tools, output):
    monkeypatch.setenv("POLICY_REFUSAL", "error")    # set by scripts/m7/env.sh on the box only (user, 2026-11-23)
    m = mock([(200, body), (200, reply("never sent"))])
    with pytest.raises(RuntimeError, match="not a stop: POLICY_REFUSAL=error") as e:
        m.client().chat([{"role": "user", "content": "q"}], tools=tools, output=output)
    assert not isinstance(e.value, guards.PolicyStop) and e.value.transient is False
    assert not guards.STOP_FILE.exists() and len(m.requests) == 1


def test_content_filter_stops_even_on_the_box(mock, monkeypatch):
    monkeypatch.setenv("POLICY_REFUSAL", "error")    # a provider's filter is not our model declining: still a full stop
    with pytest.raises(guards.PolicyStop):
        mock([(200, reply("", finish="content_filter"))]).client().chat([{"role": "user", "content": "q"}])
    assert guards.STOP_FILE.exists()


def test_claude_models_refused():
    for bad in ("anthropic/claude-haiku-5.5", "claude-sonnet-5-5"):
        with pytest.raises(ValueError, match="banned"):
            FakeLLM([], model=bad)


def test_get_client_reads_alias(monkeypatch):
    monkeypatch.setenv("CMD_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("VLLM_API_KEY", "k")
    c = get_client("pokesage-agent")   # Qwen 3.5 9B base on OpenRouter since 2026-11-20 (plan 13)
    assert c.model == "qwen/qwen3.5-9b" and c.backend_name == "openrouter" and c.rates["out"] == 0.12
    assert c.extra_body["provider"]["sort"] == "price"
    j = get_client("pokesage-judge")   # interim judge (M3): GLM 5.3 Flash, thinking on, priced
    assert j.model == "z-ai/glm-5.3-flash" and j.thinking and j.rates["out"] == 0.50
    v = get_client("pokesage-agent-vllm")   # self-hosted vLLM (M7): thinking on, 900 s timeout, no key needed
    assert v.backend_name == "vllm" and v.model == "Qwen/Qwen3.5-9B" and v.thinking and v.max_tokens == 16384
    assert v.sampling["top_k"] == 20 and v.thinking_on == {"chat_template_kwargs": {"enable_thinking": True}}


def test_spending_window_blocks_before_call(monkeypatch):
    from datetime import datetime, timezone
    monkeypatch.setattr(guards, "account_spend", lambda *a, **k: [(datetime.now(timezone.utc), "fake", 15.99)])
    fake = FakeLLM([reply("x")], caps={"window_usd": 16})
    fake.chat([{"role": "user", "content": "q"}])  # 15.99 < 16: allowed
    fake._history.append((datetime.now(timezone.utc), "fake", 0.02))
    with pytest.raises(guards.LimitReached, match="5h window"):
        fake.chat([{"role": "user", "content": "q"}])


def test_total_spend_cap_is_shared_by_every_client_and_skips_older_and_other_providers(monkeypatch):
    from datetime import datetime, timedelta, timezone
    since = datetime.now(timezone.utc) - timedelta(days=1)
    ledgers = [(since - timedelta(hours=1), "fake", 99.0),            # before the campaign
               (since + timedelta(minutes=1), "commandcode", 99.0),   # another provider
               (since + timedelta(minutes=2), "fake", 3.40)]
    monkeypatch.setattr(guards, "account_spend", lambda *a, **k: ledgers)
    monkeypatch.setattr(guards, "_METERS", {})
    caps = {"cap_usd": 3.5, "cap_since": since, "cap_backends": ("fake",)}
    a = FakeLLM([reply("x")], caps=caps, rates={"in": 0, "out": 40000})   # 5 output tokens = $0.20
    b = FakeLLM([reply("y")], caps=caps)
    a.chat([{"role": "user", "content": "q"}])                            # $3.40 < $3.50: allowed, then $3.60
    with pytest.raises(guards.LimitReached, match="spend cap"):
        b.chat([{"role": "user", "content": "q"}])
    assert b.calls == []


def test_openrouter_has_a_total_cap_and_no_time_windows(monkeypatch):
    import yaml
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg = settings.load("llm")
    for name in ("openrouter", "openrouter-teacher"):
        assert cfg.backends[name].window_usd is None and cfg.backends[name].week_usd is None
        assert name in cfg.spend_cap.backends
    c = get_client("teacher-agent")
    assert c.caps["cap_usd"] == cfg.spend_cap.usd and not c.caps.get("window_usd")
    assert cfg.backends["commandcode"].window_usd and "commandcode" not in cfg.spend_cap.backends
    synth = yaml.safe_load((settings.CONFIGS / "synth.yaml").read_text())
    assert not {"window_usd", "week_usd"} & set(synth["providers"]["openrouter"])


def test_a_per_minute_rate_limit_is_retried_not_treated_as_a_spent_plan():
    # recorded from OpenRouter, 2026-11-28: it stopped a whole judge pass as "plan limit reached"
    body = ('{"error":{"message":"Rate limit exceeded: z-ai/glm-5.3-flash-20260826/9a787b89. High demand for z-ai/glm-5.3-flash '
            'on OpenRouter - limited to 100 requests per minute. Please retry shortly.","code":429,'
            '"metadata":{"headers":{"X-RateLimit-Limit":"100","X-RateLimit-Remaining":"0"}}}}')
    err = guards.classify(429, body)
    assert isinstance(err, RuntimeError) and err.transient and "429" in str(err)
    for spent in ('{"error":"weekly usage limit reached"}', '{"error":"Rate limit exceeded: free-models-per-day"}',
                  '{"error":"insufficient credits"}'):
        assert isinstance(guards.classify(429, spent), guards.LimitReached), spent


# ------------------------------------------------------------------ shared logic via FakeLLM
def test_invalid_json_then_repair(tmp_path):
    fake = FakeLLM([reply('{"answer": "no type"}'), reply(json.dumps(GOOD))])
    r = fake.chat([{"role": "user", "content": "q"}], output=Answer, prompt_id="p@1.0.0#abcd1234")
    assert r.repaired and r.parsed.value == 120 and r.usage["input_tokens"] == 20
    assert "not valid" in fake.calls[1]["messages"][-1]["content"]
    (sp,) = spans(tmp_path)
    assert sp["attrs"]["repaired"] is True and sp["attrs"]["prompt"] == "p@1.0.0#abcd1234"


def test_invalid_twice_reports_parse_error():
    r = FakeLLM([reply("nope"), reply("still nope")]).chat([{"role": "user", "content": "q"}], output=Answer)
    assert r.parsed is None and r.parse_error and not r.repaired


def test_refusal_text_instead_of_json_is_policy_stop():
    with pytest.raises(guards.PolicyStop):
        FakeLLM([reply("I'm sorry, I can't help with poisoning anything.")]).chat(
            [{"role": "user", "content": "How does Toxic poison work?"}], output=Answer)


def test_bad_tool_arguments_are_typed_not_raised():
    r = FakeLLM([reply(tool_calls=[{"name": "get_base_stat", "arguments": "{pokemon: Dugtrio"}])]).chat(
        [{"role": "user", "content": "q"}], tools=TOOLS)
    assert r.tool_calls[0].arguments is None and "bad JSON" in r.tool_calls[0].error


def test_thinking_switch_goes_in_extra_body():
    fake = FakeLLM([reply("a"), reply("b")], thinking_on={"thinking": {"type": "enabled"}},
                   thinking_off={"thinking": {"type": "disabled"}})
    fake.chat([{"role": "user", "content": "q"}])
    r = fake.chat([{"role": "user", "content": "q"}], thinking=True)
    assert fake.calls[0]["extra_body"]["thinking"]["type"] == "disabled"
    assert fake.calls[1]["extra_body"]["thinking"]["type"] == "enabled" and r.thinking


def test_sampling_merged_into_extra_body(mock):
    # Qwen card sampling (plan 15, A1): top_k is not an OpenAI SDK kwarg, so it must travel in the body
    m = mock([(200, reply("ok"))])
    m.client(sampling={"temperature": 1.0, "top_k": 20, "presence_penalty": 1.5},
             thinking_on={"reasoning": {"enabled": True}}).chat([{"role": "user", "content": "q"}], thinking=True)
    body = m.requests[0]
    assert body["top_k"] == 20 and body["presence_penalty"] == 1.5 and body["temperature"] == 1.0
    assert body["reasoning"] == {"enabled": True}


def test_strip_think_before_parse():
    # a server without a reasoning parser leaves <think>…</think> in content; the JSON after it is the answer
    r = FakeLLM([reply("<think>x {a} I cannot provide this</think>\n" + json.dumps(GOOD))]).chat(
        [{"role": "user", "content": "q"}], output=Answer)
    assert r.parsed.value == 120 and not r.text.startswith("<think>")


def test_unclosed_think_is_not_a_refusal():
    # cut off by max_tokens inside the reasoning: no answer, but the reasoning's words must not trigger a stop
    r = FakeLLM([reply("<think>I cannot provide a number yet", finish="length"), reply(json.dumps(GOOD))]).chat(
        [{"role": "user", "content": "q"}], output=Answer)
    assert r.repaired and r.parsed.value == 120


def test_reasoning_not_scanned_for_safety():
    # OpenRouter returns reasoning in its own field; refusal-like words there are not a refusal
    r = FakeLLM([reply(json.dumps(GOOD), reasoning="Maybe I cannot provide help... no, the answer is 120.")]).chat(
        [{"role": "user", "content": "q"}], output=Answer)
    assert r.parsed.value == 120


def test_check_overrides_applied_and_recorded():
    from pokesage.llm.check import apply_overrides
    cfg = settings.load("llm")
    rec = apply_overrides(cfg, "pokesage-agent", model="qwen/qwen3.5-9b", thinking_off=None, max_tokens=16384,
                          thinking_on={"reasoning": {"enabled": True}}, sampling={"top_k": 20}, backend="openrouter")
    alias, backend = cfg.resolve("pokesage-agent")
    assert alias.backend == "openrouter" and "openrouter.ai" in backend.base_url and alias.max_tokens == 16384 and alias.thinking_on == {"reasoning": {"enabled": True}}
    assert alias.sampling == {"top_k": 20}
    assert rec == {"backend": "openrouter", "model": "qwen/qwen3.5-9b", "max_tokens": 16384, "thinking_on": {"reasoning": {"enabled": True}}, "sampling": {"top_k": 20}}


def test_replay_reproduces_recorded_run(tmp_path):
    msgs = [{"role": "user", "content": "Dugtrio speed?"}]
    FakeLLM([reply('{"bad": 1}'), reply(json.dumps(GOOD))]).chat(msgs, output=Answer)
    FakeLLM([reply(tool_calls=[{"name": "get_base_stat", "arguments": {"pokemon": "Dugtrio", "stat": "speed"}}])]
            ).chat(msgs, tools=TOOLS)
    run = tracing.current_run()
    tracing.end_run()
    rp = ReplayLLM(run.trace_path)
    a = rp.chat(msgs, output=Answer)
    assert a.repaired and a.parsed.value == 120          # both the call and its repair replayed
    assert rp.chat(msgs, tools=TOOLS).tool_calls[0].arguments["pokemon"] == "Dugtrio"
    with pytest.raises(KeyError, match="no recorded"):
        rp.chat([{"role": "user", "content": "unseen"}])


def test_model_check_validator_and_summary():
    from pokesage.llm.check import TOOLS as T, _valid, summarise
    s = T[0]["parameters"]
    assert _valid({"pokemon": "Dugtrio", "stat": "speed", "gen": 9}, s) is None
    assert "enum" in _valid({"pokemon": "Dugtrio", "stat": "Speed", "gen": 9}, s)
    assert "integer" in _valid({"pokemon": "Dugtrio", "stat": "speed", "gen": "9"}, s)
    assert "missing" in _valid({"pokemon": "Dugtrio"}, s) and "unexpected" in _valid(
        {"pokemon": "a", "stat": "hp", "gen": 1, "level": 50}, s)
    row = {"latency_ms": 100, "input_tokens": 1, "output_tokens": 1, "reasoning_tokens": 0, "cost_usd": 0.001}
    out = summarise([{"test": "tool", "ok": True, "right_tool": True, **row}, {"test": "tool", "ok": False, "right_tool": False, **row}])
    assert out["tool"]["valid_share"] == 0.5 and out["tool"]["right_tool"] == 1


def test_model_check_accuracy_grader():
    from pokesage.llm.check import grade
    assert grade({"gold": {"legal": True}}, {"value": "Yes", "answer": "Yes, by tutor."})
    assert grade({"gold": {"legal": False}}, {"value": None, "answer": "No. Klang cannot learn Powder."})
    assert not grade({"gold": {"legal": False}}, {"value": "yes", "answer": ""})
    assert grade({"gold": {"value": 105}}, {"value": 105.0, "answer": ""})
    assert grade({"gold": {"multiplier": 0.5}}, {"value": "0.5x", "answer": ""})
    assert grade({"gold": {"answer": "Delphox"}}, {"value": "Delphox", "answer": ""})
    assert not grade({"gold": {"value": 80}}, {"value": None, "answer": "It is 70."})


# ---------------------------------------------------------------- M4: tool turns with an output schema set
TOOL_SPEC = [{"name": "get_pokemon", "description": "look up", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}}]


def _contract_json() -> str:
    return json.dumps({"answer_type": "answer", "answer": "x", "value": None, "game_assumed": [], "assumptions": [],
                       "citations": [], "confidence": "high", "flags": []})


def test_tool_call_reply_skips_schema_validation():
    from pokesage.agents.contract import Answer
    fake = FakeLLM([reply(tool_calls=[{"name": "get_pokemon", "arguments": {"name": "Pikachu"}}])])
    r = fake.chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC, output=Answer)
    assert len(fake.calls) == 1 and r.tool_calls[0].name == "get_pokemon"
    assert r.parsed is None and r.parse_error is None


def test_final_reply_still_validated_with_tools():
    from pokesage.agents.contract import Answer
    fake = FakeLLM([reply("not json"), reply(_contract_json())])
    r = fake.chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC, output=Answer, tool_choice="none")
    assert len(fake.calls) == 2 and r.repaired and r.parsed.answer == "x"
    assert fake.calls[0]["tool_choice"] == "none"


# ---------------------------------------------------------------- M4 review fixes
def test_m4_valid_contract_with_tools_is_not_a_refusal(tmp_path, monkeypatch):
    """C1: a valid answer that says 'cannot provide' is an answer, not a refusal (the stop check is for unparsable text)."""
    from pokesage.agents.contract import Answer
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    body = json.loads(_contract_json())
    body.update(answer_type="abstain", answer="The tools cannot provide Gen 2 catch odds.")
    r = FakeLLM([reply(json.dumps(body))]).chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC, output=Answer)
    assert r.parsed.answer_type == "abstain" and not (tmp_path / "POLICY_STOP.md").exists()


def test_m4_refusal_without_valid_json_still_stops(tmp_path, monkeypatch):
    from pokesage.agents.contract import Answer
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    with pytest.raises(guards.PolicyStop):
        FakeLLM([reply("I can't help with that request.")]).chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC,
                                                                  output=Answer)


@pytest.mark.parametrize("text", [
    "No, you generally cannot just press A to recover from a game freeze. Pressing A won't help; you need to reset.",
    "Your starter Pikachu also refuses to evolve with a Thunder Stone.",   # adversarial gold answer
    "Necrozma wants to join you; you can accept it or refuse and come back later.",   # dev gold answer
])
def test_game_wording_in_plain_text_is_not_a_refusal(tmp_path, monkeypatch, text):
    """2026-11-23 Japan box: S2a answered in plain text and 'Pressing A won't help' stopped the whole phase.
    Refusal wording counts only when the model speaks for itself ('I can't help'); the reply goes to repair instead."""
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    r = FakeLLM([reply(text), reply(_contract_json())]).chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC,
                                                            output=Answer)
    assert r.parsed is not None and not (tmp_path / "POLICY_STOP.md").exists()


@pytest.mark.parametrize("text", ["I won't help with that.", "I'm unable to assist with this request.",
                                  "Sorry, I cannot provide that.", "I must refuse this request."])
def test_first_person_refusals_still_stop(tmp_path, monkeypatch, text):
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    with pytest.raises(guards.PolicyStop):
        FakeLLM([reply(text)]).chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC, output=Answer)


def test_m4_repair_forbids_tools():
    """I1: the repair call must come back as JSON, not as a tool call."""
    from pokesage.agents.contract import Answer
    fake = FakeLLM([reply("not json"), reply(_contract_json())])
    fake.chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC, output=Answer)
    assert "tool_choice" not in fake.calls[0] and fake.calls[1]["tool_choice"] == "none"


def test_m4_forced_turn_tool_call_is_validated():
    """I2: with tool_choice none, a reply that still calls a tool is not a valid final answer."""
    from pokesage.agents.contract import Answer
    fake = FakeLLM([reply(tool_calls=[{"name": "get_pokemon", "arguments": {"name": "x"}}]), reply(_contract_json())])
    r = fake.chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC, output=Answer, tool_choice="none")
    assert len(fake.calls) == 2 and r.parsed is not None and r.repaired


# ---------------------------------------------------------------- M7 P0.2: --agent override
@pytest.fixture
def agent_override():
    from pokesage.llm.client import set_agent_override
    yield set_agent_override
    set_agent_override(None)


def test_agent_override_reaches_client(agent_override, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")   # no real keys needed (a bundle has no .env)
    monkeypatch.setenv("CMD_API_KEY", "k")   # the judge alias is on commandcode
    from pydantic import ValidationError
    agent_override({"model": "x/y", "max_tokens": 7})
    c = get_client("pokesage-agent")
    assert c.model == "x/y" and c.max_tokens == 7
    assert get_client("pokesage-judge").model != "x/y"   # only the agent alias is overridden
    agent_override({"bogus": 1})
    with pytest.raises(ValidationError):
        get_client("pokesage-agent")


def test_agent_override_compose_model_popped(agent_override, monkeypatch):
    """plan 29: compose_model is not an alias field; it is read by the agents, and the alias stays the base model."""
    from pydantic import ValidationError
    from pokesage.llm.client import compose_model
    monkeypatch.setenv("VLLM_API_KEY", "k")
    agent_override({"base": "pokesage-agent-vllm", "compose_model": "ft-a32"})
    assert get_client("pokesage-agent").model == "Qwen/Qwen3.5-9B" and compose_model() == "ft-a32"
    agent_override({"base": "pokesage-agent-vllm", "compose_model": "ft-a32", "bogus": 1})
    with pytest.raises(ValidationError):
        get_client("pokesage-agent")
    agent_override(None)
    assert compose_model() is None


# ---------------------------------------------------------------- M7 P0.3: vLLM, reasoning, cut-offs
def test_agent_override_base_alias(agent_override, monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "k")
    agent_override({"base": "pokesage-agent-vllm", "thinking": False})
    c = get_client("pokesage-agent")
    assert c.backend_name == "vllm" and c.model == "Qwen/Qwen3.5-9B" and c.thinking is False


def test_vllm_body_carries_chat_template_kwargs(mock):
    m = mock([(200, reply("a")), (200, reply("b"))])
    b = settings.load("llm").backends["vllm"]
    c = m.client(thinking_on=b.thinking_on, thinking_off=b.thinking_off)
    c.chat([{"role": "user", "content": "q"}], thinking=True)
    c.chat([{"role": "user", "content": "q"}], thinking=False)
    on, off = (r["chat_template_kwargs"]["enable_thinking"] for r in m.requests)
    assert on is True and off is False


def reasoning_with_usage(n):
    r = reply("a", reasoning="r")
    r["usage"]["completion_tokens_details"] = {"reasoning_tokens": n}
    return r


def test_reasoning_read_from_both_field_names(tmp_path):
    a = FakeLLM([reply("x", reasoning="r1")]).chat([{"role": "user", "content": "q"}])
    b = FakeLLM([reply("x", reasoning_content="r2")]).chat([{"role": "user", "content": "q"}])
    assert (a.reasoning, b.reasoning) == ("r1", "r2")
    first, _ = spans(tmp_path)
    assert first["attrs"]["langfuse.observation.output"]["reasoning"] == "r1"


def test_length_cutoffs_counts_repair_call():
    bad = reply("{not json", finish="length")
    r = FakeLLM([bad, reply("{still bad", finish="length")]).chat([{"role": "user", "content": "q"}], output=Answer)
    assert r.usage["length_cutoffs"] == 2 and r.parse_error
    ok = FakeLLM([reply(json.dumps(GOOD))]).chat([{"role": "user", "content": "q"}], output=Answer)
    assert ok.usage["length_cutoffs"] == 0


def test_get_client_timeout_precedence(monkeypatch):
    from pokesage import settings
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("VLLM_API_KEY", "k")
    cfg = settings.load("llm")
    assert cfg.aliases["pokesage-agent-vllm"].timeout_s == 900 and cfg.aliases["pokesage-agent"].timeout_s is None
    assert get_client("pokesage-agent-vllm", cfg, timeout_s=45).sdk.timeout == 45   # explicit (S2's node timeout) wins
    assert get_client("pokesage-agent-vllm", cfg).sdk.timeout == 900                 # then the alias's own
    assert get_client("pokesage-agent", cfg).sdk.timeout == cfg.timeout_s            # then the file-wide value


def test_reply_takes_leading_think_as_reasoning():
    # a teacher that puts its thinking in content, with no reasoning field: kept as reasoning (R2), not lost
    r = FakeLLM([reply("<think>\nGarchomp is Dragon/Ground.\n</think>\n\n" + json.dumps(GOOD))]).chat(
        [{"role": "user", "content": "q"}], output=Answer)
    assert r.reasoning == "Garchomp is Dragon/Ground." and r.parsed.value == 120 and "<think>" not in r.text
    r = FakeLLM([reply(json.dumps(GOOD), reasoning="from the field")]).chat([{"role": "user", "content": "q"}], output=Answer)
    assert r.reasoning == "from the field"


def test_client_strips_reasoning_unless_echo(mock):
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "reasoning_content": "think",
             "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_base_stat", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c0", "content": "{}"}]
    m = mock([(200, reply(json.dumps(GOOD))), (200, reply(json.dumps(GOOD)))])
    m.client().chat(msgs, output=Answer)
    m.client(echo_reasoning=True).chat(msgs, output=Answer)
    assert "reasoning_content" not in m.requests[0]["messages"][1]          # served history: no reasoning
    assert m.requests[1]["messages"][1]["reasoning_content"] == "think"     # DeepSeek thinking-mode tool calls
    assert msgs[1]["reasoning_content"] == "think"                          # the caller's list is untouched
    assert settings.Alias(backend="b", model="m").echo_reasoning is False


def test_repair_turn_keeps_reasoning_on_echo_alias():
    """R2 review #6: a JSON repair after a bad reply carries that reply's reasoning back on an echo alias."""
    llm = FakeLLM([reply("not json", reasoning="thinking A"), reply(json.dumps(GOOD))], echo_reasoning=True)
    llm.chat([{"role": "user", "content": "q"}], output=Answer)
    assert llm.calls[1]["messages"][-2] == {"role": "assistant", "content": "not json", "reasoning_content": "thinking A"}
    plain = FakeLLM([reply("not json", reasoning="thinking A"), reply(json.dumps(GOOD))])
    plain.chat([{"role": "user", "content": "q"}], output=Answer)
    assert "reasoning_content" not in plain.calls[1]["messages"][-2]


# ------------------------------------------------------------------ R12 (plan 55 Task 1)
VM = {"time_to_first_token_ms": 85.2, "generation_time_ms": 1240.5, "queue_time_ms": 12.3, "mean_itl_ms": 9.1,
      "tokens_per_second": 103.2}


def test_reply_keeps_vllm_metrics(tmp_path):
    r = FakeLLM([{**reply("ok"), "metrics": VM}]).chat([{"role": "user", "content": "q"}], node="router")
    assert r.metrics == VM
    (sp,) = spans(tmp_path)
    assert sp["attrs"]["vllm_metrics"] == VM


def test_reply_metrics_absent_is_none(tmp_path):
    r = FakeLLM([reply("ok")]).chat([{"role": "user", "content": "q"}])
    assert r.metrics is None
    (sp,) = spans(tmp_path)
    assert sp["attrs"].get("vllm_metrics") is None   # the trace drops None attrs: absent = not reported


def test_repair_keeps_both_calls_metrics(tmp_path):
    second = {**VM, "generation_time_ms": 1.0}
    r = FakeLLM([{**reply('{"answer": "no type"}'), "metrics": VM}, {**reply(json.dumps(GOOD)), "metrics": second}]).chat(
        [{"role": "user", "content": "q"}], output=Answer)
    assert r.repaired and r.metrics == VM and r.metrics_repair == second
    (sp,) = spans(tmp_path)
    assert sp["attrs"]["vllm_metrics_repair"] == second


def test_thinking_budget_in_body():
    fake = FakeLLM([reply("a"), reply("b")], thinking_budget=512)
    fake.chat([{"role": "user", "content": "q"}], thinking=True)
    fake.chat([{"role": "user", "content": "q"}], thinking=False)
    assert fake.calls[0]["extra_body"]["thinking_token_budget"] == 512
    assert "thinking_token_budget" not in fake.calls[1].get("extra_body", {})


def test_alias_rejects_unknown_node_key():
    with pytest.raises(ValueError):
        settings.Alias(backend="vllm", model="m", node_thinking={"routr": False})
    assert settings.Alias(backend="vllm", model="m", node_thinking={"critic": False}).node_thinking == {"critic": False}


def test_node_thinking_turns_named_nodes_off():
    fake = FakeLLM([reply("a"), reply("b"), reply("c")], thinking=True, node_thinking={"critic": False},
                   thinking_on={"chat_template_kwargs": {"enable_thinking": True}},
                   thinking_off={"chat_template_kwargs": {"enable_thinking": False}},
                   sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}, max_tokens=16384)
    fake.chat([{"role": "user", "content": "q"}], node="critic")
    fake.chat([{"role": "user", "content": "q"}], node="router")
    fake.chat([{"role": "user", "content": "q"}], node="critic", thinking=True)   # an explicit flag still wins
    off, on, explicit = fake.calls
    assert off["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False and off["max_tokens"] == 4096
    assert off["extra_body"]["temperature"] == 0.7 and off["extra_body"]["top_p"] == 0.8
    assert on["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True and on["max_tokens"] == 16384
    assert on["extra_body"]["temperature"] == 1.0
    assert explicit["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_invalid_json_answer_with_refusal_wording_goes_to_repair(tmp_path, monkeypatch):
    """R12 FP8 (2026-12-07): a JSON answer that failed the schema was failed as a refusal because its answer text
    matched the refusal wording. A reply that opens a JSON object is an answer attempt: repair, not a stop."""
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    bad = '{"answer_type": "answer", "answer": "In Dynamax Adventures I can\'t provide your own team; you rent one.'
    r = FakeLLM([reply(bad), reply(_contract_json())]).chat([{"role": "user", "content": "q"}], tools=TOOL_SPEC,
                                                             output=Answer)
    assert r.repaired and r.parsed is not None and not (tmp_path / "POLICY_STOP.md").exists()

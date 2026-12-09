"""R4: the Dataset C teacher caller (plan 37), replayed against a real recorded CommandCode reply."""
import json
from pathlib import Path

import pytest

from pokesage.llm import guards
from pokesage.synth import teacher

FIX = Path(__file__).parent / "fixtures" / "qwen_cc"


class Resp:
    def __init__(self, status, body):
        self.status_code, self._b, self.text = status, body, json.dumps(body)

    def json(self):
        return self._b


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("commandcode_key", "cc-key"); monkeypatch.delenv("CMD_API_KEY", raising=False)
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    monkeypatch.setattr(guards, "account_spend", lambda *a, **k: [])


def real(kind="grounded"):
    return json.loads((FIX / f"{kind}.json").read_text())


def test_call_parses_real_reply_reasoning_and_cost():
    seen = {}
    r = teacher.call([{"role": "user", "content": "hi"}], json_mode=True, model="qwen-cc",
                     post=lambda url, **kw: seen.update(url=url, kw=kw) or Resp(200, real()))
    assert seen["url"].startswith("https://api.commandcode.ai/") and seen["kw"]["json"]["model"] == "qwen/qwen3.8-flash"
    assert seen["kw"]["json"]["reasoning_effort"] == "medium" and seen["kw"]["headers"]["Authorization"] == "Bearer cc-key"
    assert json.loads(r["content"])["answer"] and r["reasoning"]            # the thinking is kept apart from the answer
    u = real()["usage"]
    assert r["cost_usd"] == pytest.approx((u["prompt_tokens"] * 0.16 + u["completion_tokens"] * 0.47) / 1e6)


def test_call_maps_429_to_transient_and_refusal_to_policy_stop():
    with pytest.raises(RuntimeError) as e:
        teacher.call([], post=lambda *a, **k: Resp(429, {"error": {"message": "Upstream model provider is temporarily unavailable", "type": "rate_limit_error"}}))
    assert e.value.transient
    bad = real(); bad["choices"][0]["finish_reason"] = "content_filter"
    with pytest.raises(guards.PolicyStop):
        teacher.call([], post=lambda *a, **k: Resp(200, bad))


def test_run_retries_429_resumes_and_writes_ledger(tmp_path):
    calls = {"n": 0}

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            err = RuntimeError("API 429: temporarily unavailable"); err.transient = True; raise err
        return {"content": "x", "reasoning": "", "tool_calls": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "finish": "stop", "cost_usd": 0.001}

    jobs = [{"id": "a"}, {"id": "b"}]
    st = teacher.run(jobs, tmp_path, lambda j: {}, workers=1, call=flaky, sleep=lambda s: None)
    assert st["ok"] == 2 and st["n429"] == 1 and st["failed"] == 0
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 2
    st2 = teacher.run(jobs, tmp_path, lambda j: {}, workers=1, call=flaky, sleep=lambda s: None)
    assert st2["skipped"] == 2 and st2["ok"] == 0 and calls["n"] == 3   # a finished id is never called again


def test_run_policy_stop_writes_file_and_halts(tmp_path):
    def refuse(**kw):
        raise guards.PolicyStop("flagged")
    st = teacher.run([{"id": "a"}, {"id": "b"}], tmp_path, lambda j: {"messages": [{"role": "user", "content": "q"}]}, workers=1, call=refuse)
    assert "POLICY STOP" in st["stopped"] and guards.STOP_FILE.exists() and st["ok"] == 0
    assert teacher.run([{"id": "c"}], tmp_path, lambda j: {}, workers=1, call=refuse)["stopped"] == "POLICY_STOP.md exists"


def test_gate_climbs_while_clean_then_steps_down_until_it_holds():
    log = []
    g = teacher.Gate(start=16, floor=4, top=24, step=4, window=10, log=log.append)

    def window(n_err):
        for i in range(10):
            g.enter(); g.leave(i < n_err)
    window(0); window(0); assert g.limit == 24            # clean windows climb to the top
    window(3); assert g.limit == 20 and g.frozen          # 30% errors: down one step, climbing stops
    window(0); assert g.limit == 20                       # stable: hold
    window(1); assert g.limit == 16                       # 1 of 10 is above 5%: down again
    window(0); window(0); assert g.limit == 16           # never climbs back
    assert [e['limit'] for e in log] == [16, 20, 24, 20, 16]


def test_run_uses_the_configured_gate_and_logs_it(tmp_path, monkeypatch):
    from pokesage.synth import worker
    monkeypatch.setattr(teacher, "teacher", lambda part=None: ("qwen-cc", worker.or_models()["qwen-cc"]))   # only Qwen has a gate
    ok = lambda **kw: {"content": "x", "reasoning": "", "tool_calls": [], "usage": {}, "finish": "stop", "cost_usd": 0.0}   # noqa: E731
    teacher.run([{"id": str(i)} for i in range(5)], tmp_path, lambda j: {}, call=ok)
    first = json.loads((tmp_path / "gate.jsonl").read_text().splitlines()[0])
    assert first["limit"] == 8 and first["why"] == "start"
    assert worker.config()["dataset_c"]["gate"]["qwen-cc"]["top"] == 10


def test_call_reads_either_thinking_field_and_sends_a_strict_schema():
    body = real(); m = body["choices"][0]["message"]
    m["reasoning"] = m.pop("reasoning_content")          # Qwen3.8 27B's field name on CommandCode (measured 2026-11-26)
    seen = {}
    r = teacher.call([], schema={"type": "object"}, post=lambda url, **kw: seen.update(kw["json"]) or Resp(200, body))
    assert r["reasoning"] == m["reasoning"] and r["reasoning"]
    assert seen["response_format"]["type"] == "json_schema" and seen["response_format"]["json_schema"]["strict"] is True


def test_teacher_resolves_per_part_with_default(monkeypatch):
    monkeypatch.setattr(teacher, "config", lambda: {"dataset_c": {"generator": "deepseek-cc", "teachers": {"c2": "qwen-cc"}}})
    assert teacher.teacher("c2")[0] == "qwen-cc" and teacher.teacher("c4")[0] == "deepseek-cc" and teacher.teacher()[0] == "deepseek-cc"


def test_run_passes_the_parts_teacher_to_every_call(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "config", lambda: {"dataset_c": {"generator": "deepseek-cc", "teachers": {"c2": "qwen-cc"},
                                                                  "workers": {"qwen-cc": 2, "deepseek-cc": 2}}})
    seen = []
    ok = lambda **kw: seen.append(kw["model"]) or {"content": "x", "reasoning": "", "tool_calls": [], "usage": {}, "finish": "stop", "cost_usd": 0.0}   # noqa: E731
    teacher.run([{"id": "a"}], tmp_path, lambda j: {}, part="c2", call=ok)
    assert seen == ["qwen-cc"] and json.loads((tmp_path / "ledger.jsonl").read_text())["model"] == "qwen-cc"


def test_fake_teacher_never_posts(tmp_path, monkeypatch):
    (tmp_path / "results.jsonl").write_text(json.dumps({"id": "x", "ok": True, "content": "c", "reasoning": "r", "tool_calls": [],
                                                        "usage": {}, "finish": "stop", "cost_usd": 0.0}) + "\n")
    monkeypatch.setenv("PSAGE_FAKE_TEACHER", str(tmp_path))
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("posted"))   # noqa: E731
    assert teacher.call([{"role": "user", "content": "q"}], post=boom)["content"] == "c"


def test_env_teacher_overrides_one_run(monkeypatch):
    monkeypatch.setattr(teacher, "config", lambda: {"dataset_c": {"generator": "deepseek-cc", "teachers": {"c2": "deepseek-cc"}}})
    monkeypatch.setenv("PSAGE_TEACHER", "qwen-cc")
    assert teacher.teacher("c2")[0] == "qwen-cc"


def test_call_openrouter_sends_reasoning_and_prefers_usage_cost(monkeypatch):
    monkeypatch.setenv("openrouter_key", "or-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    seen = {}
    body = real()
    body["usage"]["cost"] = 0.00123
    r = teacher.call([{"role": "user", "content": "hi"}], json_mode=True, model="qwen",
                     post=lambda url, **kw: seen.update(url=url, kw=kw) or Resp(200, body))
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen["kw"]["headers"]["Authorization"] == "Bearer or-key"
    assert seen["kw"]["json"]["reasoning"] == {"max_tokens": 3000}
    assert seen["kw"]["json"]["provider"] == {"only": ["Alibaba"], "require_parameters": True}
    assert "reasoning_effort" not in seen["kw"]["json"]
    assert seen["kw"]["json"]["usage"] == {"include": True}
    assert r["cost_usd"] == pytest.approx(0.00123)


def test_call_deepseek_1017_pins_wafer_provider(monkeypatch):
    monkeypatch.setenv("openrouter_key", "or-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    seen = {}
    body = real()
    r = teacher.call([{"role": "user", "content": "hi"}], json_mode=True, model="deepseek-1017",
                     post=lambda url, **kw: seen.update(url=url, kw=kw) or Resp(200, body))
    assert seen["kw"]["json"]["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert seen["kw"]["json"]["provider"] == {"only": ["Wafer"], "require_parameters": True}

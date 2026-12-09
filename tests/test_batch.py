"""pokesage/llm/batch.py against a fake of OpenRouter's Batch API that enforces the documented contract and replies with
the shapes recorded from the real one (tests/fixtures/openrouter_batch.json). No network."""
import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pokesage import settings, tracing
from pokesage.llm import batch, guards
from pokesage.llm.client import get_client, set_batch
from pokesage.llm.openai_compat import OpenAICompatClient
from pokesage.synth import screen

FX = json.loads((Path(__file__).parent / "fixtures" / "openrouter_batch.json").read_text())
VERDICT = '{"verdict": "pass", "reason": ""}'


class Resp:
    def __init__(self, status, body):
        self.status_code, self.body, self.text = status, body, json.dumps(body)

    def json(self):
        return copy.deepcopy(self.body)


class FakeBatchAPI:
    """POST /batches and GET /batches/{id}. `reply(body)` -> the assistant text; `bend(result)` edits one result."""

    def __init__(self, reply=lambda body: VERDICT, final="completed", bend=lambda result: result, poll_errors=0):
        self.reply, self.final, self.bend, self.poll_errors = reply, final, bend, poll_errors
        self.submits, self.polls, self.lock = [], 0, threading.Lock()

    def post(self, url, headers=None, json=None, timeout=None):
        assert url.endswith("/api/v1/batches") and headers["Authorization"].startswith("Bearer ")
        assert list(json)[:3] == ["endpoint", "model", "provider"] and list(json)[-1] == "requests", list(json)
        assert json["endpoint"] == "/v1/chat/completions"
        ids = [r["custom_id"] for r in json["requests"]]
        assert len(ids) == len(set(ids)) and ids
        for r in json["requests"]:
            assert r["body"]["model"] == json["model"] and not {"extra_body", "provider", "usage"} & set(r["body"])
        with self.lock:
            self.submits.append(json)
            n = len(self.submits)
        return Resp(202, {**FX["submit"], "id": f"batch-{n}"})

    def get(self, url, headers=None, params=None, timeout=None):
        with self.lock:
            self.polls += 1
            if self.poll_errors:
                self.poll_errors -= 1
                return Resp(503, {"error": "temporarily unavailable"})
        n = int(url.rsplit("-", 1)[1])
        reqs = self.submits[n - 1]["requests"]
        if self.final is None:
            return Resp(200, {**FX["in_progress"], "id": f"batch-{n}"})
        if self.final != "completed":
            return Resp(200, {**FX["in_progress"], "id": f"batch-{n}", "status": self.final, "error": {"message": "bad request line"}})
        out = []
        for r in reversed(reqs):   # results come back in any order
            result = copy.deepcopy(FX["completed"]["results"][0])
            result["custom_id"] = r["custom_id"]
            result["response"]["body"]["choices"][0]["message"]["content"] = self.reply(r["body"])
            out.append(self.bend(result))
        return Resp(200, {**FX["completed"], "id": f"batch-{n}", "results": out})


@pytest.fixture(autouse=True)
def fast(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    monkeypatch.setattr(guards, "account_spend", lambda *a, **k: [])
    monkeypatch.setattr(guards, "_METERS", {})
    monkeypatch.setattr(batch, "QUIET_S", 0.3)
    monkeypatch.setattr(batch, "POLL_S", 0.01)
    monkeypatch.setattr(batch, "_BATCHERS", {})
    tracing.start_run("test", cfg=settings.TracingCfg(langfuse=False), runs_dir=tmp_path / "runs")
    yield
    set_batch(False)
    tracing.end_run()


def judge(monkeypatch, api):
    monkeypatch.setattr(batch, "requests", api)
    set_batch(True)
    return get_client("pokesage-train-judge")


def ask(client, text):
    return client.chat([{"role": "user", "content": text}], output=screen.ThinkVerdict, node="judge")


def test_calls_made_together_go_as_one_batch_and_match_by_id(monkeypatch):
    api = FakeBatchAPI(reply=lambda b: json.dumps({"verdict": "pass", "reason": b["messages"][-1]["content"]}), poll_errors=1)
    c = judge(monkeypatch, api)
    run = tracing.current_run()
    with ThreadPoolExecutor(5) as ex:
        got = list(ex.map(lambda i: ask(c, f"item {i}"), range(5)))
    assert [r.parsed.reason for r in got] == [f"item {i}" for i in range(5)]
    (sent,) = api.submits
    assert sent["provider"] == {"only": ["morph"], "allow_fallbacks": False} and sent["model"] == "z-ai/glm-5.3-flash"
    body = sent["requests"][0]["body"]
    # Morph stops thinking under response_format (measured 2026-11-28): the schema goes in the system message instead
    assert "response_format" not in body and body["reasoning"] == {"effort": "high"}
    assert body["messages"][0]["role"] == "system" and '"verdict"' in body["messages"][0]["content"]
    usage = FX["completed"]["results"][0]["response"]["body"]["usage"]
    assert got[0].cost_usd == pytest.approx((usage["prompt_tokens"] * 0.024 + usage["completion_tokens"] * 0.069) / 1e6)
    log = [json.loads(x) for x in (run.dir / "batches.jsonl").read_text().splitlines()]
    assert log[-1]["status"] == "completed" and log[-1]["id"] == "batch-1" and log[-1]["total"] == 5
    assert api.polls >= 2   # one 503 on the way did not lose the batch


def test_the_recorded_costs_are_reproduced_by_the_batch_rates():
    u = FX["completed"]["usage"]
    r = settings.load("llm").aliases["pokesage-train-judge"].batch.rates.rates()
    assert guards.cost_usd(u, r) == pytest.approx(u["cost"], rel=1e-3)


def test_a_failed_batch_and_a_failed_request_raise(monkeypatch):
    with pytest.raises(RuntimeError, match="batch-1 failed.*bad request line"):
        ask(judge(monkeypatch, FakeBatchAPI(final="failed")), "a")
    monkeypatch.setattr(batch, "_BATCHERS", {})
    err = {"type": "invalid_request_error", "message": "max_tokens is greater than the model limit"}
    with pytest.raises(RuntimeError, match="max_tokens is greater"):
        ask(judge(monkeypatch, FakeBatchAPI(bend=lambda r: {**r, "response": None, "error": err})), "b")
    monkeypatch.setattr(batch, "_BATCHERS", {})
    with pytest.raises(RuntimeError, match="no result"):
        ask(judge(monkeypatch, FakeBatchAPI(bend=lambda r: {**r, "custom_id": "someone-else"})), "c")


def test_failed_lines_never_reach_the_verdict_cache(tmp_path, monkeypatch):
    api = FakeBatchAPI(bend=lambda r: {**r, "response": None, "error": {"message": "boom"}})
    items = [{"id": f"r{i}", "notes": "n", "question": "q", "answer": "a", "think": f"t{i}"} for i in range(3)]
    with pytest.raises(RuntimeError, match="errored"):
        screen.screen(items, tmp_path, client=judge(monkeypatch, api), cache_path=tmp_path / "cache.jsonl")
    assert not (tmp_path / "cache.jsonl").exists() or not (tmp_path / "cache.jsonl").read_text().strip()


def test_a_filtered_result_stops_everything(monkeypatch):
    def bend(r):
        r["response"]["body"]["choices"][0].update(finish_reason="content_filter")
        return r
    with pytest.raises(guards.PolicyStop):
        ask(judge(monkeypatch, FakeBatchAPI(bend=bend)), "a")
    assert guards.STOP_FILE.exists()


def test_a_batch_that_never_finishes_stops_cleanly_with_its_id(monkeypatch):
    monkeypatch.setattr(batch, "MAX_WAIT_S", 0.05)
    with pytest.raises(guards.LimitReached, match="batch-1.*not finished"):
        ask(judge(monkeypatch, FakeBatchAPI(final=None)), "a")


def test_batch_screen_submits_every_item_at_once(tmp_path, monkeypatch):
    api = FakeBatchAPI()
    monkeypatch.setattr(batch, "requests", api)
    set_batch(True)
    items = [{"id": f"r{i}", "notes": "n", "question": "q", "answer": "a", "think": f"t{i}"} for i in range(40)]
    out = screen.screen(items, tmp_path, cache_path=tmp_path / "cache.jsonl")   # default client, default 32 workers
    assert len(out) == 40 and len(api.submits) == 1 and len(api.submits[0]["requests"]) == 40


def test_only_the_glm_judges_are_batched_and_only_when_asked():
    assert type(get_client("pokesage-train-judge")) is OpenAICompatClient
    set_batch(True)
    for alias in ("pokesage-judge", "pokesage-train-judge"):
        c = get_client(alias)
        assert isinstance(c, batch.BatchClient) and c.thinking_on["provider"] == {"only": ["Morph"]}
    for alias in ("pokesage-smogon-audit", "teacher-agent"):
        assert type(get_client(alias)) is OpenAICompatClient

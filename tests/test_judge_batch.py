"""pokesage/eval/judge_batch.py: grading and the think screen in one batch, submitted and collected in separate
processes with nothing waiting. Fake Batch API (tests/test_batch.py), no network."""
import json

import pytest

from pokesage import settings
from pokesage.eval import export as E
from pokesage.eval import judge_batch, runner
from pokesage.llm import batch, guards
from pokesage.llm.client import set_batch
from pokesage.synth import screen
from tests.test_batch import FakeBatchAPI
from tests.test_export import ANS, FINAL_THINK, Q, THINK, TOOL_OUT, span, write_run

GRADE = json.dumps({"label": "correct", "abstained": False, "false_premise_corrected": None, "reason": "ok"})
SCREEN = json.dumps({"verdict": "pass", "reason": ""})


def reply(body):
    return GRADE if '"label"' in body["messages"][0]["content"] else SCREEN


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch, real_judge_or_none):
    monkeypatch.setattr(runner, "judge_or_none", real_judge_or_none)   # conftest turns the judge off; here the fake API answers
    monkeypatch.setenv("VLLM_API_KEY", "unused")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    monkeypatch.setattr(guards, "account_spend", lambda *a, **k: [])
    monkeypatch.setattr(guards, "_METERS", {})
    monkeypatch.setattr(batch, "_BATCHERS", {})
    monkeypatch.setattr(batch, "POLL_S", 0.01)
    monkeypatch.setattr(runner, "JUDGE_CACHE", tmp_path / "judge_cache.jsonl")
    for fn in (screen.screen, screen.queue):   # their cache path is a bound default: never touch the real one
        monkeypatch.setattr(fn, "__kwdefaults__", {**fn.__kwdefaults__, "cache_path": tmp_path / "screen_cache.jsonl"})
    yield
    set_batch(False)


def make_run(d, qid="c5/q1"):
    note = "Checked." if qid.endswith("1") else "Verified."   # two runs must not make the same request (one line each)
    write_run(d, qid=qid, final_think=FINAL_THINK + note, result={"id": qid, "grader": "judge", "verdict": "ungraded", "lenient": None, "error": None,
                                  "answer": ANS, "meta": {"citations_valid": True, "budget": None}})
    (d / "seeds.jsonl").write_text(json.dumps({"id": qid, "question": Q, "grader": "judge", "stratum": "c5_knowledge",
                                               "answer": "Dragon/Ground", "evidence": note}) + "\n")
    (d / "manifest.json").write_text(json.dumps({"git": {"sha": "abc"}, "split": str(d / "seeds.jsonl"), "system": "s2a",
                                                 "totals": {}}))
    return d


def send(tmp_path, monkeypatch, api, qids=("c5/q1", "c5/q2")):
    monkeypatch.setattr(batch, "requests", api)
    runs = [make_run(tmp_path / f"r{i}", q) for i, q in enumerate(qids)]
    return runs, judge_batch.submit(runs, changed=lambda sha: False)


def test_submit_sends_grading_and_screen_as_one_batch_and_waits_for_nothing(tmp_path, monkeypatch):
    api = FakeBatchAPI(reply=reply)
    runs, info = send(tmp_path, monkeypatch, api)
    (sent,) = api.submits
    # screen: each run's final think, plus the first turn and the thinking-off answer, which both runs share word for word
    assert info["grading"] == 2 and info["screen"] == 4 and len(sent["requests"]) == 6 and api.polls == 0
    assert sent["provider"]["only"] == ["morph"] and json.loads((runs[0] / "judge_batch.json").read_text())["id"] == "batch-1"
    assert all(json.loads((d / "results.jsonl").read_text())["verdict"] == "ungraded" for d in runs)
    assert not (runs[0] / "judge").exists()   # nothing of the screen's own files is written at submit
    with pytest.raises(SystemExit, match="already sent"):
        judge_batch.submit(runs, changed=lambda sha: False)


def test_collect_before_completion_asks_once_and_changes_nothing(tmp_path, monkeypatch):
    api = FakeBatchAPI(reply=reply, final=None)
    runs, _ = send(tmp_path, monkeypatch, api)
    out = tmp_path / "out.jsonl"
    with pytest.raises(SystemExit) as e:
        judge_batch.collect(out, runs, changed=lambda sha: False)
    assert e.value.code == 3 and api.polls == 1 and not out.exists()
    assert json.loads((runs[0] / "results.jsonl").read_text())["verdict"] == "ungraded"


def test_collect_grades_and_exports_from_the_saved_replies_without_sending(tmp_path, monkeypatch):
    api = FakeBatchAPI(reply=reply)
    runs, _ = send(tmp_path, monkeypatch, api)
    out = tmp_path / "out.jsonl"
    got = judge_batch.collect(out, runs, changed=lambda sha: False)
    assert len(api.submits) == 1 and [g["still_ungraded"] for g in got["grading"].values()] == [0, 0]
    assert got["export"]["screen"] == {"pass": 4} and len(out.read_text().splitlines()) == got["export"]["rows"] > 0
    with pytest.raises(SystemExit, match="exists"):
        judge_batch.collect(out, runs, changed=lambda sha: False)


def test_a_request_the_batch_lacks_stays_ungraded_and_is_not_resent(tmp_path, monkeypatch):
    def drop_grades(result):
        text = result["response"]["body"]["choices"][0]["message"]["content"]
        return {**result, "custom_id": "gone"} if '"label"' in text else result
    api = FakeBatchAPI(reply=reply, bend=drop_grades)
    runs, _ = send(tmp_path, monkeypatch, api, qids=("c5/q1",))
    got = judge_batch.collect(tmp_path / "out.jsonl", runs, changed=lambda sha: False)
    assert len(api.submits) == 1 and list(got["grading"].values())[0]["still_ungraded"] == 1
    assert got["export"]["rows"] == 0


def test_a_runs_offered_turns_do_not_depend_on_other_runs(tmp_path):
    def long_run(d, qid):
        write_run(d, qid=qid)
        msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": Q}]
        call = {"id": "c0", "name": "get_pokemon", "arguments": {"name": "Garchomp"}, "raw": '{"name": "Garchomp"}', "error": None}
        spans = []
        for i in range(8):
            msgs = [*msgs, {"role": "tool", "tool_call_id": f"c{i}", "content": TOOL_OUT}]
            spans.append(span(qid, msgs, {"text": "", "reasoning": THINK, "tool_calls": [call]}))
        (d / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in spans))
        return d

    runs = [long_run(tmp_path / f"r{i}", f"c5/q{i}") for i in range(4)]

    def offered(keep):
        ids = []
        E.export(runs, off_share=0.0, changed=lambda s: False, keep=keep, screen_fn=lambda got, d: ids.extend(i["id"] for i in got) or {})
        return set(ids)

    every = offered(lambda r: "")
    assert every and offered(lambda r: "not correct" if r["id"] != "c5/q3" else "") == {i for i in every if "/q3/" in i}


@pytest.mark.parametrize("field", ["game_assumed", "assumptions"])
def test_held_out_names_anywhere_in_a_final_answer_drop_the_run(field):
    assert E._final_problems(json.dumps(ANS)) == []
    assert E._final_problems(json.dumps({**ANS, field: ["Legends: Z-A"]})) == ["held-out"]

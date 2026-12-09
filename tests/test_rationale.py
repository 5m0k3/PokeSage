"""R4 Task 3: the C1 hindsight think filter and job plumbing (plan 37)."""
import json
from pathlib import Path

import pytest

from pokesage.synth import rationale, validate

SRC = "Oranguru is the only known Pokémon capable of learning the move Instruct. It is Normal/Psychic with 90/60/80/90/110/60 base stats."
Q, GOLD = "Is Oranguru the only Pokémon that can learn Instruct?", "Yes. Oranguru is the only known Pokémon that learns Instruct."
GOOD = ("I remember that Instruct is an unusual move, and the Pokémon I associate with it is Oranguru. " * 12 +
        "Oranguru is Normal and Psychic, with base stats of 90 60 80 90 110 and 60, and nothing else learns Instruct, so the claim holds.")


def probs(t, **kw):
    return validate.rationale_problems(t, SRC, GOLD, Q, **kw)


def test_rationale_accepts_a_grounded_recall():
    assert probs(GOOD) == []
    assert probs(GOOD + " Back in Gold and Silver nothing like it existed.") == []   # the game Gold is not answer talk


def test_rationale_rejects_leak_phrases():
    for bad in ("the given answer is yes", "as the answer states, it is Oranguru", "the expected answer is yes", "according to the notes", "the source says so", "the gold answer is yes"):
        assert probs(GOOD + " " + bad), bad


def test_rationale_rejects_unsupported_name_number_cjk_self_id_and_length():
    assert any("name" in p for p in probs(GOOD + " I think even Garchomp does."))
    assert any("number" in p for p in probs(GOOD + " Its Speed of 187 is high."))
    assert any("cjk" in p for p in probs(GOOD + " 你好"))
    assert any("self-id" in p for p in probs(GOOD + " As an AI, I think so."))
    assert any("length" in p for p in probs("Oranguru learns Instruct."))
    assert probs("   ") == ["empty"]


def test_rationale_accepts_one_step_of_arithmetic_on_the_notes():
    assert validate.rationale_problems(GOOD + " Adding 90 and 60 gives 150.", SRC, GOLD, Q) == []
    assert any("number" in p for p in validate.rationale_problems(GOOD + " Adding 90 and 60 gives 151.", SRC, GOLD, Q))


def test_rationale_accepts_recorded_real_response_shape():
    """The recorded Qwen reply keeps its answer in `content` and its own thinking apart in `reasoning_content`."""
    d = json.loads((Path(__file__).parent / "fixtures" / "qwen_cc" / "rationale.json").read_text())["choices"][0]["message"]
    assert d["content"].strip() and d["reasoning_content"].strip() and d["content"] != d["reasoning_content"]


def test_finish_folds_only_valid_thinks_and_caps(tmp_path):
    base = tmp_path / "c1_base.jsonl"
    rows = [{"id": f"c1/r{i}", "think_target": True, "reasoning": "", "train_think": False} for i in range(3)]
    base.write_text("".join(json.dumps(r) + "\n" for r in rows))
    jobs = [{"id": f"c1/r{i}", "question": Q, "gold": GOLD, "source": SRC, "effort": "low"} for i in range(3)]
    (tmp_path / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    res = [{"id": "c1/r0", "ok": True, "content": GOOD}, {"id": "c1/r1", "ok": True, "content": "the given answer is yes"}, {"id": "c1/r2", "ok": True, "content": GOOD}]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"cost_usd": 0.01}) + "\n")
    st = rationale.finish(base, tmp_path, tmp_path / "c1.jsonl", keep=1, screen_fn=_screen({}))
    out = [json.loads(line) for line in open(tmp_path / "c1.jsonl")]
    assert st["valid"] == 2 and st["kept"] == 1 and [r["train_think"] for r in out] == [True, False, False]
    assert out[0]["reasoning"] == GOOD and st["rejected_by"]["length"] == 1
    # a think GLM fails (or cannot judge) never trains, even though the code checks passed it; the row stays, thinking off
    for bad in ("fail", "error"):
        st = rationale.finish(base, tmp_path, tmp_path / "c1.jsonl", screen_fn=_screen({"c1/r0": bad}))
        out = [json.loads(line) for line in open(tmp_path / "c1.jsonl")]
        assert st["kept"] == 1 and [r["train_think"] for r in out] == [False, False, True] and out[0]["reasoning"] == ""


def _screen(bad: dict):
    return lambda items, run_dir: {it["id"]: {"verdict": bad.get(it["id"], "pass"), "reason": ""} for it in items}


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data/synth/c/c1_base.jsonl").exists(),
                    reason="R4 data (data/synth/c/c1_base.jsonl) is Mac-only, not in the bundle")
def test_run_dir_names_teacher(monkeypatch):
    """Plan 38: C1 and C2 run dirs carry the teacher's name, so resuming never skips ids another teacher already did."""
    import runpy, sys
    import pytest
    from pokesage.synth import teacher
    seen = []

    def stop(js, d, build, part=None, **kw):
        seen.append((d.name, part)); raise SystemExit
    monkeypatch.setattr(teacher, "run", stop)
    monkeypatch.setattr(teacher, "teacher", lambda part=None: ("qwen-cc" if part == "c2" else "deepseek-cc", {}))
    for mod, argv in (("pokesage.synth.rationale", ["full"]), ("pokesage.synth.c2", ["full", "low", "1"])):
        monkeypatch.setattr(sys, "argv", ["x", *argv])
        with pytest.raises(SystemExit):
            runpy.run_module(mod, run_name="__main__")
    assert seen == [("c1_think_deepseek-cc", "c1"), ("c2_qwen-cc", "c2")]

"""R4 Task 6: C2 checks and request shape (plan 37)."""
import json
from pathlib import Path

from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.finetune import qwen_format
from pokesage.synth import c2, validate

CTX = [{"doc": "pokemon/oranguru.md", "header": "Oranguru: Moves", "root": "", "tokens": 40,
        "text": "Oranguru is the only known Pokémon capable of learning the move Instruct. Its base stats are 90/60/80/90/110/60."},
       {"doc": "pokemon/passimian.md", "header": "Passimian: Moves", "root": "", "tokens": 20, "text": "Passimian learns Receiver."}]
Q = "Is Oranguru the only Pokémon that can learn Instruct?"
THINK = "The first source says Oranguru is the only known Pokémon that learns Instruct, which answers the question directly. " * 12
ANS = {"answer_type": "answer", "answer": "Yes. Oranguru is the only known Pokémon that learns Instruct [E1].", "value": None,
       "game_assumed": [], "assumptions": [], "citations": ["E1"], "confidence": "high", "flags": []}


def probs(answer=None, think=THINK, ctx=CTX):
    return validate.grounded_problems({**ANS, **(answer or {})}, think, ctx, Q)


def test_grounded_accepts_a_clean_row():
    assert probs() == []


def test_grounded_rejects_name_not_in_sources():
    assert any("answer name" in p for p in probs({"answer": "Yes, and Garchomp cannot learn Instruct either [E1]."}))
    assert any("think name" in p for p in probs(think=THINK + " I also recall that Garchomp cannot."))


def test_grounded_rejects_citation_out_of_range_and_uncited_answers():
    assert any("citation not shown" in p for p in probs({"citations": ["E1", "E7"]}))
    assert any("cites nothing" in p for p in probs({"citations": []}))
    assert probs({"citations": [], "assumptions": ["from my own knowledge"]}) == []


def test_grounded_rejects_unretrieved_number_in_think_and_bad_length():
    assert any("think number" in p for p in probs(think=THINK + " Its Speed is 187."))
    assert any("think length" in p for p in probs(think="Short."))


def _job():
    return {"id": "s1", "question": Q, "sources": "[E1] Oranguru: Moves\n(page: pokemon/oranguru.md)\n\n" + CTX[0]["text"], "contexts": CTX,
            "doc": "pokemon/oranguru.md", "gold_in_sources": True, "effort": "low"}


def test_c2_row_matches_naive_rag_request_and_uses_qwen_format():
    job = _job()
    res = {"content": json.dumps(ANS), "reasoning": THINK}
    want = prompts.load("answer_with_context").render(sources=job["sources"], question=Q)
    assert c2.build(job)["messages"][1]["content"] == want                       # the teacher sees NaiveRAG's request
    row, p = c2.check(job, res)
    assert p == [] and row["messages"][0] == {"role": "user", "content": want}   # and the student's row carries it, with no system message
    assert Answer.model_validate_json(row["messages"][1]["content"]).citations == ["E1"]


def test_c2_long_think_stays_on():
    row, _ = c2.check(_job(), {"content": json.dumps(ANS), "reasoning": THINK})
    assert row["train_think"] is True and row["messages"][1]["reasoning_content"] == THINK.strip() and row["think_tokens"] >= c2.MIN_THINK


def test_c2_short_think_becomes_off_row():
    short = "The first source says Oranguru is the only known Pokémon that learns Instruct."
    row, p = c2.check(_job(), {"content": json.dumps(ANS), "reasoning": short})
    assert p == [] and row["train_think"] is False and row["reasoning"] == "" and "reasoning_content" not in row["messages"][1]


def test_c2_short_think_with_back_reference_dropped():
    leaning = json.dumps({**ANS, "answer": ANS["answer"] + " As calculated above, yes."})
    row, p = c2.check(_job(), {"content": leaning, "reasoning": "Oranguru learns Instruct."})
    assert row is None and "refers back" in p[0]


def _mixrow(i, on, tier="L2_multi_attribute", tokens=500, answer=ANS["answer"]):
    a = json.dumps({**ANS, "answer": answer})
    return {"id": f"c2/{i}", "tier": tier, "think_tokens": tokens if on else 120, "train_think": on, "reasoning": THINK if on else "",
            "messages": [{"role": "user", "content": "q"}, qwen_format.assistant_turn(THINK if on else "", None, a)]}


def test_c2_mix_caps_off_at_quarter_and_drops_surplus():
    rows = [_mixrow(i, True) for i in range(70)] + [_mixrow(f"o{i}", False) for i in range(60)]
    out, n = c2.mix(rows)
    kept = [r for r in out if "drop" not in r]
    off = sum(not r["train_think"] for r in kept)
    assert abs(off / len(kept) - 0.25) <= 0.02 and n["dropped_off_quota"] == 60 - n["off_short"]
    assert all(r["drop"] == "off_quota" for r in out if "drop" in r)


def test_c2_mix_strips_30pct_of_off_from_l2_l4_300_800():
    rows = ([_mixrow(i, True) for i in range(60)] + [_mixrow(f"l1-{i}", True, tier="L1_atomic") for i in range(20)]
            + [_mixrow(f"long{i}", True, tokens=2000) for i in range(20)] + [_mixrow(f"o{i}", False) for i in range(60)])
    out, n = c2.mix(rows)
    stripped = [r for r in out if not r["train_think"] and r["think_tokens"] >= 300]
    assert abs(n["off_stripped"] / (n["off_stripped"] + n["off_short"]) - 0.30) <= 0.03 and len(stripped) == n["off_stripped"]
    assert all(r["tier"] != "L1_atomic" and r["think_tokens"] <= 800 and r["reasoning"] == "" for r in stripped)


def test_c2_mix_never_strips_back_reference():
    rows = [_mixrow(i, True, answer=ANS["answer"] + " As calculated above.") for i in range(40)] + [_mixrow(f"o{i}", False) for i in range(40)]
    out, n = c2.mix(rows)
    assert n["off_stripped"] == 0 and all(r["train_think"] for r in out if r["id"][3:].isdigit())


def test_c2_jobs_l1_at_most_10pct():
    rows = [{"id": f"a{i}", "tier": "L1_atomic"} for i in range(50)] + [{"id": f"b{i}", "tier": "L3_x"} for i in range(90)]
    out = c2.cap_l1(rows, 0.10)
    assert sum(r["tier"].startswith("L1") for r in out) == 10 and len(out) == 100 and c2.cap_l1(rows, 0.10) == out   # stable for a seed


def test_recorded_real_reply_keeps_json_answer_and_thinking_apart():
    """Task 1's real reply (to the smoke prompt, not the contract prompt): JSON in `content`, thinking in `reasoning_content`.
    The pilot's real replies to the contract prompt are replayed by test_c2_row_* once saved to fixtures/qwen_cc/c2_real.json."""
    d = json.loads((Path(__file__).parent / "fixtures" / "qwen_cc" / "grounded.json").read_text())["choices"][0]["message"]
    assert json.loads(d["content"])["citations"] and d["reasoning_content"].strip()


def test_agree_keeps_correct_and_honest_partials_and_survives_a_bad_verdict(tmp_path):
    from pokesage.judges.base import Verdict
    from pokesage.synth import c2

    class Judge:
        def grade(self, row, answer):
            if row["id"] == "boom":
                raise ValueError("judge reply did not parse")
            return Verdict(label=row["id"].split("-")[0])

    turn = lambda assume: [{"role": "user", "content": "q"}, {"role": "assistant", "content": json.dumps({**ANS, "assumptions": assume})}]   # noqa: E731
    cases = {"correct-a": (True, []), "partially_correct-missing": (False, ["not covered"]), "partially_correct-present": (True, ["x"]),
             "incorrect-a": (True, []), "boom": (True, [])}
    rows = [{"id": f"c2/{i}", "gold_in_sources": g, "messages": turn(a)} for i, (g, a) in cases.items()]
    jobs = {i: {"id": i, "question": "q", "gold": "g", "evidence": "", "premise": None} for i in cases}
    out = {r["id"][3:]: r for r in c2.agree(rows, jobs, tmp_path, workers=2, judge=Judge())}
    assert [i for i, r in out.items() if "drop" not in r] == ["correct-a", "partially_correct-missing"]
    assert out["boom"]["drop"] == "judge_failed" and out["incorrect-a"]["drop"] == "incorrect"


def test_finish_reports_per_effort_and_writes_rejects(tmp_path):
    from pokesage.synth import c2
    good, job = {"content": json.dumps(ANS), "reasoning": THINK, "cost_usd": 0.002, "ok": True}, _job()
    jobs = [{**job, "id": "a", "effort": "low", "gold_in_sources": True}, {**job, "id": "b", "effort": "medium", "gold_in_sources": True}]
    (tmp_path / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (tmp_path / "results.jsonl").write_text(json.dumps({**good, "id": "a"}) + "\n" + json.dumps({**good, "id": "b", "reasoning": "Its Speed is 187."}) + "\n")
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"cost_usd": 0.004}) + "\n")
    rep = c2.finish(tmp_path)
    assert rep["code_clean"] == 1 and rep["by_effort"]["low"]["code_clean"] == 1 and rep["by_effort"]["medium"]["code_clean"] == 0
    assert rep["teacher_usd"] == 0.004 and len((tmp_path / "rejected.jsonl").read_text().splitlines()) == 1


def test_failed_think_drops_factual_and_strips_meta_only_unless_answer_leans_on_it(tmp_path):
    jobs = {i: {**_job(), "id": i} for i in ("ok", "meta", "fact", "lean")}
    leaning = json.dumps({**ANS, "answer": ANS["answer"] + " As calculated above, yes."})

    def row(i, content):
        return {"id": f"c2/{i}", "question": Q, "train_think": True, "reasoning": THINK,
                "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": content, "reasoning_content": THINK}]}

    rows = [row("ok", json.dumps(ANS)), row("meta", json.dumps(ANS)), row("fact", json.dumps(ANS)), row("lean", leaning)]
    seen = []

    def fake(items, run_dir):
        seen.extend(items)
        reasons = {
            "c2/ok": ("pass", ""),
            "c2/meta": ("fail", "The THINKING talks about the task it was given — 'The user is asking'. While all factual claims match E1."),
            "c2/fact": ("fail", "The THINKING contradicts E1: wrong Cosmic Power level."),
            "c2/lean": ("fail", "The THINKING talks about the task it was given — 'The user is asking'."),
        }
        return {it["id"]: {"verdict": reasons[it["id"]][0], "reason": reasons[it["id"]][1]} for it in items}

    out, counts = c2.screen_thinks(rows, jobs, tmp_path, screen_fn=fake)
    by = {r["id"][3:]: r for r in out}
    assert by["ok"]["train_think"] and by["meta"]["train_think"] is False and "reasoning_content" not in by["meta"]["messages"][1]
    assert "drop" not in by["meta"] and by["fact"]["drop"] == "think_failed" and by["lean"]["drop"] == "think_failed"
    assert counts == {"pass": 1, "fail": 3}
    assert seen[0]["notes"] == _job()["sources"] and seen[0]["answer"] == ANS["answer"]   # judged against what the teacher saw


def test_answer_truncation_problems_catches_incomplete_answers_and_allows_valid_shapes():
    for bad in (
        "So Omanyte never actually lost offensive special power; the ",
        "This is explicitly listed under the\t",
        "No — the header in [E1] listing",
        'It learns Instruct (see "Oranguru" section.',
        "He is 5'10\" tall (unlike Passimian.",
        "Oranguru learns Instruct [E1] from",
    ):
        assert validate.answer_truncation_problems(bad), bad
    for ok in (
        "Yes. Oranguru is the only known Pokémon that learns Instruct [E1].",
        "Yes! It measures 5'10\" (1.78 m) and costs 1) time and 2) effort. [E1, E2]",
        'She calls it "Instruct" (Gen VII), right? [E1]',
        "**Yes** — `(1)` works cleanly.",
    ):
        assert validate.answer_truncation_problems(ok) == [], ok
    assert any("dangling" in p or "trailing" in p for p in probs({"answer": "Oranguru learns Instruct under the "}))


def test_finish_archives_extra_off_and_reuse_pilots_avoids_duplication(tmp_path):
    good_on = {"content": json.dumps(ANS), "reasoning": THINK, "cost_usd": 0.002, "ok": True}
    good_off = {"content": json.dumps(ANS), "reasoning": "Short think.", "cost_usd": 0.001, "ok": True}
    jobs = [{**_job(), "id": f"on{i}"} for i in range(3)] + [{**_job(), "id": f"off{i}"} for i in range(6)]
    (tmp_path / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    results = [{**good_on, "id": f"on{i}"} for i in range(3)] + [{**good_off, "id": f"off{i}"} for i in range(6)]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    rep = c2.finish(tmp_path)
    extra = [json.loads(l) for l in (tmp_path / "c2_extra_off.jsonl").read_text().splitlines() if l]
    assert len(extra) == rep["mix"]["dropped_off_quota"] and all("drop" not in r for r in extra)

    pilot, full = tmp_path / "pilot", tmp_path / "full"
    pilot.mkdir()
    (pilot / "results.jsonl").write_text(json.dumps({**good_on, "id": "on0"}) + "\n")
    assert c2.reuse_pilots(full, (pilot,)) == 1
    assert c2.reuse_pilots(full, (pilot,)) == 0
    assert list(map(json.loads, (full / "results.jsonl").read_text().splitlines()))[0]["reused_from"] == "pilot"


def test_meta_talk_rejects_recorded_deepseek_leaks():
    """Real DeepSeek C2 thinks (E21, 2026-11-26) that narrate the teacher's hidden instructions."""
    for leak in ("Need not mention requirements. Ensure JSON only.", "Need no mention instructions. Final JSON. Ensure valid.",
                 "Actually the task says treat any name not in sources as unknown.", "Need not fill in from memory because instructions say only facts."):
        assert validate.META_TALK.search(leak), leak
        assert any("think meta" in p for p in probs(think=THINK + " " + leak))
        assert any(p.startswith("meta") for p in validate.rationale_problems(THINK + " " + leak, CTX[0]["text"], "Yes.", Q, lo=0))


def test_meta_talk_allows_natural_text():
    for ok in ("For example, Oranguru learns Instruct.", "Reply with one JSON object. Final JSON.", "The user asks about Instruct.",
               "The sources don't mention a Move Tutor.", "So the requirements are: level 20 and an open slot.", "Its badge requirement is 8."):
        assert not validate.META_TALK.search(ok), ok
    assert validate.grounded_problems({**ANS, "answer": ANS["answer"] + " The user asks about Instruct."}, THINK, CTX, Q) == []


def test_c2_run_drops_eval_ids(tmp_path, monkeypatch):
    """88 of the 4,000 C2 seeds were eval v2 dev/test rows (plan 38): no teacher call may be made for them."""
    from pokesage.eval import data
    from pokesage.synth import teacher
    monkeypatch.setattr(data, "eval_ids", lambda: frozenset({"dev-row"}))
    seen = []
    monkeypatch.setattr(teacher, "run", lambda js, d, build, part=None: seen.extend(j["id"] for j in js) or {})
    c2._run([{"id": "dev-row"}, {"id": "train-row"}], tmp_path)
    assert seen == ["train-row"] and "dev-row" not in (tmp_path / "jobs.jsonl").read_text()

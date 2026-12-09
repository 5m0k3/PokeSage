"""R4 C1 curation and build (plan 37 Task 2)."""
# ---- R4 C1 (plan 37 Task 2) -----------------------------------------------------------------------------------------
import json

from pokesage.finetune import contract_mix as cm


def _row(i, model="deepseek-cc", bucket="pokemon", doc="dossiers/pokemon/x.md", tier="L3_temporal_or_trap", twin=False, slot=None):
    return {"id": f"r{i}", "slot_key": slot or f"s{i}", "model": model, "bucket": bucket, "doc": doc, "complexity": tier,
            "twin": twin, "question": f"Question {i}?", "answer": f"Answer {i}.", "games": ["all"]}


def _reviews(tmp_path, fail_id="r9"):
    d = tmp_path / "reviews"; d.mkdir()
    (d / "blind-w0.map.json").write_text(json.dumps({"s1": fail_id, "s2": "r8"}))
    (d / "session-verdicts-w0.jsonl").write_text('{"code": "s1", "verdict": "fail"}\n{"code": "s2", "verdict": "pass"}\n')
    return d


Q = {"prose": 100, "concept_per_family": 2, "abstain": 5, "think_on": 2, "l1_share_of_rest": 0.5}


def test_curate_drops_luna_numeric_walkthrough_and_review_fails(tmp_path):
    rows = [_row(1), _row(2, model="luna-cc"), _row(3, model="template", doc="structured:stats"),
            _row(4, bucket="walkthrough"), _row(9), _row(5, doc="pokemon/on_v3_page.md"),
            _row(6, model="template", doc="structured:types")]
    kept, drops = cm.curate_a(rows, _reviews(tmp_path), Q, frozenset({"pokemon/on_v3_page.md"}))
    assert sorted(r["id"] for r in kept) == ["r1", "r6"]
    assert {k: drops[k] for k in ("luna", "numeric_template", "walkthrough", "review_fail", "v3_page")} == dict.fromkeys(
        ("luna", "numeric_template", "walkthrough", "review_fail", "v3_page"), 1)


def test_curate_keeps_twins_together_and_hard_tiers_first(tmp_path):
    rows = [_row(1, twin=True, slot="t"), _row(2, twin=True, slot="t")] + [_row(i, tier="L1_atomic") for i in range(10, 30)]
    kept, _ = cm.curate_a(rows, _reviews(tmp_path), {**Q, "prose": 3})
    ids = {r["id"] for r in kept}
    assert {"r1", "r2"} <= ids and len(ids) == 3   # twins both in; the quota fills with L1 after the hard tier


def test_c1_row_matches_s0_request_and_answer_parses(tmp_path):
    from pokesage.agents import prompts
    from pokesage.agents.contract import Answer
    src, out = tmp_path / "a.jsonl", tmp_path / "c" / "c1.jsonl"
    src.write_text("".join(json.dumps(_row(i)) + "\n" for i in range(1, 8)))
    st = cm.build_c1(src, out, Q, _reviews(tmp_path))
    rows = [json.loads(line) for line in open(out)]
    assert st["rows"] == len(rows) == 7 + 5 and st["think_target"] == 2   # 7 prose + 5 abstain
    p = prompts.load("answer_closed_book")
    r = next(x for x in rows if x["id"] == "c1/r1")
    assert r["messages"][0]["content"] == p.render(question="Question 1?")   # exactly what S0 sends
    assert Answer.model_validate_json(r["messages"][1]["content"]).answer == "Answer 1."
    a = next(x for x in rows if x["id"].startswith("c1/abstain"))
    assert Answer.model_validate_json(a["messages"][1]["content"]).answer_type == "abstain"


def test_curate_splits_the_rest_between_l1_and_l2(tmp_path):
    rows = [_row(i, tier="L3_temporal_or_trap") for i in range(1, 5)] + [_row(i, tier="L2_multi_attribute") for i in range(10, 40)] \
        + [_row(i, tier="L1_atomic") for i in range(50, 80)]
    kept, _ = cm.curate_a(rows, _reviews(tmp_path), {**Q, "prose": 14})   # 4 hard + 10 more, half L1 half L2
    n = lambda t: sum(r["complexity"] == t for r in kept)   # noqa: E731
    assert (n("L3_temporal_or_trap"), n("L1_atomic"), n("L2_multi_attribute")) == (4, 5, 5)

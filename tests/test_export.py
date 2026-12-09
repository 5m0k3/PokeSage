"""R4 Task 9 (plans 37, 38): C5 rows from teacher-run agent traces."""
import json

import pytest

from pokesage.eval import export as E

Q = "What type is Garchomp?"
THINK = "I need Garchomp's typing, so I look it up with get_pokemon before answering anything. " * 3
FINAL_THINK = "E1 shows Garchomp is Dragon/Ground, which answers the question; I cite E1 and keep confidence high. " * 9
ANS = {"answer_type": "answer", "answer": "Garchomp is Dragon/Ground [E1].", "value": None, "game_assumed": [], "assumptions": [],
       "citations": ["E1"], "confidence": "high", "flags": []}
TOOL_OUT = json.dumps({"evidence_id": "E1", "ok": True, "data": {"types": "Dragon/Ground"}})


def span(qid, msgs, out, node="s2a"):
    return {"name": f"llm {node}", "trace_id": "t1", "attrs": {"node": node, "question_id": qid, "thinking": True,
                                             "langfuse.observation.input": msgs, "langfuse.observation.output": out}}


def write_run(d, qid="c5/q1", tool="get_pokemon", result=None, final_think=FINAL_THINK):
    d.mkdir(parents=True)
    ds = d / "seeds.jsonl"
    ds.write_text(json.dumps({"id": qid, "question": Q, "stratum": "c5_knowledge"}) + "\n")
    m0 = [{"role": "system", "content": "SYS"}, {"role": "user", "content": Q}]
    call = {"id": "c0", "name": tool, "arguments": {"name": "Garchomp"}, "raw": '{"name": "Garchomp"}', "error": None}
    m1 = [*m0, {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "c0", "content": TOOL_OUT}]
    spans = [span(qid, m0, {"text": "", "reasoning": THINK, "tool_calls": [call]}),
             span(qid, m1, {"text": json.dumps(ANS), "reasoning": final_think, "tool_calls": []})]
    (d / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in spans))
    res = result or {"id": qid, "verdict": "correct", "error": None, "answer": ANS,
                     "meta": {"tool_calls": 1, "tool_calls_ok": 1, "citations_valid": True, "budget": None}}
    (d / "results.jsonl").write_text(json.dumps(res) + "\n")
    (d / "manifest.json").write_text(json.dumps({"git": {"sha": "abc"}, "split": str(ds)}))
    return d


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "unused")


def run(dirs, **kw):
    return E.export(dirs, screen_fn=lambda items, d: {i["id"]: {"verdict": "pass"} for i in items}, changed=lambda sha: False,
                    off_share=0.0, **kw)


def test_export_row_per_llm_node(tmp_path):
    rows, rep = run([write_run(tmp_path / "r")])
    assert [r["shape"] for r in rows] == ["s2a_tool", "s2a_final"] and all(r["index"] == "pplx" and r["part"] == "C5" for r in rows)
    tc = rows[0]["messages"][-1]["tool_calls"][0]["function"]
    assert tc["name"] == "get_pokemon" and tc["arguments"] == {"name": "Garchomp"} and rows[0]["messages"][-1]["reasoning_content"]
    assert "reasoning_content" not in json.dumps(rows[1]["messages"][:-1])


def test_export_rebuilds_system_note_like_client(tmp_path):
    rows, _ = run([write_run(tmp_path / "r")])
    assert rows[0]["messages"][0]["content"].startswith("SYS\n\nWhen you give your final answer (no tool call)")
    assert {t["function"]["name"] for t in rows[0]["tools"]} >= {"get_pokemon", "search_knowledge"} and rows[0]["thinking"] is True


def test_export_refuses_other_git_sha(tmp_path):
    with pytest.raises(RuntimeError, match="changed since this run"):
        E.export([write_run(tmp_path / "r")], changed=lambda sha: True, screen_fn=lambda i, d: {})


def test_export_drops_budget_hit_invalid_citation_and_invented_tool_runs(tmp_path):
    base = {"id": "c5/q1", "verdict": "correct", "error": None, "answer": ANS,
            "meta": {"tool_calls": 1, "tool_calls_ok": 1, "citations_valid": True, "budget": None}}
    cases = {"budget": {**base, "answer": {**ANS, "flags": ["budget_hit"]}},
             "cite": {**base, "meta": {**base["meta"], "citations_valid": False}},
             "wrong": {**base, "verdict": "incorrect"}}
    for name, res in cases.items():
        rows, rep = run([write_run(tmp_path / name, result=res)])
        assert rows == [], name
    rows, rep = run([write_run(tmp_path / "tool", tool="answer")])
    assert rows == [] and rep["runs"] == {"tool outside the node's set": 1}
    rows, rep = run([write_run(tmp_path / "think", final_think="The instructions say to cite E1 for Garchomp. " * 25)])
    assert rows == [] and list(rep["runs"]) == ["think: meta"]
    trunc_ans = {**ANS, "answer": "Garchomp is Dragon/Ground and weak to the "}
    rows, rep = run([write_run(tmp_path / "trunc", result={**base, "answer": trunc_ans})])
    # Also test actual traced final output with dangling stopword
    d_trunc = write_run(tmp_path / "trunc_trace")
    tr_lines = [json.loads(l) for l in (d_trunc / "trace.jsonl").open()]
    tr_lines[-1]["attrs"]["langfuse.observation.output"]["text"] = json.dumps(trunc_ans)
    (d_trunc / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr_lines))
    rows, rep = run([d_trunc])
    assert rows == [] and any(k.startswith("answer:") for k in rep["runs"])


def test_export_screens_every_row(tmp_path):
    # User rule: every exported text passes the GLM screen, a first turn with no tool result included. 259 C5 rows had
    # skipped it, and a hand read found wrong game facts in them (2026-11-30).
    seen = []

    def fake_screen(items, d):
        seen.extend(i["id"] for i in items)
        return {i["id"]: {"verdict": "fail" if i["id"].endswith("/1") else "pass"} for i in items}

    rows, rep = E.export([write_run(tmp_path / "r")], changed=lambda sha: False, off_share=0.0, screen_fn=fake_screen)
    assert seen == ["c5/c5/q1/s2a/0", "c5/c5/q1/s2a/1"] and rep["screen"] == {"pass": 1, "fail": 1}
    assert [r["shape"] for r in rows] == ["s2a_tool"] and rep["pre_quota_by_group"] == {"s2a": 1}


def test_export_screens_the_answer_of_a_thinking_off_row(tmp_path):
    seen = []

    def fail_all(items, d):
        seen.extend(items)
        return {i["id"]: {"verdict": "fail"} for i in items}

    rows, _ = E.export([write_run(tmp_path / "r")], changed=lambda sha: False, off_share=1.0, screen_fn=fail_all)
    assert [(i["id"], i["think"], i["question"]) for i in seen] == [("c5/c5/q1/off", ANS["answer"], Q)] and rows == []


def test_export_widens_notes_excludes_rejected_composer_excludes_za_and_audits_smogon(tmp_path):
    # 1. Intermediate Critic-rejected composer draft is dropped, final accepted composer keeps wide notes[:35000],
    #    router/planner are screened, Smogon agent_off is audited before quota(), and Z-A seeds are skipped.
    d = tmp_path / "r"
    d.mkdir(parents=True)
    ds = d / "seeds.jsonl"
    qid_sm = "strategy/smogon/analyses/gen8/monotype/sableye.md#0/1.0"
    qid_za = "dossiers/location/wild-zone-17.md#0/1.0"
    qid_s2 = "dossiers/pokemon/garchomp.md#0/1.0"
    seeds = [
        {"id": qid_sm, "question": Q, "stratum": "c5_knowledge", "games": ["Sword"]},
        {"id": qid_za, "question": "Wild Zone 17 question?", "stratum": "c5_knowledge", "games": ["Legends: Z-A"]},
        {"id": qid_s2, "question": Q, "stratum": "c5_knowledge", "games": ["Scarlet"]},
    ]
    ds.write_text("".join(json.dumps(s) + "\n" for s in seeds))

    long_ev = TOOL_OUT + "\n" + ("E9 detail padding " * 1400)   # > 20,000 chars, < 35,000 chars
    m0 = [{"role": "system", "content": "SYS"}, {"role": "user", "content": Q}]
    call = {"id": "c0", "name": "get_pokemon", "arguments": {"name": "Garchomp"}, "raw": '{"name": "Garchomp"}', "error": None}
    m1 = [*m0, {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_pokemon", "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "c0", "content": TOOL_OUT}]
    bad_comp = {**ANS, "answer": "Bad draft contradicted by E1."}
    router_out = json.dumps({"intents": ["fact"], "games": [], "gens": [], "game_dependent": False,
                             "out_of_scope": False, "source": "llm", "confident": True, "fallback": False})
    plan_out = json.dumps({"steps": [{"id": "s1", "specialist": "data", "goal": "Check Garchomp.", "depends_on": []}]})
    spans = [
        # Smogon run: forced into agent_off (short wrap) to verify smogon_fn audits agent_off too
        span(qid_sm, m0, {"text": "", "reasoning": THINK, "tool_calls": [call]}, node="s2a"),
        span(qid_sm, m1, {"text": json.dumps(ANS), "reasoning": "Short wrap.", "tool_calls": []}, node="s2a"),
        # S2 run with rejected composer/3 and accepted composer/5 + router + planner
        span(qid_s2, m0, {"text": router_out, "reasoning": THINK * 2, "tool_calls": []}, node="router"),
        span(qid_s2, m0, {"text": plan_out, "reasoning": THINK * 3, "tool_calls": []}, node="planner"),
        span(qid_s2, [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"Question: {Q}\nEvidence:\n{long_ev}"}],
             {"text": json.dumps(bad_comp), "reasoning": FINAL_THINK * 2, "tool_calls": []}, node="composer"),
        span(qid_s2, m0, {"text": '{"supported": false, "unsupported_claims": ["Bad"], "missing": null}', "reasoning": FINAL_THINK * 3, "tool_calls": []}, node="critic"),
        span(qid_s2, [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"Question: {Q}\nEvidence:\n{long_ev}\n\nFailed checks:\n- Bad"}],
             {"text": json.dumps(ANS), "reasoning": FINAL_THINK * 2, "tool_calls": []}, node="composer"),
        span(qid_s2, m0, {"text": '{"supported": true, "unsupported_claims": [], "missing": null}', "reasoning": FINAL_THINK * 3, "tool_calls": []}, node="critic"),
    ]
    (d / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in spans))
    ok_res = lambda i: {"id": i, "verdict": "correct", "error": None, "answer": ANS,
                        "meta": {"tool_calls": 1, "tool_calls_ok": 1, "citations_valid": True, "budget": None}}
    (d / "results.jsonl").write_text("".join(json.dumps(ok_res(i)) + "\n" for i in (qid_sm, qid_za, qid_s2)))
    (d / "manifest.json").write_text(json.dumps({"git": {"sha": "abc"}, "split": str(ds)}))

    scr_items, sm_items = {}, {}

    def fake_scr(items, rd):
        scr_items.update({i["id"]: i for i in items})
        return {i["id"]: {"verdict": "pass"} for i in items}

    def fake_sm(items, rd):
        sm_items.update({i["id"]: i for i in items})
        return {i["id"]: {"verdict": "fail", "reason": "sandstorm error"} for i in items}

    rows, rep = E.export([d], off_share=1.0, changed=lambda sha: False, screen_fn=fake_scr, smogon_fn=fake_sm)
    assert rep["runs"].get("held out (Z-A)") == 1
    assert f"c5/{qid_sm}/off" in sm_items   # Smogon agent_off was audited and dropped BEFORE quota()
    assert rep["smogon_screen"] == {"fail": 1}
    assert all(r["id"] != f"c5/{qid_sm}/off" for r in rows)
    # The router and the thinking-off row are screened too (the planner think here is outside its length band, so it is no
    # candidate); composer/4 got full >20k evidence; rejected composer/2 excluded
    assert {f"c5/{qid_s2}/router/0", f"c5/{qid_sm}/off"} <= set(scr_items)
    comp_ids = [r["id"] for r in rows if "/composer/" in r["id"]]
    assert comp_ids == [f"c5/{qid_s2}/composer/4"]
    assert len(scr_items[f"c5/{qid_s2}/composer/4"]["notes"]) > 20000


def test_export_off_copy_is_one_multiturn_row(tmp_path):
    rows, _ = E.export([write_run(tmp_path / "r")], changed=lambda sha: False, off_share=1.0, screen_fn=lambda i, d: {})
    assert len(rows) == 1 and rows[0]["thinking"] is False and rows[0]["shape"] == "agent_off"
    assert "reasoning_content" not in json.dumps(rows[0]["messages"])


@pytest.mark.needs_data("data/eval/v3/dev.jsonl")
def test_export_refuses_eval_ids(tmp_path):
    from pokesage.eval import data
    dev = data.rows("dev3")[0]["id"]
    with pytest.raises(RuntimeError, match="eval ids"):
        run([write_run(tmp_path / "r", qid=dev)])


def test_export_reads_only_a_questions_latest_attempt(tmp_path):
    # 2026-11-30: a killed run left half-asked questions in the trace; the resume appends them again under a new trace_id.
    # Judge calls (appended at grading, their own trace_id) must not count as an attempt.
    d = write_run(tmp_path / "r")
    clean, _ = run([d])
    f = d / "trace.jsonl"
    aborted = {**span("c5/q1", [{"role": "user", "content": "ABORTED"}], {"text": "", "reasoning": THINK, "tool_calls": []}), "trace_id": "t0"}
    judge = {**span("c5/q1", [], {"text": "{}", "reasoning": ""}, node="judge"), "trace_id": "t2"}
    f.write_text(json.dumps(aborted) + "\n" + f.read_text() + json.dumps(judge) + "\n")
    rows, rep = run([d])
    assert clean and rows == clean and rep["runs"] == {"kept": 1}
    assert [a["node"] for a in E._spans(d)] == ["s2a", "s2a", "judge"]


def test_quota_holds_node_shares_without_padding():
    import random
    cands = [{"group": "s2a"} for _ in range(40)] + [{"group": "composer"} for _ in range(5)]
    out = E.quota(cands, random.Random(1))
    n = {g: sum(c["group"] == g for c in out) for g in ("s2a", "composer")}
    assert n == {"s2a": 13, "composer": 5}   # composer (15%) is the scarce group: s2a is cut to keep 40:15


def test_quota_planner_does_not_cap_the_total():
    import random
    pool = lambda p: [{"group": g} for g, n in (("s2a", 40), ("composer", 15), ("planner", p)) for _ in range(n)]   # noqa: E731
    n = lambda out: {g: sum(c["group"] == g for c in out) for g in ("s2a", "composer", "planner")}   # noqa: E731
    assert n(E.quota(pool(2), random.Random(1))) == {"s2a": 40, "composer": 15, "planner": 2}
    assert n(E.quota(pool(30), random.Random(1))) == {"s2a": 40, "composer": 15, "planner": 10}


def test_not_covered_detector():
    row = lambda a: {"messages": [{"role": "assistant", "content": json.dumps({**ANS, **a})}]}   # noqa: E731
    assert E._not_covered(row({"answer": "The sources do not mention its Gen 3 location."}))
    assert not E._not_covered(row({}))


def test_export_keeps_recovered_tool_errors_and_turn0_names_and_filters_length_per_turn(tmp_path):
    # 1. Recovered tool error (tool_calls_ok < tool_calls) + Turn-0 unretrieved entity name (no tool msg yet)
    d = tmp_path / "recov"
    d.mkdir(parents=True)
    ds = d / "seeds.jsonl"
    ds.write_text(json.dumps({"id": "c5/q_recov", "question": "What type is Garchomp?", "stratum": "c5_knowledge"}) + "\n")
    m0 = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "What type is Garchomp?"}]
    call = {"id": "c0", "name": "get_pokemon", "arguments": {"name": "Garchomp"}, "raw": '{"name": "Garchomp"}', "error": None}
    m1 = [*m0, {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_pokemon", "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "c0", "content": TOOL_OUT}]
    turn0_think = "I should check Rough Skin and Sand Veil for Garchomp using get_pokemon before answering anything. " * 3
    spans = [span("c5/q_recov", m0, {"text": "", "reasoning": turn0_think, "tool_calls": [call]}),
             span("c5/q_recov", m1, {"text": json.dumps(ANS), "reasoning": FINAL_THINK, "tool_calls": []})]
    (d / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in spans))
    (d / "results.jsonl").write_text(json.dumps({
        "id": "c5/q_recov", "verdict": "correct", "error": None, "answer": ANS,
        "meta": {"tool_calls": 2, "tool_calls_ok": 1, "citations_valid": True, "budget": None},
    }) + "\n")
    (d / "manifest.json").write_text(json.dumps({"git": {"sha": "abc"}, "split": str(ds)}))

    rows, rep = run([d])
    assert [r["shape"] for r in rows] == ["s2a_tool", "s2a_final"] and rep["runs"] == {"kept": 1}

    # 2. Per-turn _band length filter keeps valid composer turn even when specialist tool turn is < floor (50)
    d2 = tmp_path / "s2_partial"
    d2.mkdir(parents=True)
    ds2 = d2 / "seeds.jsonl"
    ds2.write_text(json.dumps({"id": "c5/q_s2", "question": Q, "stratum": "c5_knowledge"}) + "\n")
    ev_user = [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"Question: {Q}\nEvidence:\n{TOOL_OUT}"}]
    comp_think = "E1 states Garchomp is Dragon/Ground and supports citing E1 directly without any assumptions. " * 15
    s2_spans = [
        span("c5/q_s2", m0, {"text": "", "reasoning": "Too short.", "tool_calls": [call]}, node="data"),
        span("c5/q_s2", ev_user, {"text": json.dumps(ANS), "reasoning": comp_think, "tool_calls": []}, node="composer"),
        span("c5/q_s2", m0, {"text": '{"verdict": "correct"}', "reasoning": "", "tool_calls": []}, node="judge"),
    ]
    (d2 / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in s2_spans))
    (d2 / "results.jsonl").write_text(json.dumps({
        "id": "c5/q_s2", "verdict": "correct", "error": None, "answer": ANS,
        "meta": {"tool_calls": 1, "tool_calls_ok": 1, "citations_valid": True, "budget": None},
    }) + "\n")
    (d2 / "manifest.json").write_text(json.dumps({"git": {"sha": "abc"}, "split": str(ds2)}))

    rows2, rep2 = run([d2])
    assert [r["shape"] for r in rows2] == ["composer_final"] and rep2["runs"] == {"kept": 1}


def test_export_s2a_off_quota_prioritizes_short_and_stripped_multiturn(tmp_path):
    # Build 10 clean S2a runs: 2 short (<50 tok final), 4 mid (50-199 tok), 4 long multi-turn (>=200 tok)
    # With off_share=0.4 (target_off=4): reserve ~28% (=1) for stripped hard multi-turn (>=200),
    # take the 2 <50 runs next, and pull 1 from 50-199 only to fill the remainder.
    d = tmp_path / "s2a_pool"
    d.mkdir(parents=True)
    ds = d / "seeds.jsonl"
    seeds, spans, results = [], [], []
    m0 = [{"role": "system", "content": "SYS"}, {"role": "user", "content": Q}]
    call1 = {"id": "c0", "name": "get_pokemon", "arguments": {"name": "Garchomp"}, "raw": '{"name": "Garchomp"}', "error": None}
    call2 = {"id": "c1", "name": "search_knowledge", "arguments": {"query": Q}, "raw": json.dumps({"query": Q}), "error": None}
    m1 = [*m0, {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_pokemon", "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "c0", "content": TOOL_OUT}]
    m2 = [*m1, {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_knowledge", "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "c1", "content": TOOL_OUT}]

    for idx in range(10):
        qid = f"q{idx}"
        seeds.append({"id": qid, "question": Q, "stratum": "c5_knowledge"})
        if idx < 2:
            fthink = "E1 gives Garchomp Dragon/Ground."   # < 50 tokens
        elif idx < 6:
            fthink = "E1 confirms Garchomp is Dragon/Ground for this lookup cleanly. " * 4   # ~60 tokens (50-199)
        else:
            fthink = FINAL_THINK   # > 200 tokens
        spans.append(span(qid, m0, {"text": "", "reasoning": THINK, "tool_calls": [call1]}))
        if idx >= 6:
            spans.append(span(qid, m1, {"text": "", "reasoning": THINK, "tool_calls": [call2]}))
            spans.append(span(qid, m2, {"text": json.dumps(ANS), "reasoning": fthink, "tool_calls": []}))
        else:
            spans.append(span(qid, m1, {"text": json.dumps(ANS), "reasoning": fthink, "tool_calls": []}))
        results.append({"id": qid, "verdict": "correct", "error": None, "answer": ANS,
                        "meta": {"tool_calls": 1, "tool_calls_ok": 1, "citations_valid": True, "budget": None}})

    ds.write_text("".join(json.dumps(s) + "\n" for s in seeds))
    (d / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in spans))
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (d / "manifest.json").write_text(json.dumps({"git": {"sha": "abc"}, "split": str(ds)}))

    rows, rep = E.export([d], off_share=0.4, seed=7, changed=lambda sha: False,
                         screen_fn=lambda items, rd: {i["id"]: {"verdict": "pass"} for i in items})
    off_ids = sorted(r["id"] for r in rows if r["shape"] == "agent_off")
    assert len(off_ids) == 4
    assert "c5/q0/off" in off_ids and "c5/q1/off" in off_ids   # both <50 runs routed to agent_off first
    assert sum(int(i.split("/q")[1].split("/")[0]) >= 6 for i in off_ids) == 1   # ~28% (1/4) reserved for stripped multi-turn
    assert sum(2 <= int(i.split("/q")[1].split("/")[0]) < 6 for i in off_ids) == 1   # 1 pulled from 50-199 to fill cap


def test_export_rejects_qwen_format_violations(tmp_path):
    fenced_ans = {**ANS, "answer": "```json\n{\"x\": 1}\n```."}
    d1 = write_run(tmp_path / "bad_fence")
    tr = [json.loads(l) for l in (d1 / "trace.jsonl").open()]
    tr[-1]["attrs"]["langfuse.observation.output"]["text"] = json.dumps(fenced_ans)
    (d1 / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr))
    rows1, _ = run([d1])
    assert [r["shape"] for r in rows1] == ["s2a_tool"]   # fenced final rejected by check_row, tool turn kept

    d2 = write_run(tmp_path / "bad_markup")
    tr2 = [json.loads(l) for l in (d2 / "trace.jsonl").open()]
    tr2[0]["attrs"]["langfuse.observation.output"]["tool_calls"][0]["arguments"] = {"name": "Garchomp</parameter>"}
    tr2[0]["attrs"]["langfuse.observation.output"]["tool_calls"][0]["raw"] = '{"name": "Garchomp</parameter>"}'
    (d2 / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr2))
    rows2, _ = run([d2])
    assert [r["shape"] for r in rows2] == ["s2a_final"]   # tool turn with markup rejected by check_row, final kept

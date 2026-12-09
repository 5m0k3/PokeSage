"""M5 Task 7: node metrics from a tiny synthetic run (results.jsonl + trace.jsonl + eval rows). No real runs, no models."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from pokesage.eval import data, nodes

T0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
QUOTE = "The quick brown fox jumps over the lazy dog near the river bank."


def span(name, qid, at=0.0, ms=100.0, **attrs):
    for k in ("input", "output"):
        if k in attrs:
            attrs[f"langfuse.observation.{k}"] = attrs.pop(k)
    return {"name": name, "trace_id": "t", "span_id": f"{name}{at}{qid}", "parent_id": None,
            "start": (T0 + timedelta(seconds=at)).isoformat(), "duration_ms": ms, "status": "UNSET",
            "attrs": {"question_id": qid, **attrs}}


def route(intents, dep=False, oos=False, src="rules"):
    return {"intents": intents, "games": [], "gens": [], "game_dependent": dep, "out_of_scope": oos, "source": src,
            "confident": True, "fallback": False}


def res(qid, stratum, bucket, rt, **kw):
    ans = kw.pop("answer", {"answer_type": "answer", "answer": "x", "citations": [], "confidence": "high"})
    return {"id": qid, "split": "dev", "stratum": stratum, "bucket": bucket, "grader": kw.pop("grader", "judge"),
            "answer": ans, "error": None, "latency_ms": 1000.0, "verdict": "correct",
            "meta": {"route": rt, "plan": None, "node_calls": 3, "budget": None, "critic_loops": 0, "tool_calls": 1,
                     "truncated_results": 0, **kw}}


ROWS = [
    {"id": "a", "stratum": "skill_legality", "bucket": "skills", "games": ["emerald"], "gens": ["all"]},
    {"id": "b", "stratum": "skill_clarify", "bucket": "skills", "games": ["all"], "gens": ["all"]},
    {"id": "c", "stratum": "held", "bucket": "pokemon", "games": ["emerald"], "gens": ["3"], "evidence": QUOTE},
    {"id": "d", "stratum": "held", "bucket": "smogon", "games": [], "gens": []},
    {"id": "e", "stratum": "skill_stat", "bucket": "skills", "games": ["all"], "gens": ["9"],
     "inputs": {"gen": 9, "species": "Electivire", "stat": "def", "base": 67, "level": 100, "iv": 0, "ev": 156, "nature": "Brave"}},
    {"id": "f", "stratum": "held", "bucket": "pokemon", "games": ["emerald"], "gens": ["3"], "evidence": "Some other sentence that is absent."},
    {"id": "g", "stratum": "held", "bucket": "pokemon", "games": [], "gens": []},
]


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "rows", lambda split: ROWS)
    monkeypatch.setattr(data, "gold", lambda: {})
    monkeypatch.setattr(data, "errata", lambda: {})
    rs = [res("a", "skill_legality", "skills", route(["legality"])),
          res("b", "skill_clarify", "skills", route(["fact"], dep=True)),
          res("c", "held", "pokemon", route(["knowledge"], src="llm")),
          res("d", "held", "smogon", route(["fact"])),                 # a miss: smogon expects strategy
          res("e", "skill_stat", "skills", route(["calculation"])),
          res("f", "held", "pokemon", route(["knowledge"])),
          res("g", "held", "pokemon", None)]                          # guard-rejected: out of the router metrics
    sp = [span("node analyse", "a", output={"games": ["emerald"], "gens": [], "entities": [], "formats": []}),
          span("llm router", "c", ms=50, node="router", repaired=True),
          span("llm router", "d", ms=50, node="router", parse_error="bad json"),
          span("node route", "a", ms=10), span("node route", "b", ms=30),
          # e: one stat_value call, the nature is wrong (6 of 7 fields right)
          span("node specialist:calc", "e", input={"step": "s1"}),
          span("tool stat_value", "e", at=1, ok=True, evidence_id="s1.1",
               input={"stat": "def", "level": 100, "species": "Electivire", "iv": 0, "ev": 156, "nature": "Adamant", "gen": 9}),
          # c finds its quote through a search that names the game; f does not
          span("node specialist:knowledge", "c", input={"step": "s1"}),
          span("tool search_knowledge", "c", at=1, ok=True, evidence_id="s1.1", input={"query": "fox", "games": ["emerald"]}),
          span("llm composer", "c", at=2, node="composer",
               input=[{"role": "system", "content": "s"}, {"role": "user", "content": f"Question: q\n\nEvidence:\n[E1] chunk doc.md § H\n{QUOTE}"}]),
          span("node specialist:knowledge", "f", input={"step": "s1"}),
          span("tool search_knowledge", "f", at=1, ok=True, evidence_id="s1.1", input={"query": "x"}),
          span("llm composer", "f", at=2, node="composer",
               input=[{"role": "user", "content": "Question: q\n\nEvidence:\n[E1] chunk doc.md § H\nunrelated text"}]),
          # d: two parallel branches of 4 s starting 0.1 s apart, then the join
          span("node specialist:data", "d", at=0.0, ms=4000, input={"step": "s1"}),
          span("node specialist:knowledge", "d", at=0.1, ms=4000, input={"step": "s2"}),
          span("node join", "d", at=4.2, ms=5)]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sp), encoding="utf-8")
    return tmp_path


def test_router_accuracy_on_fixture(run):
    r = nodes.node_metrics(run, check=run / "none.jsonl")["nodes"]["router"]
    assert (r["intent_accuracy"]["value"], r["intent_accuracy"]["n"]) == (0.8333, 6)   # d misses; g (route None) excluded
    assert r["intent_accuracy"]["target"] == 0.9 and r["intent_accuracy"]["ok"] is False
    assert r["game_dependent_recall"]["value"] == 1.0 and r["game_dependent_recall"]["n"] == 1
    assert r["game_dependent_false_alarm"]["value"] == 0.0 and r["game_dependent_false_alarm"]["n"] == 3   # a, c, f name a game
    assert r["out_of_scope_recall"]["value"] is None and r["out_of_scope_recall"]["n"] == 0                # no such rows: None, no crash
    assert r["schema_valid"]["value"] == 0.5 and r["rules_share"]["value"] == 0.8333
    assert r["latency_p95_ms"]["value"] == pytest.approx(29.0)


def test_router_label_noise_note(run):
    chk = run / "router_check.jsonl"
    # live agreement: c is a pokemon row (accepts knowledge), d is smogon (strategy only)
    chk.write_text("".join(json.dumps({"id": i, "hand": h}) + "\n" for i, h in
                           (("c", ["knowledge"]), ("g", ["strategy"]), ("d", ["mechanic"]), ("zz", ["fact"]))), encoding="utf-8")
    assert "2/3" in nodes.node_metrics(run, check=chk)["nodes"]["router"]["intent_accuracy"]["note"]


def test_calc_input_extraction(run):
    c = nodes.node_metrics(run, check=run / "none.jsonl")["nodes"]["calc"]
    assert c["input_extraction"]["n"] == 7 and c["input_extraction"]["value"] == pytest.approx(6 / 7, abs=1e-3)
    assert c["calls_per_question"]["value"] == 1.0
    assert c["legality_verified_present"]["value"] is None            # no damage_calc: n 0, no crash


def test_quote_in_evidence(run):
    k = nodes.node_metrics(run, check=run / "none.jsonl")["nodes"]["knowledge"]
    assert (k["quote_in_evidence"]["value"], k["quote_in_evidence"]["n"]) == (0.5, 2)
    assert k["filter_discipline"]["value"] == 0.5 and k["filter_discipline"]["n"] == 2   # f names a game, searched without it


def test_speedup(run):
    o = nodes.node_metrics(run, check=run / "none.jsonl")["nodes"]["orchestrator"]
    assert o["parallel_speedup"]["n"] == 1 and o["parallel_speedup"]["value"] == pytest.approx(8 / 4.1, abs=1e-3)
    assert nodes.node_metrics(run)["nodes"]["strategist"]["format_match"]["value"] is None   # no strategist steps


def test_nodes_cli(run, monkeypatch, capsys):
    from pokesage.eval import __main__ as cli
    monkeypatch.setattr("sys.argv", ["eval", "nodes", str(run)])
    cli.main()
    md = run / "nodes.md"
    assert str(md) in capsys.readouterr().out and "## router" in md.read_text(encoding="utf-8")
    assert json.loads((run / "nodes.json").read_text(encoding="utf-8"))["nodes"]["router"]["intent_accuracy"]["target"] == 0.9


def test_no_node_spans_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "rows", lambda split: ROWS)
    (tmp_path / "results.jsonl").write_text(json.dumps(res("a", "skill_legality", "skills", None)) + "\n", encoding="utf-8")
    (tmp_path / "trace.jsonl").write_text(json.dumps(span("llm s2a", "a")) + "\n", encoding="utf-8")
    from pokesage.eval import __main__ as cli
    monkeypatch.setattr("sys.argv", ["eval", "nodes", str(tmp_path)])
    cli.main()
    assert "no node spans" in capsys.readouterr().out


def test_splits_come_from_config():
    from pokesage import settings
    assert {"dev", "test", "adversarial", "out_of_scope"} <= set(settings.load("eval").splits)


def _turn(cond, a_args, b_args, **top):
    want = {"gen": 9, "level": 50, "condition": cond,
            "a": {"species": "Pawmot", "nature": "neutral-nature", "spe_evs": 0, "move": "Crunch"},
            "b": {"species": "Sableye", "nature": "Timid", "spe_evs": 252, "move": "Skill Swap"}}
    got = {"gen": 9, "level": 50, "a": {"species": "Pawmot", "move": "Crunch", "spe_evs": 0, **a_args},
           "b": {"species": "Sableye", "move": "Skill Swap", "nature": "Timid", "spe_evs": 252, **b_args}, **top}
    return nodes.extraction("skill_turn_order", want, got)


def test_turn_order_condition_flags():
    assert all(_turn("Sableye is paralyzed", {}, {"paralyzed": True}))                 # the named side, not the other
    assert not all(_turn("Sableye is paralyzed", {"paralyzed": True}, {}))             # wrong side, and missed
    assert all(_turn("Tailwind is up on Pawmot's side", {"tailwind": True}, {}))
    assert all(_turn("Trick Room is active", {}, {}, trick_room=True))
    assert all(_turn(None, {}, {}))
    assert not all(_turn(None, {}, {"paralyzed": True}))                               # an invented condition


def test_tool_msgs_reads_every_knowledge_call(run):
    def call(eid):
        return span("llm knowledge", "c", node="knowledge", input=[{"role": "tool", "content": json.dumps({"evidence_id": eid, "x": 1})}])
    q = {"llm": {"knowledge": [call("s1.1"), call("s2.1")]}}
    assert set(nodes._tool_msgs(q, "knowledge")) == {"s1.1", "s2.1"}


def _plan_run(tmp_path, monkeypatch, rows, rs, sp):
    monkeypatch.setattr(data, "rows", lambda split: rows)
    monkeypatch.setattr(data, "gold", lambda: {})
    monkeypatch.setattr(data, "errata", lambda: {})
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sp + [span("node route", rs[0]["id"])]), encoding="utf-8")   # any node span
    return nodes.node_metrics(tmp_path, check=tmp_path / "none.jsonl")["nodes"]["planner"]


def test_planner_via_named_in_any_call(tmp_path, monkeypatch):
    rows = [{"id": i, "stratum": "skill_multi_hop", "bucket": "skills", "games": [], "gens": [], "gold": {"via": "Kadabra"}} for i in "ab"]
    rs = [res(i, "skill_multi_hop", "skills", route(["multi_hop"])) for i in "ab"]
    sp = [span("tool get_pokemon", "a", at=0, input={"name": "Abra"}), span("tool get_pokemon", "a", at=1, input={"name": "kadabra"}),
          span("tool get_pokemon", "b", at=0, input={"name": "Abra"})]
    assert _plan_run(tmp_path, monkeypatch, rows, rs, sp)["multi_hop_via_first"]["value"] == 0.5   # a names via in its last call, b never


def test_planner_single_intent_step_counts(tmp_path, monkeypatch):
    rows = [{"id": i, "stratum": "held", "bucket": "pokemon", "games": [], "gens": []} for i in "abc"]
    plan = lambda n: {"steps": [{}] * n}
    rs = [res("a", "held", "pokemon", route(["fact"]), plan=plan(2)),        # fact: data + knowledge by design
          res("b", "held", "pokemon", route(["knowledge"]), plan=plan(2)),   # wrong
          res("c", "held", "pokemon", route(["fact"]), plan=plan(3))]        # wrong
    assert _plan_run(tmp_path, monkeypatch, rows, rs, [])["single_intent_wrongly_planned"]["value"] == 0.6667

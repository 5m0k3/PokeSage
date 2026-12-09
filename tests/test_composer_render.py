"""R4 Task 7 (plans 37, 38): C3 composer re-render."""
import json

from pokesage.agents.contract import Answer
from pokesage.agents.graph.composer import Composer
from pokesage.agents.graph.state import Route
from pokesage.llm.fake import FakeLLM, reply
from pokesage.retrieval.query import Query
from pokesage.synth import composer_render as cr

CTX = [{"doc": f"pokemon/p{i}.md", "header": f"P{i}: Moves", "root": "Summary." if i == 1 else None, "section_id": f"p{i}#s1",
        "text": f"Fact number {i}."} for i in range(1, 8)]
ANS = {"answer_type": "answer", "answer": "Fact one [E1].", "value": None, "game_assumed": [], "assumptions": [],
       "citations": ["E1"], "confidence": "high", "flags": []}
ROUTE = Route(intents=["knowledge"], games=[], gens=[], game_dependent=False, out_of_scope=False, source="rules")
Q = "What is fact one?"


def c2row(answer=ANS, think="I read E1 and it says fact one. " * 40, on=True):
    return {"id": "c2/seed1", "part": "C2", "question": Q, "train_think": on, "reasoning": think if on else "",
            "messages": [{"role": "user", "content": "naive"}, {"role": "assistant", "content": json.dumps(answer)}]}


def test_c3_request_matches_composer_compose():
    fake = FakeLLM([reply(json.dumps(ANS))])
    Composer(client=fake).compose({"question": Q, "qid": "q", "route": ROUTE, "mode": "benchmark", "evidence": cr.evidence(CTX)})
    sent = [{k: m[k] for k in ("role", "content")} for m in fake.calls[0]["messages"]]
    assert cr.request(Q, CTX, ROUTE) == sent   # byte for byte what S2's composer sends (first draft)
    assert "[E5]" in sent[1]["content"] and "[E6]" not in sent[1]["content"]


def test_c3_keeps_citation_ids_unchanged():
    row = cr.to_composer(c2row(), CTX, Q, ROUTE)
    a = Answer.model_validate_json(row["messages"][-1]["content"])
    assert row["id"] == "c3/seed1" and row["part"] == "C3" and a.citations == ["E1"] and row["messages"][-1]["reasoning_content"]


def test_c3_drops_rows_citing_E6_E7():
    assert cr.to_composer(c2row({**ANS, "citations": ["E6"]}), CTX, Q, ROUTE) is None
    assert cr.to_composer(c2row({**ANS, "answer": "From E7, fact seven."}), CTX, Q, ROUTE) is None
    assert cr.to_composer(c2row(think="E6 says something. " * 40), CTX, Q, ROUTE) is None
    assert cr.to_composer(c2row(think="(page: pokemon/p1.md) says fact one. " * 20), CTX, Q, ROUTE) is None


def test_c3_route_from_rules_not_llm():
    seen = []
    r = cr.route_for("What does Garchomp learn at level 48?", analyser=lambda q: seen.append(q) or Query(q, q.split()))
    assert seen and isinstance(r, Route) and r.source != "llm"


def test_c3_select_hits_80_20():
    rows = [{"id": f"a{i}", "train_think": True} for i in range(900)] + [{"id": f"b{i}", "train_think": False} for i in range(400)]
    out = cr.c3_select(rows, n=1000)
    assert len(out) == 1000 and sum(r["train_think"] for r in out) == 800
    short = cr.c3_select(rows[:500] + rows[900:950], n=1000)   # 500 on, 50 off: off never padded by on, on capped by its pool
    assert sum(r["train_think"] for r in short) == 500 and len(short) == 550


def test_c3_row_passes_qwen_format_and_render_turns():
    from pokesage.finetune import data, qwen_format
    from test_finetune_data import FakeTok
    for on in (True, False):
        row = cr.to_composer(c2row(on=on), CTX, Q, ROUTE)
        assert row["thinking"] is on and row["shape"] == "composer" and row["tools"] is None
        assert qwen_format.check_row(row) == []
        rendered = data.render_turns(row, FakeTok())
        assert len(rendered) == 1 and (bool(rendered[0]["think_spans"]) is on)

"""R5 (plan 44): the real Qwen tokenizer adapter and Dataset C assembly."""

import json
from collections import Counter
from pathlib import Path

import pytest

from pokesage.finetune import data
from pokesage.finetune import tokenizer as qtok

FIX = Path(__file__).parent / "fixtures"
real = pytest.mark.skipif(not qtok.DEFAULT.exists(), reason="tokenizer.json not fetched (pokesage.finetune.tokenizer.fetch)")


@pytest.fixture(scope="module")
def tok():
    return qtok.QwenTokenizer()


@real
def test_tokenizer_special_tokens_match_fixture(tok):
    added = json.loads((FIX / "qwen3_5_added_tokens.json").read_text(encoding="utf-8"))["added_tokens"]
    for s, i in added.items():
        assert tok.encode(s) == [i], s


@real
def test_render_turns_works_with_real_tokenizer(tok):
    row = {"id": "t", "thinking": True, "tools": None, "messages": [
        {"role": "user", "content": "Is Spark physical?"},
        {"role": "assistant", "content": '{"answer":"Yes, from Gen IV."}', "reasoning_content": "Gen IV split."}]}
    [item] = data.render_turns(row, tok)
    (a, b), = item["think_spans"]
    assert 0 < a < b < len(item["input_ids"]) and tok.encode("</think>")[0] == item["input_ids"][b]


# ---- Task 2: load, convert, clean -------------------------------------------------------------------------------
from pokesage.finetune import assemble as A   # noqa: E402

ANS = '{"answer_type":"answer","answer":"## Set\\nUse Spore.","citations":[]}'


def c1(on: bool) -> dict:
    return {"id": "c1/x", "part": "C1", "train_think": on, "reasoning": "I recall Spore." if on else "",
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": ANS}]}


def test_c1_thinking_row_converts_to_think_span():
    r = A.to_c_row(c1(True))
    assert r["thinking"] and r["shape"] == "closed_book" and "reasoning" not in r
    assert r["messages"][-1]["reasoning_content"] == "I recall Spore."


@real
def test_c1_converted_row_renders_think_span(tok):
    [item] = data.render_turns(A.to_c_row(c1(True)), tok)
    assert item["think_spans"]


def test_c2_off_row_has_no_reasoning():
    row = {"id": "c2/x", "part": "C2", "train_think": False, "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": ANS, "reasoning_content": "old think"}]}
    r = A.to_c_row(row)
    assert r["thinking"] is False and "reasoning_content" not in r["messages"][-1] and r["shape"] == "naive_rag"


def test_fix_headings_removes_markdown_heading_only():
    r = A.to_c_row(c1(False))
    r["messages"][-1]["content"] = ANS.replace("Use Spore.", "Use Spore, the #1 pick.")
    assert A.fix_headings(r)
    assert json.loads(r["messages"][-1]["content"])["answer"] == "Set\nUse Spore, the #1 pick."
    assert not A.fix_headings(r) and not qwen_format_problems(r)


def qwen_format_problems(r):
    from pokesage.finetune import qwen_format
    return qwen_format.check_row(r)


def test_c5_index_must_be_pplx():
    A.check_index({"id": "c5/a", "part": "C5", "index": "pplx"})
    with pytest.raises(ValueError):
        A.check_index({"id": "c5/b", "part": "C5"})


def test_c2_to_c4_must_not_be_pplx():
    A.check_index({"id": "c4/a", "part": "C4"})
    with pytest.raises(ValueError):
        A.check_index({"id": "c3/a", "part": "C3", "index": "pplx"})


def test_sync_react_replaces_body_keeps_schema_note():
    old = A.REACT_START + " old body" + A.NOTE + " schema {}"
    r = {"messages": [{"role": "system", "content": old}, {"role": "user", "content": "q"}]}
    assert A.sync_react(r, A.REACT_START + " new body")
    assert r["messages"][0]["content"] == A.REACT_START + " new body" + A.NOTE + " schema {}"
    assert not A.sync_react(r, A.REACT_START + " new body")


def test_load_refuses_wrong_c5_file(tmp_path):
    f = tmp_path / "c5_q1_export.screened.jsonl"
    f.write_text("")
    with pytest.raises(ValueError, match="sha256"):
        A.load({"C5": [f]})


def test_load_raises_when_many_rows_fail_format(tmp_path):
    f = tmp_path / "c3.jsonl"
    bad = {"id": "c3/x", "thinking": True, "tools": None, "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": ANS}]}   # empty think on a thinking-on row
    f.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="check_row"):
        A.load({"C3": [f]})


# ---- Task 3: held-out games, eval overlap, length -----------------------------------------------------------------
def answered(part: str, rid: str, games: list[str], question: str = "Where is Ralts?") -> dict:
    ans = json.dumps({"answer_type": "answer", "answer": "Route 102.", "game_assumed": games}, separators=(",", ":"))
    return {"id": rid, "part": part, "question": question, "thinking": False, "tools": None,
            "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": ans}]}


def test_assemble_drops_held_out_only_rows():
    assert A.held_out_class(answered("C1", "c1/a", ["legends-za"])) == "only"
    assert A.held_out_class(answered("C1", "c1/b", ["Pokémon Legends: Z-A", "champions"])) == "only"
    assert A.held_out_class(answered("C1", "c1/c", ["scarlet-violet", "legends-za"])) == "mixed"
    assert A.held_out_class(answered("C1", "c1/d", ["scarlet-violet"])) == "none"
    tool_turn = {"id": "c4/two_hop/x#0/t0", "part": "C4", "messages": [{"role": "assistant", "content": ""}]}
    assert A.held_out_class(tool_turn) == "none"


def test_qid_per_part():
    assert A.qid({"id": "c4/two_hop/a/b.md#0/1.0@m.1/t2", "part": "C4"}) == "a/b.md#0/1.0@m.1"
    assert A.qid({"id": "c4/one_search/a/b.md#0/1.0@m.1", "part": "C4"}) == "a/b.md#0/1.0@m.1"
    assert A.qid({"id": "c4/skill/skills/skill_stat/X/hp/t0", "part": "C4"}) == "skills/skill_stat/X/hp"
    assert A.qid({"id": "c5/a/b.md#0/s2a/3", "part": "C5", "shape": "s2a_final"}) == "a/b.md#0"
    assert A.qid({"id": "c5/a/b.md#0/off", "part": "C5", "shape": "agent_off"}) == "a/b.md#0"


def test_assemble_drops_eval_pages_and_skill_ids(monkeypatch):
    monkeypatch.setattr(A.eval_data, "eval_ids", lambda: frozenset({"v2/kept", "skills/skill_stat/X"}))
    monkeypatch.setattr(A.eval_data, "v3_pages", lambda: frozenset({"pokemon/ralts.md"}))
    rows = [answered("C1", "c1/v2/kept", ["x"], "a"),                         # one of the 134: kept by decision
            {**answered("C4", "c4/skill/skills/skill_stat/X/t0", ["x"]), "question": "b"},   # a v3 skill id
            {**answered("C2", "c2/pokemon/ralts.md#0/1", ["x"], "c"), "doc": "pokemon/ralts.md"},  # a v3 page
            answered("C2", "c2/other.md#0/1", ["x"], "Which route has Ralts in Ruby and Sapphire games?"),
            answered("C2", "c2/far.md#0/1", ["x"], "What does Leftovers do?")]
    evals = [A.content("Which route has Ralts in Ruby and Sapphire?")]
    assert A.eval_overlap(rows, evals) == {"c4/skill/skills/skill_stat/X/t0": "eval_id",
                                           "c2/pokemon/ralts.md#0/1": "v3_page", "c2/other.md#0/1": "near_eval"}


def test_label_files_never_read(tmp_path, monkeypatch):
    from pokesage.synth import build
    (tmp_path / "eval" / "labels").mkdir(parents=True)
    (tmp_path / "eval" / "dev.jsonl").write_text(json.dumps({"question": "Where is Ralts found?"}) + "\n")
    (tmp_path / "eval" / "labels" / "router_check.jsonl").write_text(json.dumps({"question": "What does Leftovers do?"}) + "\n")
    monkeypatch.setattr(build, "DATA_DIR", tmp_path)
    assert build.eval_questions() == [A.content("Where is Ralts found?")]


def test_build_fails_when_too_many_rows_over_max_len():
    rows = [{"id": str(i)} for i in range(100)]
    keep, n = A.drop_long(rows, [10] * 98 + [99, 99], max_len=50)
    assert n == 2 and len(keep) == 98
    with pytest.raises(ValueError, match="max_len"):
        A.drop_long(rows, [10] * 96 + [99] * 4, max_len=50)


def test_review_lists_but_drops_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "stale_q1_ids", lambda: {"c5/q/critic/0"})
    monkeypatch.setattr(A, "question_of", lambda r: r.get("question", "q"))
    critic = {**answered("C5", "c5/q/critic/0", ["sun-moon"]), "shape": "critic_final"}
    rows = [answered("C1", "c1/m", ["scarlet-violet", "legends-za"]), answered("C1", "c1/n", ["x-y"]), critic]
    assert A.review(rows, tmp_path) == {"mixed_held_out": 1, "held_out_name": 0, "stale_prompt_q1": 1}
    assert json.loads((tmp_path / "mixed_held_out.jsonl").read_text())["id"] == "c1/m" and len(rows) == 3


# ---- Task 4: weighting, step order ---------------------------------------------------------------------------------
def mix_rows():
    import random
    rng = random.Random(1)
    rows = [{"id": f"{p}/{i}", "part": p} for p, n in (("C1", 600), ("C2", 120), ("C3", 70), ("C4", 170), ("C5", 37))
            for i in range(n)]
    return rows, [rng.randint(100, 9000) for _ in rows]


def test_every_step_holds_part_mix():
    rows, lengths = mix_rows()
    out = A.order(rows, lengths, step=32)
    share = Counter(r["part"] for r in rows)
    for s in range(0, len(out) - 32 + 1, 32):
        got = Counter(r["part"] for r in out[s:s + 32])
        for p, n in share.items():
            assert abs(got[p] - 32 * n / len(rows)) <= 1, (s, p, got[p])


def test_each_row_appears_once():
    rows, lengths = mix_rows()
    assert sorted(r["id"] for r in A.order(rows, lengths)) == sorted(r["id"] for r in rows)


def test_sorted_inside_step_only():
    rows, lengths = mix_rows()
    n = {r["id"]: x for r, x in zip(rows, lengths)}
    out = A.order(rows, lengths, step=32)
    steps = [out[s:s + 32] for s in range(0, len(out), 32)]
    assert all([n[r["id"]] for r in st] == sorted((n[r["id"]] for r in st), reverse=True) for st in steps)
    firsts = [n[st[0]["id"]] for st in steps]
    assert firsts != sorted(firsts, reverse=True)   # steps themselves are not length-sorted


def test_weighted_shares_per_part_weight():
    counts = [{"part": "C1", "think": 100, "answer": 10}, {"part": "C2", "think": 100, "answer": 10}]
    got = A.weighted_shares(counts, {"C1": 0.1, "C2": 0.5})
    assert got == {"parts": {"C1": 25.0, "C2": 75.0}, "think": 75.0}


def test_drops_mixed_only_for_chosen_parts(monkeypatch):
    monkeypatch.setattr(A, "eval_overlap", lambda rows: {})
    rows = [answered("C1", "c1/m", ["x-y", "legends-za"]), answered("C2", "c2/m", ["x-y", "legends-za"]),
            answered("C2", "c2/o", ["legends-za"])]
    assert A.drops(rows, {"drop_mixed_held_out": ["C1"]}) == {"c1/m": "held_out_mixed", "c2/o": "held_out_only"}


def test_config_w_think_overrides_formula():
    from pokesage import settings
    from pokesage.finetune.train import think_weight
    w = settings.load("finetune").w_think
    assert think_weight(w, {"part": "C1"}) == 0.09 and think_weight(w, {"part": "C5"}) == 0.25
    assert think_weight(0.3, {"part": "C1"}) == 0.3
    with pytest.raises(KeyError):
        think_weight(w, {"part": "A"})


def test_order_small_uneven_parts():
    rows = [{"id": f"{p}{i}", "part": p} for p, n in (("C1", 5), ("C2", 1), ("C3", 2)) for i in range(n)]
    out = A.order(rows, list(range(len(rows))), step=3)
    assert sorted(r["id"] for r in out) == sorted(r["id"] for r in rows)


# ---- Task 5: probe and val -------------------------------------------------------------------------------------------
@pytest.fixture
def probe_env(tmp_path, monkeypatch):
    val_rows = [{"id": f"pokemon/p{i}.md#0/1.0@m.1", "question": f"Where do I find Pokemon number {i} in Emerald?",
                 "answer": f"Route {i}.", "complexity": c, "doc": f"pokemon/p{i}.md", "games": ["emerald"], "gens": ["3"],
                 "bucket": "pokemon", "persona": "P1", "premise": None}
                for i, c in enumerate(["L1_atomic"] * 10 + ["L2_multi_attribute"] * 10 + ["L3_temporal_or_trap"] * 10)]
    skills = [{"id": f"skills/{s}/{k}", "stratum": s, "grader": "code", "question": f"{s} {k}?", "split": "train",
               "difficulty": "D1", "qtype": "procedural"}
              for s in ("skill_stat", "skill_legality") for k in range(6)]
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_rows))
    (tmp_path / "skills.jsonl").write_text("".join(json.dumps(r) + "\n" for r in skills))
    monkeypatch.setattr(A, "A_VAL", tmp_path / "val.jsonl")
    monkeypatch.setattr(A, "SKILLS_TRAIN", tmp_path / "skills.jsonl")
    monkeypatch.setattr(A.eval_data, "eval_ids", lambda: frozenset())
    monkeypatch.setattr(A.eval_data, "v3_pages", lambda: frozenset())
    monkeypatch.setattr(A.build, "eval_questions", lambda: [])
    train = [{"id": "c4/skill/skills/skill_stat/0/t0", "part": "C4"}, {"id": "c1/x", "part": "C1"}]
    return tmp_path, train


def test_probe_ids_absent_from_train(probe_env):
    tmp, train = probe_env
    st = A.probe(tmp / "probe.jsonl", train, n_knowledge=20, n_skill=8)
    probe = [json.loads(x) for x in (tmp / "probe.jsonl").open()]
    assert st["rows"] == 28 and st["difficulty"] == {"D1": 5 + 8, "D2": 8, "D3": 7}
    assert not {r["id"] for r in probe} & {A.qid(r) for r in train} and all(r["split"] == "probe" for r in probe)
    A.val(tmp / "v.jsonl", {r["id"] for r in probe})
    val_ids = {json.loads(x)["id"].split("/", 1)[1] for x in (tmp / "v.jsonl").open()}
    assert len(val_ids) == 30 - 20 and not val_ids & {r["id"] for r in probe}


def test_probe_skill_ids_unused_by_train_rows(probe_env):
    tmp, train = probe_env
    A.probe(tmp / "probe.jsonl", train, n_knowledge=10, n_skill=11)
    code = [json.loads(x) for x in (tmp / "probe.jsonl").open() if '"code"' in x]
    assert len(code) == 11 and "skills/skill_stat/0" not in {r["id"] for r in code}
    assert {r["stratum"] for r in code} == {"skill_stat", "skill_legality"}
    assert all(r["calc"] == (r["stratum"] == "skill_stat") for r in code)


def test_probe_rows_load_with_eval_dataset(probe_env):
    tmp, train = probe_env
    A.probe(tmp / "probe.jsonl", train, n_knowledge=10, n_skill=4)
    assert len(A.eval_data.dataset(tmp / "probe.jsonl")) == 14

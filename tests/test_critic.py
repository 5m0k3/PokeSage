"""M5 Task 5: composer and critic. Validators are pure (they also run on seeded-fault records); the nodes use FakeLLM."""

import json
from types import SimpleNamespace

import pytest

from pokesage.agents.contract import Answer
from pokesage.agents.graph.composer import Composer, check_citations, check_clarify, check_game, check_game_dependent, \
    check_legality, check_numbers, fallback_answer, render_evidence
from pokesage.agents.graph.critic import Critic
from pokesage.agents.graph.router import GAME_DEPENDENT_ASSUMPTION
from pokesage.agents.graph.state import Critique, EvidenceItem, Plan, Route, Step
from pokesage.llm.fake import FakeLLM, reply
from pokesage.llm import guards
from pokesage.llm.guards import PolicyStop
from pokesage.tools.base import ToolResult


def ans(text="x", cits=(), value=None, kind="answer", **kw):
    return Answer(answer_type=kind, answer=text, value=value, citations=list(cits), confidence="high", **kw)


def ev(i, content, name="get_pokemon", ok=True, kind="tool", promoted=True):
    return EvidenceItem(id=f"E{i}", step_id="s1", kind=kind, name=name, args={}, content=content, ok=ok, promoted=promoted)


def route(**kw):
    d = dict(intents=["fact"], games=[], gens=[], game_dependent=False, out_of_scope=False, source="rules")
    return Route(**{**d, **kw})


def test_render_evidence_promoted_and_cut():
    out = render_evidence([ev(1, "a" * 50), ev(2, "hidden", promoted=False), ev(3, "Head\n\nbody", name="doc", kind="chunk")], 10)
    assert "[E1] tool get_pokemon" in out and "a" * 10 in out and "a" * 11 not in out
    assert "E2" not in out and "[E3] chunk doc" in out


def test_derived_number_same_item_ok():
    items = [ev(1, '{"hp": 142, "other": 102}')]
    assert check_numbers(ans("It is 40 higher.", ["E1"], value=40), items) == []


def test_derived_number_across_items_rejected():
    items = [ev(1, '{"hp": 142}'), ev(2, '{"hp": 102}')]
    assert check_numbers(ans("It is 40 higher.", ["E1", "E2"], value=40), items)


@pytest.mark.parametrize("text,content,ok", [
    ("It is 62.1 percent", "62.06", True), ("It is 2 hits", "x", True), ("Gen 4 level 50", "x", True),
    ("It is 1,000", "1000", True), ("34.2–40.4%", "34.2 and 40.4", True), ("It is 77", "78", False),
    ("5 of them", "x", False), ("It is 2", "2.0", True)])
def test_number_matching(text, content, ok):
    assert (check_numbers(ans(text, ["E1"]), [ev(1, content)]) == []) is ok


def test_marker_stripped_and_cue_gates_derivation():
    one = [ev(1, '{"Dragapult": 142, "Garchomp": 102}')]
    assert check_numbers(ans("Dragapult is 40 points faster than Garchomp [E1].", ["E1"]), one) == []
    big = [ev(1, json.dumps({f"s{i}": 100 + i * 7 for i in range(30)}))]
    assert check_numbers(ans("Its stat is 108 (E1).", ["E1"]), big)            # n+1 of 107, no cue word
    assert check_numbers(ans("Its stat is 107 [e1].", ["E1"]), big) == []


def test_numbers_without_citation_fail_but_plain_text_passes():
    assert check_numbers(ans("It is 77"), [ev(1, "77")])
    assert check_numbers(ans("No digits here"), []) == []


def test_citation_missing():
    assert check_citations(ans("x", ["E9"]), [ev(1, "a")])
    assert check_citations(ans("x", ["[e1]"]), [ev(1, "a")]) == []


def test_clarify_in_benchmark():
    assert check_clarify(ans(kind="clarify"), "benchmark") and check_clarify(ans(kind="clarify"), "chat") == []


def test_game_mismatch():
    r = route(games=["scarlet-violet"])
    assert check_game(ans(game_assumed=["Platinum"]), r)
    assert check_game(ans(game_assumed=["Scarlet"]), r) == []
    assert check_game(ans(game_assumed=["Platinum"]), route()) == []
    assert check_game(ans(game_assumed=["Generation 5", "Gen 9 NU"]), r) == []                  # unresolvable: ignored
    assert check_game(ans(game_assumed=["Platinum", "Scarlet"]), r) == []                       # one right game is enough


def test_game_dependent_needs_data_evidence():
    r = route(game_dependent=True)
    assert check_game_dependent(ans(), r, [ev(1, "a", name="search_knowledge")])
    assert check_game_dependent(ans(), r, [ev(1, "a", ok=False)])
    assert check_game_dependent(ans(), r, [ev(1, "a")]) == []
    assert check_game_dependent(ans(), route(), []) == []
    assert check_game_dependent(ans(), route(game_dependent=True, intents=["mechanic"]), []) == []
    assert check_game_dependent(ans(), route(game_dependent=True, intents=["knowledge"]), []) == []


class StubRunner:
    def __init__(self, legal):
        self.calls = []
        self.tools = {n: SimpleNamespace(run=lambda a, n=n: (self.calls.append((n, a)), ToolResult(ok=True, data={"legal": legal}))[1])
                      for n in ("can_learn", "ability_legal")}


def test_legality_flags_illegal_move_and_skips_without_game():
    r = StubRunner(False)
    out = check_legality(ans("Garchomp runs Surf and Earthquake."), ["Garchomp"], "scarlet-violet", r)
    assert any("Surf" in s or "surf" in s for s in out) and r.calls
    assert check_legality(ans("Surf"), ["Garchomp"], None, r) == []
    assert check_legality(ans("Surf"), ["Garchomp"], "scarlet-violet", StubRunner(True)) == []


def test_fallback_answer_contract():
    items = [ev(1, "Pikachu is Electric.\nmore"), ev(2, "boom", ok=False)]
    a = fallback_answer(items, route())
    assert a.answer_type == "answer" and a.confidence == "low" and "composer_fallback" in a.flags
    assert a.citations == ["E1"] and "Pikachu is Electric." in a.answer
    b = fallback_answer([ev(2, "boom", ok=False)], route())
    assert b.answer_type == "abstain" and "composer_fallback" in b.flags


def state(**kw):
    s = {"question": "What type is Pikachu?", "qid": "q1", "mode": "benchmark", "guard": {"ok": True},
         "route": route(), "evidence": [ev(1, "Pikachu: Electric")]}
    return {**s, **kw}


def good(**kw):
    return json.dumps({"answer_type": "answer", "answer": "Electric [E1]", "value": "Electric", "game_assumed": [],
                       "assumptions": [], "citations": ["E1"], "confidence": "high", "flags": [], **kw})


def test_composer_one_call_and_game_dependent_assumption():
    llm = FakeLLM([reply(good())])
    a, meta = Composer(llm).compose(state(route=route(game_dependent=True)))
    assert len(llm.calls) == 1 and GAME_DEPENDENT_ASSUMPTION in a.assumptions
    assert meta["fallback"] is False and meta["schema_first_try"] is True and meta["tokens_in"] == 10


def test_composer_retry_message_has_failed_checks_and_fallback_on_invalid():
    llm = FakeLLM([reply("not json"), reply("still not")])
    a, meta = Composer(llm).compose(state(critique=Critique(passed=False, failed=["numbers: 77 unsupported"],
                                                              failure_class="synthesis_error")))
    assert "numbers: 77 unsupported" in json.dumps(llm.calls[0]["messages"])
    assert meta["fallback"] is True and "composer_fallback" in a.flags and a.citations == ["E1"]


def test_composer_abstains_without_llm():
    llm = FakeLLM([])
    a, meta = Composer(llm).compose(state(route=route(intents=["out_of_scope"], out_of_scope=True)))
    assert a.answer_type == "abstain" and "out_of_scope" in a.flags and a.confidence == "high" and not llm.calls
    a, _ = Composer(llm).compose(state(guard={"ok": False, "reason": "empty"}))
    assert "input_rejected" in a.flags and "empty" in a.answer


def verdict(**kw):
    return reply(json.dumps({"supported": True, "unsupported_claims": [], "missing": None, **kw}))


def test_critic_pass_and_classification():
    c, flags, u = Critic(FakeLLM([verdict()])).critique(state(), ans("Electric", ["E1"]))
    assert c.passed and c.failure_class is None and flags == []
    c, _, _ = Critic(FakeLLM([verdict(supported=False, unsupported_claims=["fast"])])).critique(state(), ans("Fast", ["E1"]))
    assert c.failure_class == "synthesis_error" and c.remediation is None and "fast" in " ".join(c.failed)
    c, _, _ = Critic(FakeLLM([verdict(missing="its base speed")])).critique(state(), ans("Electric", ["E1"]))
    assert c.failure_class == "missing_evidence" and c.remediation.specialist == "data" and "base speed" in c.remediation.tool_hint


def test_critic_validator_failure_skips_llm():
    llm = FakeLLM([])
    c, _, _ = Critic(llm).critique(state(), ans("Electric", ["E7"]))
    assert c.failure_class == "synthesis_error" and not llm.calls
    c, _, _ = Critic(llm).critique(state(route=route(game_dependent=True), evidence=[]), ans("x"))
    assert c.failure_class == "missing_evidence" and c.remediation.specialist == "data"
    c, _, _ = Critic(llm).critique(state(route=route(games=["scarlet-violet"], intents=["calculation"])),
                                   ans("x", game_assumed=["Platinum"]))
    assert c.failure_class == "missing_evidence" and c.remediation.specialist == "calc"


def test_critic_llm_down_validators_only():
    c, flags, _ = Critic(FakeLLM([RuntimeError("boom")])).critique(state(), ans("Electric", ["E1"]))
    assert c.passed and flags == ["critic_llm_down"]
    c, flags, _ = Critic(FakeLLM([reply("junk"), reply("junk")])).critique(state(), ans("Electric", ["E1"]))
    assert c.passed and flags == ["critic_llm_down"]


def test_critic_propagates_policy_stop(monkeypatch, tmp_path):
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")   # the client writes it on a PolicyStop
    with pytest.raises(PolicyStop):
        Critic(FakeLLM([PolicyStop("flagged")])).critique(state(), ans("Electric", ["E1"]))


def test_critic_runs_legality_only_with_strategist_step():
    r = StubRunner(False)
    st = state(question="Garchomp set for Scarlet?", route=route(intents=["strategy"], games=["scarlet-violet"]))
    a = ans("Run Surf.", ["E1"])
    c, _, _ = Critic(FakeLLM([verdict()]), runner=r).critique(st, a)
    assert c.passed and not r.calls
    st["plan"] = Plan(steps=[Step(id="s1", specialist="strategist", goal="set")])
    c, _, _ = Critic(FakeLLM([]), runner=r).critique(st, a)
    assert c.failure_class == "synthesis_error" and r.calls


# ---- M5 final fix wave
def test_missing_evidence_after_data_only_goes_to_knowledge():
    """A2: when only data/calc steps ran, missing evidence is searched for; game-dependent stays with data."""
    data_only = state(plan=Plan(steps=[Step(id="s1", specialist="data", goal="g")]), done_steps=["s1"])
    c, _, _ = Critic(FakeLLM([verdict(missing="its habitat")])).critique(data_only, ans("Electric", ["E1"]))
    assert c.remediation.specialist == "knowledge" and "search" in c.remediation.tool_hint and "habitat" in c.remediation.tool_hint
    both = state(plan=Plan(steps=[Step(id="s1", specialist="data", goal="g"), Step(id="s2", specialist="knowledge", goal="g")]),
                 done_steps=["s1", "s2"])
    c, _, _ = Critic(FakeLLM([verdict(missing="its habitat")])).critique(both, ans("Electric", ["E1"]))
    assert c.remediation.specialist == "data"
    gd = {**data_only, "route": route(game_dependent=True), "evidence": []}
    c, _, _ = Critic(FakeLLM([])).critique(gd, ans("x"))
    assert c.remediation.specialist == "data"


def test_composer_prompt_1_1_and_machine_flags_only():
    """A3/B5: partial answers instead of abstaining, flags left to the system, derived numbers only as compared ones."""
    from pokesage import settings
    from pokesage.agents import prompts
    p = prompts.load("composer", pinned=settings.load("agents").prompts)
    assert p.version == "1.2.0" and "part" in p.body and "Leave `flags` empty" in p.body and "faster" in p.body
    assert "add, multiply" not in p.body
    llm = FakeLLM([reply(good(flags=["Note: the evidence is thin", "degraded:dense", "budget:wall_clock", "budget_hit"]))])
    a, _ = Composer(llm).compose(state())
    assert a.flags == ["degraded:dense", "budget:wall_clock", "budget_hit"]


# ---- C1: legality validator rewrite
class FnRunner:
    """Tools whose verdict is fn(args) -> data dict; records every call."""
    def __init__(self, fn):
        self.calls = []
        self.tools = {n: SimpleNamespace(run=lambda a, n=n: (self.calls.append((n, a)), ToolResult(ok=True, data=fn(a)))[1])
                      for n in ("can_learn", "ability_legal")}


def _moves(a):   # only these (pokemon, move) pairs are legal
    return {"legal": (a["pokemon"], a.get("move") or a.get("ability")) in {("Salamence", "Earthquake"), ("Graveler-Alola", "Galvanize")}}


def _flagged(text, mons, game="emerald", question="", items=(), fn=_moves):
    r = FnRunner(fn)
    return check_legality(ans(text), mons, game, r, question, items), r


def test_legality_longest_name_consumes_its_words():
    out, r = _flagged("Metagross uses Zen Headbutt and Sludge Wave.", ["Metagross"], fn=lambda a: {"legal": True})
    assert out == [] and {a["move"] for _, a in r.calls} == {"Zen Headbutt", "Sludge Wave"}
    out, r = _flagged("Metagross uses Zen Headbutt, then Headbutt.", ["Metagross"])
    assert {a["move"] for _, a in r.calls} == {"Zen Headbutt", "Headbutt"}   # a separate Headbutt still counts


def test_legality_pairs_each_move_with_its_sentence():
    q = "Shelgon or Salamence?"
    assert _flagged("Salamence has Earthquake. Shelgon waits.", ["Shelgon", "Salamence"], question=q)[0] == []
    assert _flagged("Shelgon and Salamence both get Earthquake.", ["Shelgon", "Salamence"], question=q)[0] == []
    out, _ = _flagged("Salamence has Earthquake. Shelgon runs Surf.", ["Shelgon", "Salamence"], question=q)
    assert out == ["Shelgon cannot legally have the move Surf in emerald"]
    out, _ = _flagged("Shelgon is slow. It also runs Surf.", ["Shelgon", "Salamence"], question=q)   # carries over
    assert out == ["Shelgon cannot legally have the move Surf in emerald"]
    assert _flagged("It runs Surf.", ["Shelgon", "Salamence"], question=q)[0] == []   # unknown owner: no flag


def test_legality_regional_form_not_base_species():
    for q in ("Can Graveler-Alola use Galvanize?", "Can Alolan Graveler use Galvanize?"):
        mons = ["Graveler-Alola", "Graveler"] if "-" in q else ["Graveler"]
        out, r = _flagged("It can use Galvanize.", mons, question=q)
        assert out == [] and {a["pokemon"] for _, a in r.calls} == {"Graveler-Alola"}


@pytest.mark.parametrize("q,game", [("STABmons set for Rotom-Wash?", "scarlet-violet"), ("AAA Garchomp", "scarlet-violet"),
                                    ("Balanced Hackmons Arceus", "scarlet-violet"),
                                    ("Pure Hackmons Mew", "scarlet-violet"), ("Inheritance Garchomp", "scarlet-violet"),
                                    ("Mix and Mega Garchomp", "scarlet-violet"), ("Champions VGC 2026 Charizard", "scarlet-violet"),
                                    ("Charizard in Champions", "champions")])
def test_legality_skips_custom_rule_formats(q, game):
    out, r = _flagged("Garchomp runs Surf.", ["Garchomp"], game=game, question=q, fn=lambda a: {"legal": False})
    assert out == [] and not r.calls
    assert _flagged("Garchomp runs Surf.", ["Garchomp"], game="scarlet-violet", question="VGC 2024 Garchomp", fn=lambda a: {"legal": False})[0]


def test_legality_reuses_real_run_tool_evidence():
    from dataclasses import asdict
    a = {"pokemon": "Salamence", "move": "Dragon Dance", "game": "Emerald"}
    content = json.dumps({"evidence_id": "E1", **asdict(ToolResult(ok=True, data={"legal": True}))}, default=str)
    it = EvidenceItem(id="E1", step_id="s1", kind="tool", name="can_learn", args=a, ok=True, content=content)
    out, r = _flagged("Salamence runs Dragon Dance.", ["Salamence"], items=[it], fn=lambda a: {"legal": False})
    assert out == [] and not r.calls


def test_legality_base_kept_when_prefix_is_another_species():
    seen = lambda q: {a["pokemon"] for _, a in _flagged("Porygon runs Tackle.", ["Porygon", "Porygon-Z"], game="scarlet-violet",
                                                         question=q, fn=lambda a: {"legal": True})[1].calls}
    assert seen("Porygon or Porygon-Z?") == {"Porygon"}


def test_legality_transfer_is_legal():
    out, _ = _flagged("Nihilego runs Pain Split.", ["Nihilego"], game="sword-shield",
                      fn=lambda a: {"legal": False, "legal_via_transfer": True})
    assert out == []


def test_legality_reuses_strategist_evidence():
    def item(legal, **kw):
        a = {"pokemon": "Salamence", "move": "Dragon Dance", "game": "Emerald", **kw}
        return EvidenceItem(id="E1", step_id="s1", kind="tool", name="can_learn", args=a, ok=True,
                            content=json.dumps({"legal": False, "legal_via_transfer": True} if legal == "t" else {"legal": legal}))
    no = lambda a: {"legal": False}
    for it in (item(True), item("t")):
        out, r = _flagged("Salamence runs Dragon Dance.", ["Salamence"], items=[it], fn=no)
        assert out == [] and not r.calls
    out, r = _flagged("Salamence runs Dragon Dance.", ["Salamence"], items=[item(False)], fn=no)   # never legal -> flag
    assert out and r.calls
    out, r = _flagged("Salamence runs Dragon Dance.", ["Salamence"], items=[item(True, game="Scarlet")], fn=no)   # other game
    assert out and r.calls


def test_legality_national_dex_allows_any_generation():
    def fn(a):
        return {"legal": False, "gens_where_legal": [3] if a["move"] == "Thunderbolt" else []}
    q = "What does Manectric run in Gen 9 National Dex RU?"
    assert _flagged("Manectric runs Thunderbolt.", ["Manectric"], game="scarlet-violet", question=q, fn=fn)[0] == []
    assert _flagged("Manectric runs Surf.", ["Manectric"], game="scarlet-violet", question=q, fn=fn)[0]
    assert _flagged("Manectric runs Thunderbolt.", ["Manectric"], game="scarlet-violet", question="Manectric in OU?", fn=fn)[0]


def test_legality_skips_sentence_naming_unrouted_pokemon():
    out, r = _flagged("Bisharp's sets lack Vacuum Wave, which is Mew's move.", ["Bisharp"], game="scarlet-violet")
    assert out == [] and not r.calls   # Mew unrouted, possessive: unknown owner
    out, r = _flagged("Mew's Vacuum Wave hits Bisharp.", ["Bisharp"], game="scarlet-violet", question="Does Mew's Vacuum Wave OHKO Bisharp?",
                      fn=lambda a: {"legal": a["pokemon"] == "Mew"})   # the question's "Mew's" routes Mew too
    assert out == []
    assert _flagged("Bisharp runs Surf.", ["Bisharp"], game="scarlet-violet")[0]

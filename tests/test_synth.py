"""Dataset A pipeline: allocation, stripping, checks, templates math, resumable runs (no LLM calls)."""

from __future__ import annotations

import json

import pytest

from pokesage.synth import build as build_mod
from pokesage.synth import context, manifest, templates, validate, worker


def test_allocate_exact_total_floor_cap_deterministic():
    w = [1, 4, 9, 16, 100, 0.5]
    out = manifest.allocate(w, 20, floor=2, cap=6)
    assert sum(out) == 20 and min(out) >= 2 and max(out) <= 6
    assert out == manifest.allocate(w, 20, floor=2, cap=6)
    assert out[4] >= out[0]  # heavier document, more samples
    # more documents than samples: the floor can't hold, the lightest get nothing
    many = manifest.allocate([1.0] * 10 + [5.0], 6, floor=1, cap=3)
    assert sum(many) == 6 and many[-1] >= 1


def test_fit_moves_mix_towards_targets():
    cfg = context.config()
    n = {"strategy": 3000, "item": 1500, "pokemon": 4000}
    share = lambda cells: sum(w for _, t, w in cells if t.startswith("L4")) / sum(w for *_, w in cells)  # noqa: E731
    plain = {dt: manifest._cells(dt, cfg) for dt in n}
    fitted = manifest.fit(cfg, n)
    assert share(fitted["strategy"]) > share(plain["strategy"])  # L4 is pushed where it is allowed


def test_slots_twins_and_traps():
    cfg = context.config()
    cells = [("P4_cross_gen_historian", "L3_temporal_or_trap", 1.0), ("P5_skeptic_trickster", "L3_temporal_or_trap", 1.0)]
    s = manifest.slots("doc.md#0", cells, 9, True, cfg)
    assert sum(2 if x["twin"] else 1 for x in s) == 9
    assert all(x["premise"] in ("true", "false") for x in s if x["persona"].startswith("P5"))
    assert s == manifest.slots("doc.md#0", cells, 9, True, cfg)


@pytest.mark.needs_data("data/merged/structured/pokemon/pokemon_by_gen.csv")
def test_strip_drops_smogon_and_holdout():
    body = ("## At a glance\n- **Forms:** Clefable, Mega Clefable\n- **Types:** Fairy\n\n"
            "## Biology\nIt is pink. In Pokémon Legends: Z-A, it dances. It likes the moon.\n\n"
            "### Pokémon Legends: Z-A\nZ-A only text.\n\n#### deeper\nstill Z-A.\n\n### Gen 4\nkept.\n\n"
            "## Competitive strategy (Smogon, Gen 9)\nSet details.\n")
    out = context.strip(body)
    assert "Smogon" not in out and "Set details" not in out
    assert "Z-A" not in out and "still Z-A" not in out and "Mega Clefable" not in out
    assert "It is pink." in out and "It likes the moon." in out and "kept." in out and "Fairy" in out


def test_chunks_lead_with_at_a_glance():
    body = "## At a glance\nstats 1/2/3\n\n" + "\n\n".join(f"## S{i}\n" + "word " * 2000 for i in range(4))
    parts = context.chunks(body, max_tokens=3000)
    assert len(parts) > 1 and all(p.startswith("## At a glance\nstats 1/2/3") for p in parts)


def _sample(**kw):
    s = {"question": "What level does Bulbasaur evolve at in Pokémon Red?", "reasoning": "", "answer":
         "Bulbasaur evolves into Ivysaur at level 16.", "complexity": "L1_atomic", "persona": "P1_casual_playthrough",
         "premise": None, "twin": False, "evidence": "", "used_alias": ""}
    return {**s, **kw}


def test_problems_rules():
    src = "Bulbasaur evolves into Ivysaur at level 16. Shedinja always has 1 HP."
    assert validate.problems(_sample(), src) == []
    assert any("numbers" in p for p in validate.problems(_sample(answer="It evolves at level 18."), src))
    assert any("held-out" in p for p in validate.problems(_sample(answer="In Legends: Z-A it is level 16."), src))
    assert any("source" in p for p in validate.problems(_sample(answer="According to the text, level 16."), src))
    assert validate.problems(_sample(reasoning="think"), src) == []  # L1 reasoning is repaired in check(), not failed
    assert any("needs reasoning" in p for p in validate.problems(_sample(complexity="L3_temporal_or_trap"), src))
    trap = _sample(complexity="L3_temporal_or_trap", persona="P5_skeptic_trickster", premise="true",
                   reasoning="Shedinja: fixed 1 HP.", answer="Yes, Shedinja always has 1 HP.")
    assert any("evidence" in p for p in validate.problems({**trap, "evidence": "Shedinja has 999 HP."}, src))
    assert validate.problems({**trap, "evidence": "Shedinja always has 1 HP."}, src) == []


def test_matchup_multipliers():
    chart = {("Ground", "Fire"): 2, ("Ground", "Rock"): 2, ("Water", "Fire"): 2, ("Water", "Rock"): 2,
             ("Fire", "Fire"): 0.5, ("Fire", "Rock"): 0.5, ("Normal", "Ghost"): 0}
    m = templates.multipliers(chart, ["Ground", "Water", "Fire", "Normal"], ["Rock", "Fire"])
    assert m == {"Ground": 4, "Water": 4, "Fire": 0.25, "Normal": 1}
    assert templates.ranges([(1, "a"), (2, "a"), (3, "b"), (5, "b")]) == [([1, 2], "a"), ([3], "b"), ([5], "b")]


def test_runner_resumes_and_stops_on_limit(tmp_path):
    (tmp_path / "batches").mkdir()
    job = {"job_id": "d.md#0", "bucket": "b", "doc": "d.md", "doc_type": "pokemon", "title": "D", "games": ["all"],
           "gens": ["all"], "aliases": [], "source": "src",
           "slots": [{"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
                      "twin": False, "premise": None}]}
    for i in range(3):
        b = manifest.make_batch("b", "haiku", [{**job, "job_id": f"d.md#{i}"}], 1)
        (tmp_path / "batches" / f"{b['batch_id']}.json").write_text(json.dumps(b))
    calls, limited = [], []

    def fake(batch, effort, timeout):
        calls.append(batch["batch_id"])
        if len(calls) == 2 and not limited:
            limited.append(1)
            raise worker.LimitReached("usage limit reached, resets 5pm")
        j = batch["jobs"][0]
        smp = {k: "" for k in worker.SAMPLE_FIELDS} | {"job_id": j["job_id"], "slot": 1, "twin_part": 0,
                                                       "games": [], "gens": [], "skip": False, "question": "q?",
                                                       "answer": "a"}
        return {"structured_output": {"samples": [smp]}, "usage": {}, "total_cost_usd": 0.001}

    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=fake)
    assert r.run("generate") == 1 and r.stop.is_set() and "resets" in r.limit_message
    r2 = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=fake)
    calls.clear()
    assert r2.run("generate") == 2  # the finished batch is skipped, the other two run
    assert len(list((tmp_path / "raw").glob("*.jsonl"))) == 3
    assert not list((tmp_path / "raw").glob("*.tmp"))
    assert validate.check(tmp_path) == 3


def test_curriculum_order_and_replay():
    import random as _r

    from pokesage.synth import build
    tiers = ["L1_atomic"] * 300 + ["L2_multi_attribute"] * 350 + ["L3_temporal_or_trap"] * 200 + ["L4_strategic_cot"] * 150
    train = [{"id": i, "complexity": t, "bucket": "ab"[i % 2]} for i, t in enumerate(tiers)]
    out = build.curriculum(train, _r.Random(1))
    e1 = [s for s in out if s["epoch"] == 1]
    e2 = [s for s in out if s["epoch"] == 2]
    assert sorted(s["id"] for s in e2) == list(range(1000))  # epoch 2: every sample once
    assert [s["stage"] for s in e1] == sorted(s["stage"] for s in e1)  # stages in order
    s1 = [s["complexity"][:2] for s in e1 if s["stage"] == 1]
    assert s1.count("L1") == 300 and s1.count("L2") == 70 and "L3" not in s1
    s3 = [s["complexity"][:2] for s in e1 if s["stage"] == 3]
    assert 0.12 < (s3.count("L1") + s3.count("L2")) / len(s3) < 0.18  # ~15% replay
    assert {s["id"] for s in e1} == set(range(1000))  # epoch 1 covers everything too


def _gen_batch(tmp_path, slot):
    (tmp_path / "batches").mkdir(exist_ok=True)
    job = {"job_id": "d.md#0", "bucket": "b", "doc": "d.md", "doc_type": "pokemon", "title": "D", "games": ["all"],
           "gens": ["all"], "aliases": [], "source": "src", "slots": [slot]}
    b = manifest.make_batch("b", "haiku", [job], 1)
    (tmp_path / "batches" / f"{b['batch_id']}.json").write_text(json.dumps(b))
    return b


def _flagging(calls):
    def call(batch, effort, timeout):
        calls.append(batch["model"])
        raise worker.PolicyStop("moderation refusal (finish=content_filter): full provider text here")
    return call


def test_policy_stop_halts_run_and_blocks_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    slot = {"slot": 1, "persona": "P2_competitive_theorycrafter", "complexity": "L4_strategic_cot",
            "use_alias": False, "twin": False, "premise": None}
    b = _gen_batch(tmp_path, slot)
    calls = []
    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=_flagging(calls))
    assert r.run("generate") == 0 and r.stop.is_set()
    assert calls == ["haiku"]  # one call: no retry, no other model
    text = worker.STOP_FILE.read_text(encoding="utf-8")
    assert "full provider text here" in text and b["batch_id"] in text and "<job" in text  # full details
    assert not (tmp_path / "raw").exists() and not (tmp_path / "errors").exists()  # nothing recorded as done
    r2 = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=_flagging(calls))
    assert r2.run("generate") == 0 and calls == ["haiku"]  # refuses to start while the file exists
    assert "POLICY_STOP" in r2.limit_message


def test_budget_cap_refuses_before_calling(tmp_path):
    slot = {"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
            "twin": False, "premise": None}
    _gen_batch(tmp_path, slot)
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"cost_usd": 0.5}) + "\n")
    calls = []
    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=_flagging(calls), budget_usd=0.4)
    assert r.run("generate") == 0 and calls == [] and "budget" in r.limit_message


def test_truncated_batch_splits_in_two(tmp_path):
    slots = [{"slot": i, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
              "twin": False, "premise": None} for i in (1, 2, 3)]
    (tmp_path / "batches").mkdir()
    job = {"job_id": "d.md#0", "bucket": "b", "doc": "d.md", "doc_type": "pokemon", "title": "D", "games": [],
           "gens": [], "aliases": [], "source": "src", "slots": slots}
    b = manifest.make_batch("b", "deepseek", [job], 1)
    (tmp_path / "batches" / f"{b['batch_id']}.json").write_text(json.dumps(b))

    def cut_off(batch, effort, timeout):
        err = RuntimeError("no JSON in reply (finish=length)")
        err.transient, err.truncated = False, True
        raise err

    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=cut_off)
    r.run("generate")
    stems = sorted(p.stem for p in r.pending("generate"))
    assert stems == [b["batch_id"] + "a", b["batch_id"] + "b"]  # the original is no longer pending
    halves = [json.loads((tmp_path / "batches" / f"{s}.json").read_text()) for s in stems]
    assert sorted(s["slot"] for h in halves for s in h["jobs"][0]["slots"]) == [1, 2, 3]


def test_banned_ids_never_called(monkeypatch):
    monkeypatch.setattr(worker, "or_models", lambda: {"x": {"id": "anthropic/claude-haiku-5.5"}})
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: pytest.fail("must not call"))
    with pytest.raises(RuntimeError, match="banned"):
        worker.call_openrouter(_or_batch("x"), "low", 10)


def test_source_talk_and_name_grounding():
    assert validate.META.search("The source lists three moves.")
    assert validate.META.search("Confirmed in the source note.")
    assert validate.META.search("Source: Route 112 first.") and validate.META.search("Sequence from source: x")
    assert not validate.META.search("Leftovers is a source of recovery.")
    for t in ("matchups noted in the writeup", "it also notes that Adamant", "The move bullets call out KOs",
              "Flannery's fight description explicitly states it", "The analysis calls it terrible",
              "**Evidence:** a pasted quote", "The Offensive section notes that", "The text explicitly lists it",
              "the Iron Island entry lists Lucario at Lv. 34", "Lucario is listed at Lv. 34",
              "the roster explicitly lists four sets", "Iron Island entries specify prize none",
              "Ruby's encounter table lists Solrock", "The trainer lists show different prize values",
              "Premise check: Source states: it reverts", "Source trivia: highest SpA",
              "The drop is listed under Generation VI", "Premise is true. Confirm it and state that",
              "the text explicitly advises using Disable", "The game data specifies that",
              "its listed ability is Justified", "Two other sets in that same list", "The D/P list still includes",
              "listed without a hidden marker", "flagged as available earlier",
              "Platinum's Iron Island battle lists Lucario", "This is stated for her characterization",
              "Venusaur is on the list with", "the Platinum data lists three Pichu",
              "Staraptor's listed typing", "The stat line is listed once", "The trivia line puts it tied",
              "The Badge requirement listed is",
              "Only Morgrem and Grimmsnarl are named as capable of learning", "Trivia: 307 is the lowest",
              "Gen 4–7 lists Staravia at", "Gen 3 through Gen 9 list Crawdaunt", "all list it as not available",
              "The stats block states", "The biology notes go further", "Altered Forme's immunity list stops",
              "Its Gen 9 matchup list gives", "outside that Sun and Moon listing", "The catch rate given elsewhere",
              "Her only listed relative is", "Dahlia's region line gives Sinnoh", "listed for both Easy Mode",
              "ORAS are the stated exception", "the 60 Trainers the reward text names",
              "The riders listed are Zackary", "One listed member of the class is",
              "no listed base power", "Gen 5: no hazard change listed", "own listed category is Physical",
              "Its battle properties state it", "Sticky Web is named as one of them", "evasion is not mentioned",
              "The question asks about Ruby.", "Route 102's encounter table sets Seedot", "the species notes call Seedot",
              "Route 118's Old Rod rows list Magikarp", "the split is given as Caterpie", "The section list puts",
              "the wording doesn't make it the only seller",
              "HeartGold lists Ekans", "Both versions list the same clerk", "Sun lists Alolan Vulpix", "listed at Lv. 40",
              "three listed teams", "in his list", "For the two with data here", "FireRed/LeafGreen sit in the GBA row",
              "Check the Fire/Fighting claim"):
        assert validate.META.search(t), t
    assert not validate.META.search("Stealth Rock notes nothing; Garchomp says hi")
    assert not validate.META.search("Riley's team lists no items? Lucario holds a Sitrus Berry.")  # 'team' isn't a source word
    assert not validate.META.search("Crystal's entry and Shield's entry both state it")  # Pokédex entries are game text
    assert not validate.META.search("the cursor moves one entry up the scroll list")
    assert not validate.META.search("all lists of Legendary Pokémon include it")
    assert not validate.META.search("The wording is fixed in HeartGold and SoulSilver.")
    assert not validate.META.search("Its other properties make it strong; it was named after a myth.")  # "all lists of" is plain English
    assert context.holdout().search("present in Gen 6 (and Legends ZA)")
    assert not context.holdout().search("Legendary Zapdos")
    assert not validate.META.search("up moves one entry up the scroll list")
    assert validate.names_game("where's surf in ruby?", ["ruby-sapphire"], ["3"])
    assert validate.names_game("in gen 3 where is surf", ["ruby-sapphire"], ["3"])
    assert not validate.names_game("where is surf?", ["ruby-sapphire"], ["3"])
    src = "Garchomp learns Earthquake and Swords Dance. Its ability is Rough Skin."
    assert validate.ungrounded_names("Garchomp runs Swords Dance with Earthquake.", src) == []
    assert validate.ungrounded_names("Pair Garchomp with Rotom to cover Ice Beam.", src) == ["Ice Beam", "Rotom"]
    assert validate.ungrounded_names("Rest assured, it works.\n- Protect first", src) == []  # sentence starts


def test_build_keeps_only_cleared_models(tmp_path, monkeypatch):
    monkeypatch.setattr(build_mod, "eval_questions", lambda: [])
    ok = templates.sample("Bulbasaur", "types", "What type is Bulbasaur?", "Grass/Poison.", "all")
    rows = [ok, {**ok, "id": "c", "question": "q2?", "model": "haiku"},
            {**ok, "id": "g", "question": "q3?", "model": "unlisted-model"}]
    (tmp_path / "templates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = build_mod.build(tmp_path)
    assert stats["by_model"] == {"template": 1}
    assert set(stats["dropped"]) == {"model not cleared for training: haiku",
                                     "model not cleared for training: unlisted-model"}


def test_check_repairs_l1_reasoning(tmp_path):
    (tmp_path / "raw").mkdir(parents=True)
    slot = {"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
            "twin": False, "premise": None}
    b = _gen_batch(tmp_path, slot)
    row = {"id": "d.md#0/1.0@1", "slot_key": "d.md#0/1", "job_id": "d.md#0", "batch_id": b["batch_id"],
           "model": "haiku", "attempt": 1,
           "bucket": "b", "doc": "d.md", "doc_type": "pokemon", "title": "D", "persona": slot["persona"],
           "complexity": "L1_atomic", "premise": None, "twin": False, "twin_part": 0, "question": "Where is Pallet Town?",
           "reasoning": "it is in Kanto", "answer": "Pallet Town is in Kanto.", "games": ["all"], "gens": ["all"],
           "used_alias": "", "evidence": "", "skip": False, "skip_reason": ""}
    (tmp_path / "raw" / f"{b['batch_id']}.jsonl").write_text(json.dumps(row) + "\n")
    assert validate.check(tmp_path) == 1
    out = [json.loads(line) for line in (tmp_path / "checked" / f"{b['batch_id']}.jsonl").open()][0]
    assert out["reasoning"] == "" and out["problems"] == [] and "repaired" in out  # L1 think block dropped, not failed


# --- OpenRouter backend, blinded judging, the model-comparison pilot ---




class _Resp:
    def __init__(self, status, data=None, text=""):
        self.status_code, self._data, self.text = status, data, text or ("" if data is None else json.dumps(data))

    def json(self):
        return self._data


def _or_batch(model="deepseek", kind="generate"):
    job = {"job_id": "d.md#0", "bucket": "b", "doc": "d.md", "doc_type": "pokemon", "title": "D", "games": [],
           "gens": [], "aliases": [], "source": "src", "slots": []}
    return {"batch_id": f"x-{model}-0", "kind": kind, "model": model, "attempt": 1, "jobs": [job]}


def test_openrouter_payload_modes():
    p = worker.or_payload(_or_batch(), "low", {"id": "x/y", "structured": True})
    assert p["response_format"]["type"] == "json_schema" and p["reasoning"] == {"effort": "low"}
    p = worker.or_payload(_or_batch("gemma"), "low", {"id": "x/y", "structured": False, "reasoning": False})
    assert p["response_format"]["type"] == "json_object" and "reasoning" not in p
    assert "Output schema" in p["messages"][0]["content"]  # the schema rides in the prompt instead


def test_openrouter_success_parse_and_costs(monkeypatch):
    monkeypatch.setenv("openrouter_key", "k")
    data = {"choices": [{"message": {"content": "```json\n{\"samples\": []}\n```"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                      "completion_tokens_details": {"reasoning_tokens": 3}, "cost": 0.012}}
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(200, data))
    out = worker.call_openrouter(_or_batch(), "low", 10)
    assert out["structured_output"] == {"samples": []} and out["total_cost_usd"] == 0.012
    assert out["usage"]["thinking"] == 3 and out["usage"]["output_tokens"] == 5

    assert out["usage"]["thinking"] == 3 and out["usage"]["output_tokens"] == 5


def test_openrouter_error_mapping(monkeypatch):
    monkeypatch.setenv("openrouter_key", "k")
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(429, text="rate limited"))
    with pytest.raises(RuntimeError) as e:
        worker.call_openrouter(_or_batch(), "low", 10)
    assert e.value.transient and e.value.status == 429
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(402, text="insufficient credits"))
    with pytest.raises(worker.LimitReached):
        worker.call_openrouter(_or_batch(), "low", 10)
    # an in-flight reservation clash is NOT an empty account: back off and retry
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(
        402, text='{"error":{"code":402,"metadata":{"reason":"in_flight_budget_exhausted"}}}'))
    with pytest.raises(RuntimeError) as e:
        worker.call_openrouter(_or_batch(), "low", 10)
    assert e.value.transient and not isinstance(e.value, worker.LimitReached)
    # every refusal or moderation signal is a PolicyStop, never a retry
    data = {"choices": [{"message": {"content": "{}", "refusal": "no"}, "finish_reason": "stop"}], "usage": {}}
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(200, data))
    with pytest.raises(worker.PolicyStop):
        worker.call_openrouter(_or_batch(), "low", 10)
    for status, text in ((403, "forbidden"), (400, "flagged by moderation")):
        monkeypatch.setattr(worker.requests, "post", lambda *a, s=status, t=text, **k: _Resp(s, text=t))
        with pytest.raises(worker.PolicyStop):
            worker.call_openrouter(_or_batch(), "low", 10)
    data = {"choices": [{"message": {"content": "I can't help with that."}, "finish_reason": "stop"}], "usage": {}}
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(200, data))
    with pytest.raises(worker.PolicyStop):
        worker.call_openrouter(_or_batch(), "low", 10)
    data = {"choices": [{"message": {"content": "not json at all"}, "finish_reason": "stop"}], "usage": {}}
    monkeypatch.setattr(worker.requests, "post", lambda *a, **k: _Resp(200, data))
    with pytest.raises(RuntimeError) as e:
        worker.call_openrouter(_or_batch(), "low", 10)
    assert not e.value.transient  # a model that cannot emit JSON fails the batch; it is not retried forever
    with pytest.raises(RuntimeError, match="not in configs"):
        worker.call_openrouter(_or_batch("nope"), "low", 10)


def test_model_filter_is_exact(tmp_path):
    (tmp_path / "batches").mkdir()
    for stem in ("pokemon-glm-aaaaaaaaaa", "pokemon-glm-flash-bbbbbbbbbb", "retry-move-glm-cccccccccc",
                 "pokemon-haiku-dddddddddd"):
        (tmp_path / "batches" / f"{stem}.json").write_text("{}")
    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=1)
    pick = lambda m: sorted(p.stem for p in r.pending("generate", model=m))  # noqa: E731
    assert pick("glm") == ["pokemon-glm-aaaaaaaaaa", "retry-move-glm-cccccccccc"]  # not glm-flash
    assert pick("glm-flash") == ["pokemon-glm-flash-bbbbbbbbbb"]
    assert len(pick(None)) == 4


def test_plan_judging_blinds_ids_and_runs_each_judge(tmp_path):
    slot = {"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
            "twin": False, "premise": None}
    b = _gen_batch(tmp_path, slot)
    base = {"slot_key": "d.md#0/1", "batch_id": b["batch_id"], "attempt": 1, "bucket": "b", "doc": "d.md",
            "doc_type": "pokemon", "title": "D", "persona": slot["persona"], "complexity": "L1_atomic",
            "premise": None, "twin": False, "twin_part": 0, "question": "q?", "reasoning": "", "answer": "a",
            "games": ["all"], "gens": ["all"], "used_alias": "", "evidence": "", "skip": False,
            "skip_reason": "", "problems": [], "job_id": "d.md#0", "missing": False}
    (tmp_path / "checked").mkdir()
    rows = [{**base, "id": "d.md#0/1.0@haiku.1", "model": "haiku"},
            {**base, "id": "d.md#0/1.0@glm.1", "model": "glm"}]
    (tmp_path / "checked" / f"{b['batch_id']}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert validate.plan_judging(tmp_path, ["opus", "haiku-or"], 10000, 40) == 2  # one batch per judge
    verdicts = {}
    for p in (tmp_path / "judge_batches").glob("*.json"):
        jb = json.loads(p.read_text(encoding="utf-8"))
        assert "d.md#0/1.0@" not in worker.render(jb)  # real (model-carrying) ids never reach the judge
        assert jb["id_map"][jb["jobs"][0]["samples"][0]["id"]].startswith("d.md#0/1.0@")
        out = {"structured_output": {"verdicts": [{"id": s["id"], "verdict": "pass", "reason": ""}
                                                  for j in jb["jobs"] for s in j["samples"]]}}
        for r in worker.records(jb, out):  # blind ids swap back; the verdict row remembers its judge
            verdicts[(r["id"], r["judge"])] = r
    assert {j for _, j in verdicts} == {"opus", "haiku-or"}
    # both samples of the slot get their own verdict from each judge: one cannot answer for the other
    assert {i for i, _ in verdicts} == {"d.md#0/1.0@haiku.1", "d.md#0/1.0@glm.1"}
    (tmp_path / "judged").mkdir()
    with (tmp_path / "judged" / "j.jsonl").open("w", encoding="utf-8") as f:  # only the SHADOW judge's rows
        f.writelines(json.dumps(v) + "\n" for (_, j), v in verdicts.items() if j == "haiku-or")
    assert all(validate.slot_states(tmp_path, judge="opus")["d.md#0/1", m]["state"] == "pending"
               for m in ("haiku", "glm"))  # the shadow judge's verdicts are kept out of the states
    assert validate.slot_states(tmp_path)["d.md#0/1", "haiku"]["state"] == "pass"  # judge=None: all count
    (tmp_path / "judged" / "j.jsonl").unlink()  # no verdicts at all
    assert validate.slot_states(tmp_path)["d.md#0/1", "glm"]["state"] == "pending"
    assert validate.slot_states(tmp_path, code_only=True)["d.md#0/1", "glm"]["state"] == "pass"  # no LLM judge
    (tmp_path / "judged" / "s.jsonl").write_text(json.dumps(  # a spot-check fail still fails it
        {"id": "d.md#0/1.0@glm.1", "verdict": "fail", "reason": "x", "judge": "session"}) + "\n")
    assert validate.slot_states(tmp_path, code_only=True)["d.md#0/1", "glm"]["state"] == "fail"


def test_pilot_slice_deterministic_balanced():
    cfg = context.config()
    jobs = []
    k = 0
    for bucket in cfg["buckets"]:
        for tier in ("L1_atomic", "L2_multi_attribute", "L3_temporal_or_trap", "L4_strategic_cot"):
            for _ in range(5):  # five jobs per tier per bucket, two slots each: plenty to choose from
                jobs.append({"job_id": f"j{k}", "bucket": bucket, "doc": f"d{k}.md", "doc_type": "pokemon",
                             "title": "D", "games": [], "gens": [], "aliases": [], "source": "s",
                             "slots": [{"slot": 1, "persona": "P1_casual_playthrough", "complexity": tier,
                                        "use_alias": False, "twin": False, "premise": None}] * 2})
                k += 1
    a, b = manifest.pilot_slice(cfg, jobs), manifest.pilot_slice(cfg, jobs)
    assert a == b  # deterministic: re-running `manifest` gives every model the same slots
    by_bucket, by_tier = {}, {}
    for j in a:
        n = sum(2 if s["twin"] else 1 for s in j["slots"])
        by_bucket[j["bucket"]] = by_bucket.get(j["bucket"], 0) + n
        for s in j["slots"]:
            by_tier[s["complexity"][:2]] = by_tier.get(s["complexity"][:2], 0) + (2 if s["twin"] else 1)
    assert min(by_bucket.values()) >= cfg["pilot_models"]["floor"]  # every bucket covered
    assert 80 <= sum(by_tier.values()) <= 130                       # ~100 samples, whole jobs only
    assert all(by_tier.get(t, 0) >= 8 for t in ("L1", "L2", "L3", "L4"))  # no tier left empty

def test_held_out_only_documents_skipped():
    cfg = context.config()
    assert manifest.held_out_only(["legends-za"], cfg) and manifest.held_out_only(["legends-za", "champions"], cfg)
    assert not manifest.held_out_only(["legends-za", "x-y"], cfg)  # shared pages keep their non-Z-A parts
    assert not manifest.held_out_only([], cfg) and not manifest.held_out_only(None, cfg)


def test_l4_facts_block_is_per_generation_and_small():
    from pokesage.synth import facts
    g3 = facts.block("Flannery's Camerupt uses Overheat. Camerupt again.", ["3"])
    assert "Camerupt: Fire/Ground" in g3 and "4× from Water" in g3
    assert "Fairy" not in g3  # no Fairy type before Gen 6 (the table lists it anyway)
    assert "140 power" in g3  # Overheat was 140 until Gen 6
    assert "130 power" in facts.block("Overheat", ["6"])
    assert "Water/Fairy" in facts.block("Marill", ["6"]) and "Water/Fairy" not in facts.block("Marill", ["5"])
    assert facts.block("A cave with nothing named.", ["3"]) == ""
    many = " ".join(["Bulbasaur Ivysaur Venusaur Charmander Charmeleon Charizard Squirtle Wartortle Blastoise "
                     "Caterpie Metapod Butterfree Weedle Kakuna Beedrill"] * 2)
    assert sum(1 for line in facts.block(many, ["4"]).splitlines() if ": " in line and "(" not in line.split(":")[0]) \
        <= facts.MAX_POKEMON


def test_matchup_templates_respect_generation_types():
    chart = templates.charts()[3]
    assert not any("Fairy" in k for k in chart) and ("Dark", "Ghost") in chart
    assert not any("Steel" in k or "Dark" in k for k in templates.charts()[1])


def test_render_carries_facts_and_checks_use_them():
    b = _or_batch()
    b["jobs"][0]["facts"] = "Game data for Generation 3:\n- Camerupt: Fire/Ground"
    assert "<facts>" in worker.render(b)
    assert validate.grounding(b["jobs"][0]).endswith("Camerupt: Fire/Ground")


def test_l4_thin_answer_and_part_marker():
    base = {"question": "how do i beat x in ruby?", "reasoning": "r", "complexity": "L4_strategic_cot",
            "persona": "P1_casual_playthrough"}
    assert "L4 answer too thin" in validate.problems({**base, "answer": "Use Disable on turn 1."}, "src")
    assert "L4 answer too thin" not in validate.problems({**base, "answer": " ".join(["word"] * 30)}, "src")
    b = _or_batch()
    b["jobs"][0]["slots"], b["jobs"][0]["part"] = [], "2/4"
    assert "<part>2/4</part>" in worker.render(b)
    b["jobs"][0]["part"] = "1/1"
    assert "<part>" not in worker.render(b)  # a whole page needs no marker


def test_facts_split_by_type_chart_era():
    from pokesage.synth import facts
    assert facts.eras(["4", "5", "6", "8"]) == [[4], [5], [6, 8]] and facts.eras(None) == [[9]]
    assert "hidden" not in next(line for line in facts.block("Leafeon", ["4", "8"]).splitlines() if "(Gen 4)" in line)
    b = facts.block("Virizion lives in Pinwheel Forest.", ["5", "6", "8"])
    assert "(Gen 5)" in b and "(Gen 6–8)" in b  # Fairy weakness only from Gen 6
    gen5 = next(line for line in b.splitlines() if line.startswith("- (Gen 5) Virizion"))
    assert "Fairy" not in gen5 and "Fairy" in next(line for line in b.splitlines() if "(Gen 6–8) Virizion" in line)
    assert facts.block("Snorlax", ["5", "8"]).count("Snorlax:") == 1  # identical in both eras: printed once


def test_commandcode_routing_payload_and_computed_cost(monkeypatch):
    from datetime import datetime, timezone
    monkeypatch.delenv("CMD_API_KEY", raising=False)  # it wins over commandcode_key; set on the box (and leaked in the old failure)
    monkeypatch.setenv("commandcode_key", "cc-key")
    seen = {}

    def post(url, json=None, timeout=None, headers=None):
        seen.update(url=url, payload=json, auth=headers["Authorization"])
        return _Resp(200, {"choices": [{"message": {"content": '{"samples": []}'}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000,
                                     "prompt_tokens_details": {"cached_tokens": 500_000}}})
    monkeypatch.setattr(worker.requests, "post", post)
    monkeypatch.setattr(worker, "is_peak", lambda prov, when: False)
    out = worker.call_openrouter(_or_batch("deepseek-cc"), "low", 10)
    assert seen["url"].startswith("https://api.commandcode.ai/") and seen["auth"] == "Bearer cc-key"
    assert "usage" not in seen["payload"] and "reasoning" not in seen["payload"]  # OpenRouter-only fields
    # 0.5M uncached x 0.15 + 0.5M cached x 0.003 + 1M out x 0.60, per million
    assert abs(out["total_cost_usd"] - (0.075 + 0.0015 + 0.60)) < 1e-9
    reg = worker.or_models()["deepseek-cc"]
    u = {"prompt_tokens": 1_000_000, "completion_tokens": 0}
    monkeypatch.undo()
    peak = datetime(2026, 11, 9, 7, tzinfo=timezone.utc)   # Monday 07:00 UTC
    calm = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
    weekend = datetime(2026, 11, 8, 7, tzinfo=timezone.utc)
    assert worker.price(u, reg, peak) == 2 * worker.price(u, reg, calm) == 2 * worker.price(u, reg, weekend)


def test_plan_limit_429_stops_cleanly():
    assert isinstance(worker._or_fail(429, '{"error":{"message":"weekly usage limit reached"}}'), worker.LimitReached)
    err = worker._or_fail(429, "rate limited by upstream, retry")
    assert not isinstance(err, worker.LimitReached) and err.transient


def test_window_guards_and_offpeak(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    history = [(now - timedelta(hours=1), "commandcode", 15.9),   # inside 5h: $15.9 of the $16 guard
               (now - timedelta(hours=1), "openrouter", 100.0)]   # another provider: ignored
    monkeypatch.setattr(worker, "account_spend", lambda: list(history))
    monkeypatch.setattr(worker, "is_peak", lambda prov, when: False)
    r = worker.Runner(tmp_path, 1, "low", 1)
    r.dearest["deepseek-cc"] = 0.2
    assert r.reserve("deepseek-cc") is None and "5h window" in r.limit_message
    history[:] = [(now - timedelta(days=2), "commandcode", 39.95)]   # out of 5h, inside the week
    r = worker.Runner(tmp_path, 1, "low", 1)
    r.dearest["deepseek-cc"] = 0.1
    assert r.reserve("deepseek-cc") is None and "week window" in r.limit_message
    history[:] = []
    assert worker.Runner(tmp_path, 1, "low", 1).reserve("deepseek-cc") == 0.0
    monkeypatch.setattr(worker, "is_peak", lambda prov, when: True)
    monkeypatch.setattr(worker, "provider_cfg", lambda name: {"peak_utc": [[0, 24]]})
    r = worker.Runner(tmp_path, 1, "low", 1, offpeak_only=True)
    assert r.reserve("deepseek-cc") is None and "peak hours" in r.limit_message


def test_waves_plan(tmp_path):
    from pokesage.synth.__main__ import waves
    (tmp_path / "batches").mkdir()
    slot = {"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "twin": False}
    for stem, n in (("pokemon-deepseek-cc-aaaaaaaaaa", 3), ("pokemon-deepseek-cc-bbbbbbbbbb", 1),
                    ("trick-deepseek-cc-cccccccccc", 2)):
        (tmp_path / "batches" / f"{stem}.json").write_text(json.dumps({"jobs": [{"slots": [slot] * n}]}))
    out = waves(tmp_path, 4)
    assert "| pokemon | 2 | 4 |" in out and "| trick | 1 | 2 |" in out and "| **all** | 3 | 6 |" in out


def test_wave_blind_whole_pages_resumable_and_skips_judged(tmp_path, monkeypatch):
    from pokesage.synth import __main__ as cli
    rows = [{"id": f"{j}-{k}", "job_id": j, "bucket": "pokemon"} for j in "abcd" for k in range(3)]
    rows.append({"id": "x-0", "job_id": "x", "bucket": "trainer"})
    states = {(r["id"], "m"): {"state": "pass", "rows": [r]} for r in rows}
    monkeypatch.setattr(validate, "slot_states", lambda root, code_only=True: states)
    (tmp_path / "reviews").mkdir()
    (tmp_path / "reviews" / "blind-old.map.json").write_text(json.dumps({"s1": "a-0"}))
    p = cli.wave_blind(tmp_path, "pokemon", 4, "w0-pokemon")
    ids = list(json.loads(p.read_text()).values())
    assert "a-0" not in ids and "x-0" not in ids                      # judged before / other bucket
    assert len(ids) >= 4 and {i[0] for i in ids} <= set("abcd")       # whole pages until >= 4 samples
    assert len({i[0] for i in ids}) == 2
    p.write_text(json.dumps({"s1": "keep"}))
    assert json.loads(cli.wave_blind(tmp_path, "pokemon", 4, "w0-pokemon").read_text()) == {"s1": "keep"}  # resumes


def test_malformed_output_is_a_failed_call_not_a_crash(tmp_path):
    slot = {"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
            "twin": False, "premise": None}
    b = _gen_batch(tmp_path, slot)
    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=10,
                      call=lambda batch, e, t: {"structured_output": {}, "usage": {}, "total_cost_usd": 0.001})
    assert r.run("generate") == 0                                   # no crash, nothing counted as done
    assert not (tmp_path / "raw" / f"{b['batch_id']}.jsonl").exists()
    assert r.fails(b["batch_id"]) == 1                              # retried next pass, up to MAX_FAILS
    assert (tmp_path / "ledger.jsonl").exists()                     # the spend is still recorded


def test_pack_keeps_retries_call_sized():
    cfg = context.config()
    js = [{"job_id": str(i), "source": "word " * 3000} for i in range(20)]
    chunks = manifest.pack(js, cfg)
    assert sum(map(len, chunks)) == 20 and [j["job_id"] for c in chunks for j in c] == [str(i) for i in range(20)]
    assert all(len(c) <= cfg["run"]["batch_jobs"] for c in chunks)
    assert all(len(c) == 1 or sum(context.tokens(j["source"]) for j in c) <= cfg["run"]["batch_tokens"] for c in chunks)


def test_check_drops_a_slot_returned_twice(tmp_path):
    slot = {"slot": 1, "persona": "P1_casual_playthrough", "complexity": "L1_atomic", "use_alias": False,
            "twin": False, "premise": None}
    b = _gen_batch(tmp_path, slot)
    j = b["jobs"][0]
    smp = {k: "" for k in worker.SAMPLE_FIELDS} | {"job_id": j["job_id"], "slot": 1, "twin_part": 0, "games": [],
                                                   "gens": [], "skip": False, "question": "q?", "answer": "a"}
    rows = worker.records(b, {"structured_output": {"samples": [smp, smp]}})
    assert len(rows) == 2                                            # the model's duplicate reaches raw/
    worker.write_atomic(tmp_path / "raw" / f"{b['batch_id']}.jsonl", rows)
    validate.check(tmp_path)
    checked = [json.loads(x) for x in (tmp_path / "checked" / f"{b['batch_id']}.jsonl").open()]
    assert len([r for r in checked if r["slot_key"] == rows[0]["slot_key"]]) == 1


def test_retries_only_skips_first_attempts(tmp_path):
    (tmp_path / "batches").mkdir()
    for stem in ("pokemon-deepseek-cc-aaa", "retry-trainer-deepseek-cc-bbb"):
        (tmp_path / "batches" / f"{stem}.json").write_text("{}")
    r = worker.Runner(tmp_path, workers=1, effort="low", timeout=10, call=lambda *a: {})
    assert len(r.pending("generate")) == 2
    r.retries_only = True
    assert [p.stem for p in r.pending("generate")] == ["retry-trainer-deepseek-cc-bbb"]


def test_reasoning_cut_off_is_truncation_not_a_refusal():
    ch = {"index": 0, "finish_reason": "length",
          "message": {"role": "assistant", "content": "", "reasoning_content": "the Dream World safeguards; I cannot help but note"}}
    with pytest.raises(RuntimeError) as e:
        worker._or_content({"choices": [ch]})
    assert e.value.truncated and not isinstance(e.value, worker.PolicyStop)
    ch["message"]["content"] = "I cannot help with that."  # a plain-text refusal still stops the run
    with pytest.raises(worker.PolicyStop):
        worker._or_content({"choices": [ch]})



def test_eval_split_pick_and_held_out_flag():
    import random
    from pokesage.synth import evalset, validate
    pe = {"dev_per_mille": 273}
    assert evalset.split_of("a/b.md", pe) == evalset.split_of("a/b.md", pe)
    dev = sum(evalset.split_of(f"doc{i}.md", pe) == "dev" for i in range(4000))
    assert 900 < dev < 1300
    units = [[{"complexity": "L1_atomic", "question": f"alpha{i} bravo{i} charlie{i}"}] for i in range(20)]
    units.append([{"complexity": "L3_x", "question": "twin delta echo", "twin_part": k} for k in (1, 2)])
    assert len(evalset.pick(units, 5, {"L1": 1.0}, random.Random(1))) == 5
    s = {"question": "What does Legends: Z-A add?", "answer": "Mega Evolution.", "reasoning": "", "complexity": "L1_atomic"}
    assert any("held-out" in p for p in validate.problems(s, "Mega Evolution"))
    assert not any("held-out" in p for p in validate.problems(s, "Mega Evolution", held_out=True))


def test_eval_v2_quotas_units_and_skills_take():
    import random
    from pokesage.synth import evalset, skills
    cfg = {"pilot_eval": {"counts": {"test": {"held_out": 10, "fresh_seen_doc": 16, "fresh_unseen_doc": 4}},
                          "buckets": {"pokemon": 3, "smogon": 1, "trick": 1}, "held_out_buckets": {"game": 1}}}
    pools = {("test", "held_out"): {"game": ["d"]}, ("test", "fresh_seen_doc"): {"pokemon": ["d"], "smogon": ["d"]},
             ("test", "fresh_unseen_doc"): {"smogon": ["d"]}}
    q = evalset.quotas(cfg, pools)
    # trick has no pages, so its weight goes to the others; fresh buckets total seen + unseen (pokemon 15, smogon 5),
    # and the unseen 4 come out of smogon's 5, the only bucket with unseen pages
    assert q == {("test", "held_out", "game"): 10, ("test", "fresh_seen_doc", "pokemon"): 15,
                 ("test", "fresh_unseen_doc", "smogon"): 4, ("test", "fresh_seen_doc", "smogon"): 1}
    # both halves of a twin share one unit key
    assert evalset._unit({"id": "a.md#0/3.1@m.1"}) == evalset._unit({"id": "a.md#0/3.2@m.2"}) == "a.md#0/3"
    # a value absent for a generation is not a change (Granbull: Fairy in Gen 6-7 and 9)
    assert skills.merged([([6, 7], "Fairy"), ([9], "Fairy")]) == [([6, 7, 9], "Fairy")]
    pe = {"dev_per_mille": 273}
    yes = [{"id": f"y{i}"} for i in range(200)]
    no = [{"id": f"n{i}"} for i in range(200)]
    got = skills.take([yes, no], 20, "test", pe, random.Random(1))
    assert len(got) == 20 and sum(r["id"][0] == "y" for r in got) == 10  # round-robin: even yes/no
    assert all(evalset.split_of(r["id"], pe) == "test" for r in got)


# --- Eval v3 prose jobs (R3, plan 36) ---

def _pools3():
    """Fake page pools keyed like evalset._pools: (split, stratum) -> bucket -> pages, split by the real hash."""
    from pokesage.synth import evalset
    pe = {"dev_per_mille": 273}
    names = ["Garchomp", "Cynthia", "Earthquake", "Route 210", "Sinnoh League"]
    pools: dict = {}
    title = lambda j: f"{names[j % 5]} {j}"  # noqa: E731
    for i in range(399):  # each page names 30 pages of its own stratum (j = i mod 3)
        b = ["pokemon", "trainer", "move", "location", "walkthrough", "smogon", "mechanic", "game"][i % 8]
        body = f"{title(i)} is here. " + ", ".join(title((i + 3 * k) % 399) for k in range(1, 31))
        path = f"{b}/{i}.md"
        stratum = ["fresh_seen_doc", "fresh_unseen_doc", "held_out"][i % 3]
        d = {"path": path, "fields": {"title": title(i), "doc_type": "pokemon", "games": ["platinum"], "gens": ["4"]},
             "body": body}
        pools.setdefault((evalset.split_of(path, pe), stratum), {}).setdefault(b, []).append(d)
    return pools


def _pc3(**kw):
    from pokesage.synth import context
    pc = dict(context.config()["pilot_eval3"])
    pc["prose"] = {"dev": {"declarative": [2, 1, 0], "compositional": [0, 0, 3], "epistemic": [1, 1, 0]},
                   "test": {"temporal": [1, 1, 2], "compositional": [0, 0, 2]}}
    return {**pc, **kw}


def test_v3_quotas_sum_to_sizes():
    """The prose matrix: 180 / 420, per-type totals = roadmap §5's judge column, and with R1's code half
    (dev 14/85/21, test 33/198/49) the whole set is D1/D2/D3 25/40/35 (± 1 row)."""
    from pokesage.synth import context
    prose = context.config()["pilot_eval3"]["prose"]
    judge = {"dev": {"declarative": 20, "temporal": 24, "legality": 7, "conceptual": 29, "strategic": 38,
                     "experiential": 24, "compositional": 24, "epistemic": 14},
             "test": {"declarative": 46, "temporal": 56, "legality": 16, "conceptual": 68, "strategic": 89,
                      "experiential": 56, "compositional": 57, "epistemic": 32}}
    code = {"dev": (14, 85, 21), "test": (33, 198, 49)}
    for split, size in (("dev", 300), ("test", 700)):
        assert {q: sum(c) for q, c in prose[split].items()} == judge[split]
        assert sum(map(sum, prose[split].values())) == size - sum(code[split])
        for d, share in enumerate((25, 40, 35)):
            total = sum(c[d] for c in prose[split].values()) + code[split][d]
            assert abs(total - size * share / 100) <= 1
        assert prose[split]["compositional"][:2] == [0, 0]   # multi-page is always D3


def test_multi_page_job_links_docs_by_shared_entity():
    import random
    from pokesage.synth import evalset
    a = {"path": "walkthrough/a.md", "fields": {"title": "Veilstone City", "doc_type": "walkthrough"},
         "body": "Maylene uses Lucario here."}
    b = {"path": "trainer/b.md", "fields": {"title": "Maylene"}, "body": "Gym Leader."}
    c = {"path": "pokemon/c.md", "fields": {"title": "Garchomp"}, "body": "Dragon/Ground."}
    pool = {"trainer": [b], "pokemon": [c]}
    j = evalset.multi_page_job(a, pool, 2, random.Random(1), 3000)
    assert j["docs"] == ["walkthrough/a.md", "trainer/b.md"] and j["doc"] == "walkthrough/a.md"
    assert '<page title="Maylene"' in j["source"] and j["job_id"].startswith("multi:")
    assert evalset.multi_page_job(a, pool, 3, random.Random(1), 3000) is None   # only one page is named
    pool["pokemon"].append({"path": "pokemon/d.md", "fields": {"title": "Maylene"}, "body": "A list page."})
    assert evalset.multi_page_job(a, pool, 3, random.Random(1), 3000) is None   # same title twice = one page


def test_multi_page_pages_share_split():
    from pokesage.synth import evalset
    pe = {"dev_per_mille": 273}
    js = evalset.jobs3({**__import__("pokesage.synth.context", fromlist=["x"]).config()}, _pc3(), _pools3(), {})
    multi = [j for j in js if j.get("docs")]
    assert len(multi) == 8   # ceil(3 x 1.5) dev + ceil(2 x 1.5) test
    for j in multi:
        assert len({evalset.split_of(p, pe) for p in j["docs"]}) == 1 and 2 <= len(j["docs"]) <= 3


def test_v3_slots_carry_qtype_difficulty_origin():
    import math
    from collections import Counter
    from pokesage.synth import context, evalset
    pc = _pc3()
    js = evalset.jobs3(context.config(), pc, _pools3(), {})
    slots = [s for j in js for s in j["slots"]]
    assert all({"qtype", "difficulty", "origin"} <= s.keys() for s in slots)
    got = Counter((s["qtype"], s["difficulty"]) for s in slots)
    want = Counter()
    for cells in pc["prose"].values():
        for q, c in cells.items():
            for i, n in enumerate(c):
                want[q, f"D{i + 1}"] += math.ceil(n * pc["over_generate"])
    want = +want
    assert got == want
    for j in js:
        assert j["held_out"] == (j["bucket"] == "held_out") and len(j["slots"]) <= (1 if j.get("docs") else 2)
        assert {s["origin"] for s in j["slots"]} == {j["bucket"]}
        if j.get("docs"):
            assert [s["difficulty"] for s in j["slots"]] == ["D3"]
    assert all(s["premise"] in ("true", "false") for s in slots if s["qtype"] == "epistemic")
    pilot = evalset.jobs3(context.config(), _pc3(pilot=6), _pools3(), {})
    assert sum(len(j["slots"]) for j in pilot) >= 6 and sum(bool(j.get("docs")) for j in pilot) == 8


def test_eval_v3_writer_is_never_a_teacher_agent_or_judge():
    from pokesage.synth import context, evalset
    assert context.config()["pilot_eval3"]["writer"] == "muse-cc"
    evalset.jobs3(context.config(), _pc3(writer="mimo-pro-cc"), _pools3(), {})   # another free family is fine
    for bad in ("deepseek-cc", "luna-cc", "qwen", "glm-flash"):
        with pytest.raises(ValueError):
            evalset.jobs3(context.config(), _pc3(writer=bad), _pools3(), {})


def test_worker_uses_pilot_prompt(tmp_path):
    from pokesage.synth import worker
    b = _or_batch("deepseek")
    base = worker.or_payload(b, "low", worker.or_models()["deepseek"])
    assert base["messages"][0]["content"] == (worker.PROMPTS / "generate.md").read_text(encoding="utf-8")
    seen = []
    r = worker.Runner(tmp_path, 1, "low", 10, call=lambda batch, e, t: seen.append(batch.get("prompt")) or
                      {"structured_output": {"samples": []}, "usage": {}, "total_cost_usd": 0},
                      prompts={"generate": "generate_eval_v3.md"})
    (tmp_path / "batches").mkdir()
    (tmp_path / "batches" / "seen-mimo-pro-cc-abc.json").write_text(json.dumps({**b, "batch_id": "seen-mimo-pro-cc-abc"}))
    r.run("generate")
    assert seen == ["generate_eval_v3.md"]
    eval3 = worker.or_payload({**b, "prompt": "generate_eval_v3.md"}, "low", worker.or_models()["deepseek"])
    assert "evaluation questions" in eval3["messages"][0]["content"]


def test_near_a_drops_jaccard_and_cosine_neighbours():
    import numpy as np
    from pokesage.synth import evalset

    class Store:  # unit vectors by text; a text it lacks raises, as PrecomputedEmbedder does
        v = {"q1": [1, 0], "q2": [0.6, 0.8], "a1": [0.8, 0.6]}

        def embed(self, texts):
            return np.array([self.v[t] for t in texts], dtype=float).tolist()

    qs, a = ["q1", "q2"], ["a1"]
    assert evalset.near_a(qs, a, None, Store()) == [False, False]          # Jaccard only: nothing shared
    assert evalset.near_a(qs, a, 0.9, Store()) == [False, True]            # cos(q2, a1) = 0.96
    assert evalset.near_a(["How does Clefairy evolve with a Moon Stone"], ["How does Clefairy evolve using a Moon Stone"],
                          None) == [True]                                  # word overlap
    with pytest.raises(KeyError):
        evalset.near_a(["unknown"], a, 0.9, Store())


def _root3(tmp_path, monkeypatch):
    """A screened eval3 root: dev declarative D1 x2 + compositional D3 x1, test declarative D1 x1."""
    import copy
    from pokesage.synth import context, evalset, manifest
    cfg = copy.deepcopy(context.config())
    cfg["pilot_eval3"]["prose"] = {"dev": {"declarative": [2, 0, 0], "compositional": [0, 0, 1]},
                                   "test": {"declarative": [1, 0, 0]}}
    cfg["pilot_eval3"]["decontam_cosine"] = None   # fake questions have no stored vectors; the cosine path has its own test (near_a)
    monkeypatch.setattr(context, "config", lambda: cfg)
    monkeypatch.setattr(manifest, "SYNTH", tmp_path)
    monkeypatch.setattr(evalset, "V3_OUT", tmp_path / "out" / "v3")
    pe = {"dev_per_mille": cfg["eval_v3"]["dev_per_mille"]}
    path = lambda split, i: next(f"pokemon/p{k}.md" for k in range(i, 9999)  # noqa: E731
                                 if evalset.split_of(f"pokemon/p{k}.md", pe) == split)
    root = tmp_path / cfg["pilot_eval3"]["dir"]
    for d in ("batches", "checked", "judged"):
        (root / d).mkdir(parents=True)
    specs = [("dev", "declarative", "D1", "pass", "Which ability does Garchomp have"),
             ("dev", "declarative", "D1", "pass", "Where is Gible found in Platinum"),
             ("dev", "declarative", "D1", "fail", "What colour is Garchomp's fin tip"),
             ("dev", "compositional", "D3", "fail", "Which Cynthia lead learns Earthquake by level"),
             ("test", "declarative", "D1", "pass", "What is Gible's egg group")]
    jobs, rows, verdicts = [], [], []
    for i, (split, q, d, v, text) in enumerate(specs):
        doc = path(split, i * 50)
        docs = [doc, path(split, i * 50 + 20)] if q == "compositional" else None
        job = {"job_id": f"{doc}#0", "doc": doc, "games": ["platinum"], "gens": ["4"], "source": "Garchomp Gible Cynthia",
               "held_out": False, "slots": [{"slot": 1}], **({"docs": docs} if docs else {})}
        jobs.append(job)
        rid = f"{doc}#0/1.0@mimo-pro-cc.1"
        rows.append({"id": rid, "slot_key": f"{doc}#0/1", "job_id": job["job_id"], "model": "mimo-pro-cc", "attempt": 1,
                     "problems": [], "doc": doc, "question": text + "?", "reasoning": "", "answer": "Garchomp.",
                     "complexity": "L1_atomic", "persona": "P6_lore_completionist", "premise": None,
                     "games": ["platinum"], "gens": ["4"], "qtype": q, "difficulty": d, "origin": "seen",
                     **({"docs": docs} if docs else {})})
        verdicts.append({"id": rid, "verdict": v, "reason": "" if v == "pass" else "rule 1: wrong", "judge": "luna-cc"})
    (root / "batches" / "b.json").write_text(json.dumps({"batch_id": "b", "jobs": jobs}))
    (root / "checked" / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "judged" / "j.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))
    (tmp_path / "eval_v3").mkdir()
    for split in ("dev", "test"):
        (tmp_path / "eval_v3" / f"skills-{split}.jsonl").write_text(json.dumps(
            {"id": f"skills/x/{split}", "split": split, "grader": "code", "question": "x", "qtype": "declarative",
             "difficulty": "D2"}) + "\n")
    (tmp_path / "eval_v3" / "gold_tools.jsonl").write_text("")
    return root, rows


def test_select3_exact_quotas_luna_passes_first_and_confirm_list(tmp_path, monkeypatch):
    from pokesage.synth import evalset
    root, rows = _root3(tmp_path, monkeypatch)
    st = evalset.select3(a_questions=["What is Gible's egg group?"])   # near A -> dropped: test runs short
    assert st["dropped_near_a"] == 1 and st["test"]["short"] == {"declarative/D1": 1}
    dev = json.loads((root / "reviews" / "blind-eval3-dev.map.json").read_text())
    assert sorted(dev.values()) == sorted(r["id"] for r in rows[:2] + rows[3:4])   # the declarative fail is not needed
    assert st["dev"]["luna_fails_selected"] == 1                                  # compositional had only a fail
    confirm = json.loads((root / "reviews" / "confirm-eval3-dev.json").read_text())
    assert sorted(confirm) == sorted(dev)                                         # the fail + up to 10 passes


def test_v3_freeze_refuses_unreviewed_rows(tmp_path, monkeypatch):
    from pokesage.synth import evalset
    root, rows = _root3(tmp_path, monkeypatch)
    evalset.select3(a_questions=[])
    with pytest.raises(ValueError, match="need Claude"):
        evalset.verdicts3("dev")
    for split in ("dev", "test"):
        codes = json.loads((root / "reviews" / f"blind-eval3-{split}.map.json").read_text())
        luna = {v["id"]: v["verdict"] for v in map(json.loads, (root / "judged" / "j.jsonl").open())}
        (root / "reviews" / f"claude-overrides-{split}.jsonl").write_text("".join(
            json.dumps({"code": c, "verdict": luna[rid], "reason": "", "wrong_claim": ""}) + "\n"
            for c, rid in codes.items()))
        assert evalset.verdicts3(split)["claude_agrees_with_luna"] == len(codes)
    with pytest.raises(AssertionError, match="fail without a fix"):
        evalset.freeze3()
    fail = next(c for c, rid in json.loads((root / "reviews" / "blind-eval3-dev.map.json").read_text()).items()
                if rid == rows[3]["id"])
    (root / "reviews" / "eval-fixes.jsonl").write_text(json.dumps({"split": "dev", "code": fail, "answer": "Gible."}) + "\n")
    assert evalset.calib3(3)["rows"] == 3


def test_freeze3_writes_only_v3_paths(tmp_path, monkeypatch):
    from pokesage.synth import evalset
    test_v3_freeze_refuses_unreviewed_rows(tmp_path, monkeypatch)
    root = tmp_path / "eval_gen3"
    st = evalset.freeze3()
    out = tmp_path / "out" / "v3"
    assert sorted(p.name for p in out.iterdir()) == ["dev.jsonl", "gold_tools.jsonl", "pages.txt", "test.jsonl"]
    dev = [json.loads(x) for x in (out / "dev.jsonl").open()]
    assert st["dev"]["judge"] == 3 and len(dev) == 4 and sum(r.get("edited", False) for r in dev) == 1
    pages = (out / "pages.txt").read_text().split()
    multi = next(r for r in dev if r["qtype"] == "compositional")
    assert set(multi["docs"]) <= set(pages) and len(multi["docs"]) == 2
    with pytest.raises(FileExistsError):
        evalset.freeze3()
    assert root.exists()


def test_topup_never_reuses_a_taken_job_and_only_adds():
    from pokesage.synth import context, evalset
    pc = _pc3()
    first = evalset.jobs3(context.config(), pc, _pools3(), {})
    taken = frozenset(j["job_id"] for j in first)
    top = evalset.jobs3(context.config(), {**pc, "salt": "-t", "prose": {"dev": {"declarative": [3, 0, 0]}}},
                        _pools3(), {}, taken=taken)
    assert top and not {j["job_id"] for j in top} & taken
    assert {s["qtype"] for j in top for s in j["slots"]} == {"declarative"}


def test_qwen_cc_registered_with_terms_and_rates():
    """R4 Task 1: the Dataset C teacher is Qwen3.8-Flash on CommandCode, priced from commandcode.ai/models."""
    from pokesage.synth import worker
    reg = worker.or_models()["qwen-cc"]
    assert reg["id"] == "qwen/qwen3.8-flash" and worker.provider_of(reg) == "commandcode" and reg["terms"] == "ok"
    assert reg["rates"] == {"in": 0.16, "cached": 0.016, "out": 0.47}
    assert "anthropic" not in reg["id"]   # project rule: no Claude in automation


def test_dataset_c_generator_switch_and_worker_caps():
    """Switching `dataset_c.generator` picks another registered model; C4 uses deepseek-1017 on OpenRouter at 32 workers."""
    from pokesage.synth import worker
    cfg = worker.config()["dataset_c"]
    assert cfg["generator"] in worker.or_models() and "deepseek" in worker.or_models()
    assert cfg["generator"] == "deepseek" and set(cfg["teachers"].values()) <= set(worker.or_models())
    assert cfg["teachers"] == {"c1": "deepseek", "c2": "qwen", "c4": "deepseek-1017"}
    assert cfg["workers"]["qwen"] == 16 and cfg["workers"]["deepseek-1017"] == 32 and max(cfg["workers"].values()) <= 32


def test_teacher_agent_echoes_reasoning():
    """E19b verdict "split" (2026-11-26): Qwen3.8-Flash is the C5 agent teacher on OpenRouter; the DeepSeek entry is kept and echoes its
    reasoning (thinking-mode tool loops 400 without it; client side in test_llm.test_client_strips_reasoning_unless_echo)."""
    from pokesage import settings
    al = settings.load("llm").aliases
    a, d = al["teacher-agent"], al["teacher-agent-deepseek"]
    assert a.model == "qwen/qwen3.8-flash" and a.backend == "openrouter-teacher" and a.echo_reasoning is False
    assert d.model == "deepseek/deepseek-v4.1-flash" and d.backend == "openrouter-teacher" and d.echo_reasoning is True
    assert al["pokesage-train-judge"].model not in (a.model, d.model)   # rule 4: the writer never judges
    assert al["pokesage-smogon-audit"].model != a.model
    assert al["pokesage-train-judge"].backend == "openrouter-teacher"
    assert al["pokesage-judge"].backend == "openrouter-teacher"
    assert al["pokesage-judge"].thinking_on["provider"]["only"] == ["pareto-inference"]
    assert al["pokesage-train-judge"].thinking_on["provider"]["only"] == ["pareto-inference"]
    assert al["pokesage-judge"].batch.provider == al["pokesage-train-judge"].batch.provider == "Morph"   # Q2 judge

"""Targeted regeneration of one bucket x tier (pokesage/synth/regen.py) and its swap in build (plan 15, C1)."""

from __future__ import annotations

import json

from pokesage.synth import build as build_mod
from pokesage.synth import manifest, regen

RULE = {"bucket": "mechanic", "tier": "L4_strategic_cot", "model": "luna-cc", "dir": "regen"}


def _slot(n, tier):
    return {"slot": n, "persona": "P2_competitive_theorycrafter", "complexity": tier, "use_alias": False,
            "twin": False, "premise": None}


def _job(i, tiers):
    return {"job_id": f"mechanics/m{i}.md#0", "bucket": "mechanic", "doc": f"mechanics/m{i}.md", "doc_type": "mechanic",
            "title": f"M{i}", "games": ["all"], "gens": ["all"], "aliases": [], "source": "x" * 4000,
            "slots": [_slot(n, t) for n, t in enumerate(tiers)]}


def _main_root(tmp_path):
    d = tmp_path / "main" / "batches"
    d.mkdir(parents=True)
    first = manifest.make_batch("mechanic", "deepseek-cc", [_job(i, ["L2_multi_attribute", "L4_strategic_cot"])
                                                            for i in range(8)], 1)
    retry = manifest.make_batch("mechanic", "deepseek-cc", [_job(0, ["L4_strategic_cot"])], 2)
    other = manifest.make_batch("move", "deepseek-cc", [{**_job(9, ["L4_strategic_cot"]), "bucket": "move"}], 1)
    for b in (first, retry, other):
        (d / f"{b['batch_id']}.json").write_text(json.dumps(b))
    return tmp_path / "main", {p.name: p.read_bytes() for p in d.iterdir()}


def test_regen_packs_only_rule_tier_and_never_touches_main(tmp_path):
    src, before = _main_root(tmp_path)
    out = tmp_path / "regen"
    stats = regen.plan(RULE, src=src, out=out)
    assert stats["jobs"] == 8 and stats["slots"] == 8          # retry and other-bucket batches ignored
    bs = [json.loads(p.read_text()) for p in (out / "batches").glob("*.json")]
    assert all(b["model"] == "luna-cc" and b["attempt"] == 1 for b in bs)
    assert {s["complexity"] for b in bs for j in b["jobs"] for s in j["slots"]} == {"L4_strategic_cot"}
    assert {p.name: p.read_bytes() for p in (src / "batches").iterdir()} == before


def test_regen_pilot_then_full_has_no_duplicates(tmp_path):
    src, _ = _main_root(tmp_path)
    out = tmp_path / "regen"
    pilot = regen.plan(RULE, src=src, out=out, limit_batches=1)
    full = regen.plan(RULE, src=src, out=out)
    assert pilot["written_now"] == 1 and full["batches"] > 1
    assert full["written_now"] == full["batches"] - 1 and full["on_disk"] == full["batches"]


def _row(model, tier, q, problems=()):
    return {"id": f"{q}@{model}", "slot_key": f"mechanics/m.md#0/{q}", "job_id": "mechanics/m.md#0", "model": model,
            "attempt": 1, "bucket": "mechanic", "doc": "mechanics/m.md", "doc_type": "mechanic", "title": "M",
            "persona": "P2_competitive_theorycrafter", "complexity": tier, "premise": None, "twin": False,
            "question": f"question {q}?", "reasoning": "r" if tier.startswith("L4") else "", "answer": "a",
            "games": ["all"], "gens": ["all"], "problems": list(problems), "skip": False}


def _build(tmp_path, monkeypatch, regen_rows):
    monkeypatch.setattr(build_mod, "eval_questions", lambda: [])
    real = build_mod.context.config()
    monkeypatch.setattr(build_mod.context, "config", lambda: {**real, "replace": [RULE]})
    (tmp_path / "checked").mkdir()
    (tmp_path / "checked" / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        _row("deepseek-cc", "L4_strategic_cot", "1"), _row("deepseek-cc", "L2_multi_attribute", "2")]))
    (tmp_path / "regen" / "checked").mkdir(parents=True)
    (tmp_path / "regen" / "checked" / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in regen_rows))
    return build_mod.build(tmp_path)


def test_build_swaps_the_slice(tmp_path, monkeypatch):
    stats = _build(tmp_path, monkeypatch, [_row("luna-cc", "L4_strategic_cot", "1")])
    assert stats["by_model"] == {"deepseek-cc": 1, "luna-cc": 1}
    assert stats["replaced"] == {"mechanic/L4_strategic_cot": {"old_dropped": 1, "new": 1}}


def test_build_no_fallback_to_old_rows(tmp_path, monkeypatch):
    stats = _build(tmp_path, monkeypatch, [_row("luna-cc", "L4_strategic_cot", "1", problems=["ungrounded name"])])
    assert stats["by_model"] == {"deepseek-cc": 1} and stats["by_tier"] == {"L2_multi_attribute": 1}


def test_meta_catches_luna_source_talk():
    from pokesage.synth.validate import META
    for t in ("unless they meet one of the stated exemptions", "Its listed rental set has Friend Guard",
              "the Lucky Egg is described as a percentage increase", "the key constraints given here",
              "the key type matchup in the available facts", "The chart includes Scarlet/Violet",
              "Rock-type in the Generation 9 game data", "The named locations each yield Iron Chunk"):
        assert META.search(t), t
    assert not META.search("Adamant raises Attack and lowers Special Attack.")


def test_eval_questions_skip_label_files(tmp_path, monkeypatch):
    (tmp_path / "eval" / "labels").mkdir(parents=True)
    (tmp_path / "eval" / "dev.jsonl").write_text(json.dumps({"question": "Who leads Team Yell?"}) + "\n")
    (tmp_path / "eval" / "labels" / "router_check.jsonl").write_text(json.dumps({"question": "What is Piplup's catch rate?"}) + "\n")
    monkeypatch.setattr(build_mod, "DATA_DIR", tmp_path)
    assert len(build_mod.eval_questions()) == 1

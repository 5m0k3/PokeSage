"""R4 Task 4: seed picking for the search rows (plan 37)."""
import json

from pokesage.synth import seeds


def _train(tmp_path, n_per=60):
    rows = []
    for tier in seeds.TIER_SHARE:
        for b in ("pokemon", "smogon", "game"):
            for i in range(n_per):
                rows.append({"id": f"{tier}/{b}/{i}", "model": "deepseek-cc", "complexity": tier, "bucket": b,
                             "doc": f"{b}/{tier}/{i}.md", "question": f"Q {tier} {b} {i}?", "games": ["all"]})
    rows += [{"id": "t1", "model": "template", "complexity": "L1_atomic", "bucket": "tables", "doc": "structured:stats",
              "question": "stat?", "games": ["all"]},
             {"id": "l1", "model": "luna-cc", "complexity": "L4_strategic_cot", "bucket": "mechanic", "doc": "mech/x.md",
              "question": "luna?", "games": ["all"]}]
    f = tmp_path / "train.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f


def test_seeds_exclude_v3_pages_templates_and_luna(tmp_path):
    out = seeds.pick_seeds(_train(tmp_path), frozenset({"pokemon/L1_atomic/0.md"}), n=100)
    assert "pokemon/L1_atomic/0.md" not in {s["doc"] for s in out}
    assert not {"t1", "l1"} & {s["id"] for s in out}


def test_seeds_tier_mix_and_bucket_spread(tmp_path):
    out = seeds.pick_seeds(_train(tmp_path), frozenset(), n=120)
    tiers = {t: sum(s["tier"] == t for s in out) for t in seeds.TIER_SHARE}
    assert len(out) == 120 and tiers == {"L1_atomic": 18, "L2_multi_attribute": 36, "L3_temporal_or_trap": 36, "L4_strategic_cot": 30}
    assert {s["bucket"] for s in out} == {"pokemon", "smogon", "game"}


def test_seed_ids_unique_and_stable(tmp_path):
    f = _train(tmp_path)
    a, b = seeds.pick_seeds(f, frozenset(), n=100), seeds.pick_seeds(f, frozenset(), n=100)
    assert a == b and len({s["id"] for s in a}) == 100

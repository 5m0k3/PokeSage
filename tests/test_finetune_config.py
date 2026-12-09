"""configs/finetune.yaml's step schedule matches the assembled Dataset C (plan 46 Task 6, R5's 390 steps)."""
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "data/synth/c/final/stats.json"


@pytest.mark.skipif(not STATS.exists(), reason="needs R5's data/synth/c/final/stats.json")
def test_schedule_matches_dataset():
    cfg = yaml.safe_load((ROOT / "configs/finetune.yaml").read_text())
    steps = json.loads(STATS.read_text())["steps"]
    assert cfg["warmup_steps"] == round(0.05 * steps)              # 5% warmup (plan 32)
    assert steps % cfg["eval_save_steps"] == 0                     # the last step is a save point
    assert 3 * cfg["eval_save_steps"] == steps // 2                # 50% (the E-fork) is a save point: 195


def test_e13_flags_reach_the_config():
    # plan 48: E13's ladder and the conv1d A/B set these from the command line (no torch needed to check the mapping)
    import argparse
    from pokesage.finetune.train import overrides
    none = dict.fromkeys(["epochs", "lr", "warmup", "rendering", "max_steps", "save_steps", "grad_ckpt", "targets", "rank",
                          "alpha", "no_drive", "keep_adapters", "stop_at", "max_batch_tokens", "max_len", "logging_steps"])
    o = overrides(argparse.Namespace(**{**none, "max_batch_tokens": 49152, "max_len": 24576, "logging_steps": 1}))
    assert o == {"max_batch_tokens": 49152, "max_len": 24576, "logging_steps": 1}
    from pokesage.finetune.train import RESUME_FREE
    assert {"max_batch_tokens", "max_len"}.isdisjoint(RESUME_FREE)   # both change the training: a resume must refuse them

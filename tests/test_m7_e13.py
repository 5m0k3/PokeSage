"""R8's box-side experiments (plan 48): E13 (scripts/m7/ops/e13.py) against the fake trainer (tests/fakebox/venv_python.py)
on a fabricated train.jsonl, and E27's written rule (scripts/m7/ops/cache_ab.py)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
OPS = REPO / "scripts/m7/ops"
sys.path.insert(0, str(OPS))
import cache_ab  # noqa: E402
import e13  # noqa: E402


@pytest.fixture
def root(tmp_path):
    """M7_ROOT with a 10-step train.jsonl, its e13_ids.json and a train venv python that is the fake trainer."""
    c = tmp_path / "data/synth/c/final"
    c.mkdir(parents=True)
    train = c / "train.jsonl"
    train.write_text("".join(json.dumps({"id": f"r{i}"}) + "\n" for i in range(320)))
    ids = {"rows": 320, "batch": 32, "longest_step": 7, "longest_tokens": 32396, "over_fallback": ["r224", "r225"],
           "densest": {str(b): {"step": 3, "positions": 9061} for b in e13.BUDGETS},
           "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest()}
    (c / "e13_ids.json").write_text(json.dumps(ids))
    py = tmp_path / ".venv-train/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO}/tests/fakebox/venv_python.py" train "$@"\n')
    py.chmod(0o755)
    return tmp_path


def e13_run(root, *cmd, **env):
    e = {**{k: v for k, v in os.environ.items() if not k.startswith(("FAKEBOX_", "M7_"))}, "M7_ROOT": str(root),
         **{k: str(v) for k, v in env.items()}}
    return subprocess.run([sys.executable, str(OPS / "e13.py"), *cmd], cwd=root, capture_output=True, text=True, env=e)


def test_ladder_takes_the_largest_budget_that_trains_both_steps(root):
    r = e13_run(root, "ladder", FAKEBOX_OOM="65536")
    assert r.returncode == 0, r.stderr
    lad = json.loads((root / "out/e13/ladder.json").read_text())
    assert lad["budgets"] == {"65536": "oom", "49152": "ok"} and lad["settings"] == {"MAX_BATCH_TOKENS": 49152}
    rows = [json.loads(x)["id"] for x in (root / "out/e13/ladder49152.jsonl").read_text().splitlines()]
    assert rows == [f"r{i}" for i in [*range(96, 128), *range(224, 256)]]   # the densest step, then the longest


def test_oom_at_32k_falls_back_to_max_len_24576_with_an_alert(root):
    r = e13_run(root, "ladder", FAKEBOX_OOM="65536,49152,32768")
    assert r.returncode == 0, r.stderr
    lad = json.loads((root / "out/e13/ladder.json").read_text())
    assert lad["settings"] == {"MAX_BATCH_TOKENS": 32768, "MAX_LEN": 24576, "TRAIN_DATA": "out/e13/train_24k.jsonl"}
    assert lad["dropped_rows"] == 2 and "24576" in lad["alert"]
    kept = (root / "out/e13/train_24k.jsonl").read_text()
    assert kept.count("\n") == 318 and '"r224"' not in kept


def test_oom_even_at_24576_waits_for_the_user(root):
    r = e13_run(root, "ladder", FAKEBOX_OOM="65536,49152,32768,32768/24576")
    lad = json.loads((root / "out/e13/ladder.json").read_text())
    assert r.returncode == 0 and lad["wait"] and "needs you" in lad["alert"]


def test_a_crash_that_is_not_an_oom_fails_loudly(root):
    (root / ".venv-train/bin/python").write_text("#!/bin/sh\necho 'ImportError: no unsloth' >&2\nexit 1\n")
    r = e13_run(root, "ladder")
    assert r.returncode != 0 and "without an OOM" in r.stderr and not (root / "out/e13/ladder.json").exists()


@pytest.mark.parametrize("speed,keep", [("1.2", True), ("1.1", False)])
def test_conv1d_ab_keeps_the_kernel_only_at_115x(root, speed, keep):
    r = e13_run(root, "conv1d", FAKEBOX_CONV1D_SPEED=speed)
    assert r.returncode == 0, r.stderr
    cv = json.loads((root / "out/e13/conv1d.json").read_text())
    assert cv["keep"] is keep and cv["settings"] == {"CONV1D": "on" if keep else "off"}
    assert (root / "runs/finetune/ab/adapters/step-6/adapter_model.safetensors").exists()   # R8's smoke adapter


def test_i1_rejects_drifting_or_nan_losses():
    off = [{"step": s, "loss": 1.0, "tokens_per_s": 1000} for s in range(1, 7)]
    fast = lambda d=0.0: [{"step": s, "loss": 1.0 + d, "tokens_per_s": 1200} for s in range(1, 7)]   # noqa: E731
    assert e13.i1(off, fast())["keep"]
    assert not e13.i1(off, fast(0.006))["keep"]                               # step-1 drift > 5e-3
    assert not e13.i1(off, fast(float("nan")))["keep"]


def test_verdict_serves_lora_from_phase2_without_re_measuring(root):
    # plan 50: LoRA vs merged is reused from Phase 2 (LoRA 93% of merged, inside the 15% rule), no load80 files needed
    assert e13_run(root, "conv1d").returncode == 0
    r = e13_run(root, "verdict")
    d = json.loads((root / "out/decisions/e13.json").read_text())
    assert r.returncode == 0 and d["settings"]["SERVE_MODE"] == "lora" and not d["wait"], r.stderr
    assert "reused" in d["lora_overhead"] and d["settings"]["MAX_BATCH_TOKENS"] == 65536 and d["est_train_hours"] > 0


A = {"ok": True, "hit": 0.60, "gen_tps": 600, "errors": 0}


@pytest.mark.parametrize("b,pick", [({**A, "hit": 0.63}, "b"), ({**A, "hit": 0.629}, "a"),
                                    ({**A, "hit": 0.70, "gen_tps": 569}, "a"), ({**A, "hit": 0.70, "gen_tps": 570}, "b"),
                                    ({**A, "hit": 0.70, "errors": 1}, "a"), ({"ok": False, "why": "rejected"}, "a")])
def test_e27_rule_edges(b, pick):
    assert cache_ab.rule(A, b) == pick


# ---- plan 51 Task 4 (F78): the DeltaNet kernel that training actually loads
@pytest.mark.parametrize("module, ok", [("fla.ops.gated_delta_rule.chunk", True),
                                        ("transformers.models.qwen3_5.modeling_qwen3_5", False), (None, False)])
def test_kernel_ok_accepts_only_flash_linear_attention(module, ok):
    good, msg = e13.kernel_ok(module)
    assert good is ok and ("KERNEL ok" in msg) is ok
    if module is None:
        assert "renamed" in msg   # a missing attribute fails loudly, never passes silently


def test_e13_fails_on_the_torch_deltanet_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(e13, "E13", tmp_path)
    with pytest.raises(SystemExit, match="torch fallback"):
        e13.kernel(lambda: "transformers.models.qwen3_5.modeling_qwen3_5")
    assert json.loads((tmp_path / "kernel.json").read_text())["ok"] is False
    # after the fix, the check runs again instead of reusing the failed record
    assert e13.kernel(lambda: "fla.ops.gated_delta_rule.chunk")["ok"] is True


def test_e13_records_the_fla_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(e13, "E13", tmp_path)
    d = e13.kernel(lambda: "fla.ops.gated_delta_rule.chunk")
    assert d["deltanet_kernel"] == "fla.ops.gated_delta_rule.chunk" and "conv1d_importable" in d
    assert e13.kernel(lambda: pytest.fail("a passing record is reused")) == d


# R8 2026-12-03 hotfix: transformers 5.17 dropped the layer attribute; the layer's forward calls the module-level
# torch_chunk_gated_delta_rule, a wrapper whose closure `implementation` is fla's kernel when fla imports
def _wrapper(impl):
    implementation = impl
    def torch_chunk_gated_delta_rule(*a):
        return implementation(*a)
    torch_chunk_gated_delta_rule.__module__ = "transformers.models.qwen3_5.modeling_qwen3_5"   # as functools.wraps does
    return torch_chunk_gated_delta_rule


def _fn(module):
    def f(*a):
        return None
    f.__module__ = module
    return f


def _layer(chunk):   # a GatedDeltaNet-like class whose forward resolves the kernel name through its own globals
    ns = {"torch_chunk_gated_delta_rule": chunk} if chunk else {}
    exec("class Qwen3_5GatedDeltaNet:\n    def forward(self):\n        return torch_chunk_gated_delta_rule()\n", ns)
    return ns["Qwen3_5GatedDeltaNet"]()


@pytest.mark.parametrize("layer, module", [
    (lambda: _layer(_wrapper(_fn("fla.ops.gated_delta_rule.chunk"))), "fla.ops.gated_delta_rule.chunk"),   # 5.17 + fla
    (lambda: _layer(_wrapper(_fn("transformers.models.qwen3_5.modeling_qwen3_5"))),
     "transformers.models.qwen3_5.modeling_qwen3_5"),                                                      # 5.17, no fla
    (lambda: _layer(None), None),                                         # forward replaced (e.g. a patch): fail loudly
])
def test_chunk_impl_reads_the_kernel_the_forward_calls(layer, module):
    assert e13.chunk_impl(layer()) == module


def test_chunk_impl_still_reads_the_old_attribute():   # transformers <= 5.15 (the Mac's 5.5.4)
    m = _layer(None)
    m.chunk_gated_delta_rule = _fn("fla.ops.gated_delta_rule.chunk")
    assert e13.chunk_impl(m) == "fla.ops.gated_delta_rule.chunk"


def test_chunk_impl_walks_the_wrappers_on_the_box():
    # the chain measured on the box (R8 2026-12-03, transformers 5.17 + Unsloth 2026.11.9): Unsloth's compile-disable
    # wrapper (func) -> transformers' hub fallback (implementation, torch_function) -> fla. Every wrapper copies the
    # torch function's __module__ (functools.wraps), so only the innermost callable tells the truth.
    torch_fn = _fn("transformers.models.qwen3_5.modeling_qwen3_5")
    def hub(impl):
        implementation, torch_function = impl, torch_fn
        def wrapped(*a):
            return (implementation if implementation is not torch_function else torch_function)(*a)
        wrapped.__module__ = torch_fn.__module__
        return wrapped
    def unsloth(func):
        def disabled_wrapper(*a):
            return func(*a)
        disabled_wrapper.__module__ = torch_fn.__module__
        return disabled_wrapper
    assert e13.chunk_impl(_layer(unsloth(hub(_fn("fla.ops.gated_delta_rule.chunk"))))) == "fla.ops.gated_delta_rule.chunk"
    # fla not importable: the fallback keeps the torch function and fla is nowhere in the chain -> FAIL
    assert e13.chunk_impl(_layer(unsloth(hub(torch_fn)))) == "transformers.models.qwen3_5.modeling_qwen3_5"

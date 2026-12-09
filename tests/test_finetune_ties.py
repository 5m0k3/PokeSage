"""pokesage/finetune/ties.py (R12, plan 55 Task 5): TIES merge of R8's adapter with Phase 2's MLP knowledge. Torch:
skipped on the Mac (no torch there, by rule), run in the R12 T4 notebook."""
import json

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

from pokesage.finetune import ties  # noqa: E402

P = "base_model.model.model.language_model.layers.0"


def test_ties_sign_election():
    a = torch.tensor([[2.0, -1.0], [3.0, 0.5]])
    b = torch.tensor([[-1.0, -2.0], [1.0, -4.0]])
    out = ties.ties_delta([a, b], [1.0, 1.0], density=1.0)
    # sign by sum: [+, -], [+, -]; mean of the agreeing values only
    assert torch.allclose(out, torch.tensor([[2.0, -1.5], [2.0, -4.0]]))


def test_ties_density_trims_small_values_first():
    a = torch.tensor([10.0, 1.0, -0.1, 0.2])
    assert torch.equal(ties.ties_delta([a], [1.0], density=0.5), torch.tensor([10.0, 1.0, 0.0, 0.0]))


def test_ties_density_one_single_source_is_identity():
    d = torch.randn(16, 8)
    assert torch.allclose(ties.ties_delta([d], [1.0], density=1.0), d)


def test_to_lora_rank_recovers_low_rank_delta():
    g = torch.Generator().manual_seed(0)
    d = torch.randn(96, 8, generator=g) @ torch.randn(8, 64, generator=g)
    A, B = ties.to_lora(d, 16)
    assert A.shape == (16, 64) and B.shape == (96, 16)
    assert (B @ A - d).abs().max() / d.abs().max() < 1e-4


def adapter(path, r, alpha, keys, seed):
    g = torch.Generator().manual_seed(seed)
    path.mkdir()
    t = {}
    for k, (o, i) in keys.items():
        t[f"{k}.lora_A.weight"] = torch.randn(r, i, generator=g) * 0.1
        t[f"{k}.lora_B.weight"] = torch.randn(o, r, generator=g) * 0.1
    st.save_file(t, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, "target_modules": "(?:.*?(?:x).*?)",
                                                          "peft_type": "LORA"}))
    return t


def test_merge_dirs_padded_non_mlp_exact_and_config(tmp_path):
    keys = {f"{P}.mlp.gate_proj": (24, 16), f"{P}.self_attn.q_proj": (16, 16)}
    r8 = adapter(tmp_path / "r8", 4, 2, keys, 0)                                  # scale 0.5
    adapter(tmp_path / "p2", 4, 4, {f"{P}.mlp.gate_proj": (24, 16)}, 1)            # scale 1.0
    ties.merge_dirs(tmp_path / "r8", tmp_path / "p2", tmp_path / "out", w_r8=1.0, w_p2=0.5, density=0.2, rank=8)
    out = st.load_file(str(tmp_path / "out" / "adapter_model.safetensors"))
    cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert cfg["r"] == 8 and cfg["lora_alpha"] == 8 and cfg["target_modules"] == "(?:.*?(?:x).*?)"   # scale 1
    q = f"{P}.self_attn.q_proj"
    want = 0.5 * r8[f"{q}.lora_B.weight"] @ r8[f"{q}.lora_A.weight"]
    assert out[f"{q}.lora_A.weight"].shape == (8, 16) and out[f"{q}.lora_B.weight"].shape == (16, 8)
    assert torch.allclose(out[f"{q}.lora_B.weight"] @ out[f"{q}.lora_A.weight"], want, atol=1e-6)
    assert out[f"{P}.mlp.gate_proj.lora_A.weight"].shape == (8, 16)


def test_merge_dirs_refuses_p2_modules_r8_lacks(tmp_path):
    adapter(tmp_path / "r8", 4, 2, {f"{P}.mlp.gate_proj": (24, 16)}, 0)
    adapter(tmp_path / "p2", 4, 4, {f"{P}.mlp.up_proj": (24, 16)}, 1)
    with pytest.raises(ValueError, match="not in R8"):
        ties.merge_dirs(tmp_path / "r8", tmp_path / "p2", tmp_path / "out", 1.0, 0.5, 0.2, 8)

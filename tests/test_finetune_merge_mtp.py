"""R12 (plan 55 Task 4): merge.py's MTP-head copy (pure Python, runs on the Mac) and the α check (torch: the T4
notebook). The base checkpoint's mtp.* tensors are dropped by save_pretrained (the model class has no MTP submodule);
copy_mtp puts them back verbatim and in the index."""
import json
import struct

import pytest

from pokesage.finetune import adapter_ops as ops
from pokesage.finetune import merge as mg


def shard(path, tensors: dict[str, bytes]):
    ops.write(path, {k: {"dtype": "BF16", "shape": [len(v) // 2]} for k, v in tensors.items()}, tensors)


@pytest.fixture
def dirs(tmp_path):
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir(), out.mkdir()
    shard(base / "model-00001-of-00002.safetensors", {"model.layers.0.w": b"\x01\x02" * 4, "mtp.fc.weight": b"\x03\x04" * 2})
    shard(base / "model-00002-of-00002.safetensors", {"mtp.layers.0.w": b"\x05\x06" * 3, "mtp.norm.weight": b"\x07\x08",
                                                      "lm_head.weight": b"\x09\x0a"})
    wm = {"model.layers.0.w": "model-00001-of-00002.safetensors", "mtp.fc.weight": "model-00001-of-00002.safetensors",
          "mtp.layers.0.w": "model-00002-of-00002.safetensors", "mtp.norm.weight": "model-00002-of-00002.safetensors",
          "lm_head.weight": "model-00002-of-00002.safetensors"}
    (base / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (base / "config.json").write_text(json.dumps({"text_config": {"mtp_num_hidden_layers": 1, "hidden_size": 8}}))
    # what save_pretrained leaves: the merged weights, no mtp.*, and (here) a config that lost the MTP key
    shard(out / "model.safetensors", {"model.layers.0.w": b"\x11\x12" * 4, "lm_head.weight": b"\x19\x1a"})
    (out / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 8}}))
    return base, out


def test_copy_mtp_counts_and_index(dirs):
    base, out = dirs
    assert mg.copy_mtp(base, out) == 3
    idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert {k for k, f in idx.items() if f == "model-mtp.safetensors"} == {"mtp.fc.weight", "mtp.layers.0.w", "mtp.norm.weight"}
    assert idx["model.layers.0.w"] == "model.safetensors"            # merged tensors untouched, now indexed
    h, body = ops.read(out / "model-mtp.safetensors")
    o = h["mtp.layers.0.w"]["data_offsets"]
    assert body[o[0]:o[1]] == b"\x05\x06" * 3                          # bytes copied verbatim
    assert ops.read(out / "model.safetensors")[0]["model.layers.0.w"]["shape"] == [4]
    assert json.loads((out / "config.json").read_text())["text_config"]["mtp_num_hidden_layers"] == 1   # restored


def test_copy_mtp_raises_on_zero(dirs, tmp_path):
    base, out = dirs
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.layers.0.w": "model-00001-of-00002.safetensors"}}))
    with pytest.raises(ValueError, match="no mtp"):
        mg.copy_mtp(base, out)


def test_copy_mtp_raises_on_config_mismatch(dirs):
    base, out = dirs
    (out / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 8, "mtp_num_hidden_layers": 2}}))
    with pytest.raises(ValueError, match="mtp_num_hidden_layers"):
        mg.copy_mtp(base, out)


def test_alpha_check_catches_double_scale():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    base = torch.randn(64, 32, generator=g) * 0.02
    A, B = torch.randn(8, 32, generator=g) * 0.01, torch.randn(64, 8, generator=g) * 0.01
    right = (base + 0.5 * B @ A).to(torch.bfloat16)
    double = (base + 1.0 * B @ A).to(torch.bfloat16)
    assert mg.alpha_check(base.to(torch.bfloat16), right, A, B, 0.5) == pytest.approx(1.0, abs=0.05)
    assert mg.alpha_check(base.to(torch.bfloat16), double, A, B, 0.5) == pytest.approx(2.0, abs=0.1)


def test_mtp_names_reads_an_index_or_a_single_file(dirs, tmp_path):
    base, _ = dirs
    assert mg.mtp_names(base) == ["mtp.fc.weight", "mtp.layers.0.w", "mtp.norm.weight"]
    single = tmp_path / "single"
    single.mkdir()
    shard(single / "model.safetensors", {"model.layers.0.w": b"\x01\x02", "mtp.fc.weight": b"\x03\x04"})
    assert mg.mtp_names(single) == ["mtp.fc.weight"]
    shard(single / "model.safetensors", {"model.layers.0.w": b"\x01\x02"})   # a test model saved by transformers
    assert mg.mtp_names(single) == []                                     # (no MTP head: nothing to put back)


def test_copy_mtp_from_a_single_file_base(tmp_path):
    base, out = tmp_path / "b", tmp_path / "o"
    base.mkdir(), out.mkdir()
    shard(base / "model.safetensors", {"model.layers.0.w": b"\x01\x02", "mtp.fc.weight": b"\x03\x04"})
    (base / "config.json").write_text(json.dumps({"mtp_num_hidden_layers": 1}))
    shard(out / "model.safetensors", {"model.layers.0.w": b"\x11\x12"})
    (out / "config.json").write_text(json.dumps({"mtp_num_hidden_layers": 1}))
    assert mg.copy_mtp(base, out) == 1

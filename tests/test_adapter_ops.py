"""pokesage/finetune/adapter_ops.py on a hand-built 3-tensor adapter (plan 46, Task 7). The real Qwen3.5 PEFT adapter
is checked against the safetensors library in the Colab T4 notebook."""
import json
import struct

import pytest

from pokesage.finetune import adapter_ops as ops

KEYS = {"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": b"\x01\x02" * 4,
        "base_model.model.model.language_model.layers.3.mlp.up_proj.lora_A.weight": b"\x03\x04" * 2,
        "base_model.model.model.language_model.layers.4.mlp.down_proj.lora_B.weight": b"\x05\x06" * 3}


def adapter(d):
    d.mkdir()
    header = {"__metadata__": {"format": "pt"}}
    header.update({k: {"dtype": "BF16", "shape": [len(v) // 2]} for k, v in KEYS.items()})
    ops.write(d / ops.WEIGHTS, header, KEYS)
    (d / ops.CONFIG).write_text(json.dumps({"r": 32, "lora_alpha": 32, "target_modules": ["q_proj", "up_proj"]}))
    return d


def test_write_then_read_round_trips(tmp_path):
    header, body = ops.read(adapter(tmp_path / "a") / ops.WEIGHTS)
    assert header["__metadata__"] == {"format": "pt"}
    assert {k: body[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in header.items() if k != "__metadata__"} == KEYS
    n = struct.unpack("<Q", (tmp_path / "a" / ops.WEIGHTS).read_bytes()[:8])[0]
    assert n % 8 == 0


def test_strip_keeps_only_mlp_tensors_byte_for_byte(tmp_path):
    kept = ops.strip_attention(adapter(tmp_path / "a"), tmp_path / "s")
    header, body = ops.read(tmp_path / "s" / ops.WEIGHTS)
    got = {k: body[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in header.items() if k != "__metadata__"}
    assert kept == 2 and got == {k: v for k, v in KEYS.items() if ".mlp." in k}
    assert header["__metadata__"] == {"format": "pt"} and list(header)[1:] == [k for k in KEYS if ".mlp." in k]
    assert json.loads((tmp_path / "s" / ops.CONFIG).read_text())["target_modules"] == ["gate_proj", "up_proj", "down_proj"]


def test_strip_refuses_an_adapter_without_mlp_tensors(tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    ops.write(d / ops.WEIGHTS, {"x.self_attn.q.weight": {"dtype": "BF16", "shape": [1]}}, {"x.self_attn.q.weight": b"\0\0"})
    (d / ops.CONFIG).write_text("{}")
    with pytest.raises(ValueError, match="no `.mlp.`"):
        ops.strip_attention(d, tmp_path / "s")


def test_alpha_copy_changes_only_lora_alpha(tmp_path):
    src = adapter(tmp_path / "a")
    ops.with_alpha(src, tmp_path / "b", 16)
    assert (tmp_path / "b" / ops.WEIGHTS).read_bytes() == (src / ops.WEIGHTS).read_bytes()
    assert json.loads((tmp_path / "b" / ops.CONFIG).read_text()) == {"r": 32, "lora_alpha": 16,
                                                                    "target_modules": ["q_proj", "up_proj"]}

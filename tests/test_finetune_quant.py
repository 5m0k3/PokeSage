"""pokesage/finetune/quant.py (R12, plan 55 Task 6): AWQ W4A16 of the merged finetune. The calibration sample is pure
Python (Mac); the quantization itself runs in the T4 notebook on Qwen3.5-0.8B (torch + llm-compressor)."""
import collections
import json

import pytest

from pokesage.finetune import quant


def rows_file(tmp_path, counts):
    p = tmp_path / "train.jsonl"
    with p.open("w") as f:
        for part, n in counts.items():
            for i in range(n):
                f.write(json.dumps({"id": f"{part}-{i}", "part": part, "messages": [], "tools": None, "thinking": False}) + "\n")
    return p


def test_calib_rows_stratified(tmp_path):
    p = rows_file(tmp_path, {"C1": 7540, "C4": 2150, "C2": 1486, "C3": 835, "C5": 438})
    rows = quant.calib_rows(p, 512)
    c = collections.Counter(r["part"] for r in rows)
    assert len(rows) == 512 and len({r["id"] for r in rows}) == 512
    assert set(c) == {"C1", "C2", "C3", "C4", "C5"} and min(c.values()) >= 51     # every part, >= 10% floor
    assert c["C1"] > c["C4"] > c["C2"]                                             # otherwise proportional
    assert quant.calib_rows(p, 512) == rows                                       # seeded


def test_calib_rows_small_part_gives_all_it_has(tmp_path):
    rows = quant.calib_rows(rows_file(tmp_path, {"C1": 1000, "C5": 20}), 512)
    c = collections.Counter(r["part"] for r in rows)
    assert len(rows) == 512 and c["C5"] == 20


def test_ignore_list_keeps_deltanet_mtp_vision_head_float():
    assert {"re:.*linear_attn.*", "re:.*mtp.*", "re:.*visual.*", "re:.*lm_head"} <= set(quant.IGNORE)


def test_awq_small_model_roundtrip(tmp_path):
    """T4 notebook: Qwen3.5-0.8B through the real recipe; the saved checkpoint is compressed-tensors int4 on the MLPs
    and leaves the DeltaNet projections unquantized."""
    pytest.importorskip("llmcompressor")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU (T4 notebook)")
    from safetensors import safe_open
    data = tmp_path / "c.jsonl"
    data.write_text("".join(json.dumps({"id": f"r{i}", "part": f"C{1 + i % 5}", "thinking": False, "tools": None,
                                        "messages": [{"role": "user", "content": f"Dugtrio speed {i}?"},
                                                     {"role": "assistant", "content": "120"}]}) + "\n" for i in range(40)))
    out = tmp_path / "awq"
    quant.quantize("Qwen/Qwen3.5-0.8B", out, quant.calib_rows(data, 16), max_len=256, dtype="float16")
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["quantization_config"]["quant_method"] == "compressed-tensors"
    names = set()
    for f in out.glob("*.safetensors"):
        with safe_open(str(f), "pt") as s:
            names |= set(s.keys())
    assert any(".mlp." in n and n.endswith("weight_packed") for n in names)
    assert not any("linear_attn" in n and n.endswith("weight_packed") for n in names)

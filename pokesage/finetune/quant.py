"""AWQ W4A16 of the merged finetune (R12 #6, plan 55), for vLLM to serve as compressed-tensors.

Calibration: 512 Dataset C rows sampled across its parts (C1-C5, proportional with a 10% floor each), rendered with the
model's own chat template (tools, <think>, tool calls), not generic web text: 4-bit errors show first on our JSON and
tool-call tokens. Left in 16 bit: lm_head, embeddings, the vision tower, the MTP head and every Gated DeltaNet
(linear_attn) projection: small DeltaNet projections are not divisible by the group size and crashed vLLM in a
community Qwen3.5-9B export. Runs in .venv-quant (llmcompressor 0.12.0.3 = compressed-tensors 0.17.x, vLLM 0.34's).
    python -m pokesage.finetune.quant MERGED_DIR OUT_DIR [--rows 512 --data data/synth/c/final/train.jsonl]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

IGNORE = ["re:.*lm_head", "re:.*embed_tokens$", "re:.*visual.*", "re:.*mtp.*", "re:.*linear_attn.*"]
DATA = Path("data/synth/c/final/train.jsonl")


def calib_rows(path: Path, n: int, seed: int = 0) -> list[dict]:
    """n rows, every part present: each part gets max(10% of n, its share), capped at what it has; the largest
    parts give back the excess."""
    by = defaultdict(list)
    for line in Path(path).open():
        r = json.loads(line)
        by[r["part"]].append(r)
    total = sum(len(v) for v in by.values())
    want = {p: min(len(v), max(n // 10, round(n * len(v) / total))) for p, v in by.items()}
    for p in sorted(by, key=lambda p: -len(by[p])):   # fix the sum on the biggest parts
        diff = n - sum(want.values())
        if diff == 0:
            break
        want[p] = max(min(n // 10, len(by[p])), min(len(by[p]), want[p] + diff))
    rng = random.Random(seed)
    return [r for p in sorted(by) for r in rng.sample(by[p], want[p])]


def quantize(merged: str | Path, out: Path, rows: list[dict], max_len: int = 2048, dtype: str = "bfloat16") -> None:
    import torch
    import transformers
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    # the transform modifier itself: llmcompressor.modifiers.awq is 0.12's backwards-compatibility shim, whose
    # AWQModifier() returns [transform, an EMPTY QuantizationModifier] ("requires that quantization fields be
    # specified": R12 T4 check run 2)
    from llmcompressor.modifiers.transform.awq import AWQModifier

    tok = transformers.AutoTokenizer.from_pretrained(str(merged))
    arch = transformers.AutoConfig.from_pretrained(str(merged)).architectures[0]
    # on the CPU: oneshot's sequential pipeline onloads one decoder layer at a time to the GPU (llm-compressor 0.12.0
    # docs, "Sequential Onloading" / "Model Loading": device_map=None). device_map="auto" put the whole 9B on the GPU
    # first and calibration ran out of the L40S's 45 GB (R12 step 15, 2026-12-07)
    model = getattr(transformers, arch).from_pretrained(str(merged), dtype=getattr(torch, dtype), device_map=None)
    text = [tok.apply_chat_template(r["messages"], tools=r.get("tools"), tokenize=False,
                                    enable_thinking=bool(r.get("thinking"))) for r in rows]
    ds = Dataset.from_dict({"text": text}).map(
        lambda s: tok(s["text"], max_length=max_len, truncation=True, add_special_tokens=False), remove_columns=["text"])
    recipe = [AWQModifier(), QuantizationModifier(targets=["Linear"], scheme="W4A16", ignore=IGNORE)]
    oneshot(model=model, tokenizer=tok, dataset=ds, recipe=recipe, max_seq_length=max_len,
            num_calibration_samples=len(rows))
    model.save_pretrained(str(out), save_compressed=True)
    tok.save_pretrained(str(out))
    src = Path(merged)
    if src.is_dir():   # chat template, processor and generation files as the merged model has them
        for f in src.iterdir():
            if f.is_file() and not f.name.endswith((".safetensors", ".index.json")) and not (out / f.name).exists():
                shutil.copy2(f, out / f.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("merged", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--max-len", type=int, default=2048)
    a = ap.parse_args()
    quantize(a.merged, a.out, calib_rows(a.data, a.rows), a.max_len)
    print(f"awq: {a.rows} calibration rows -> {a.out}")

"""Merge a LoRA adapter into the base model on CPU, into a folder vLLM serves like any model (R12: the base for the
FP8, AWQ and MTP arms). Two checks (plan 55): the merge added exactly α/r × B·A to a sampled layer (an α copy applied
once), and Qwen3.5's MTP head, which save_pretrained drops, is copied back from the base (count and config must match).

    python -m pokesage.finetune.merge ADAPTER_DIR OUT_DIR [--base Qwen/Qwen3.5-9B --revision SHA]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
from pathlib import Path

from pokesage.finetune import adapter_ops as ops

MTP = re.compile(r"(^|\.)mtp\.")   # Qwen3.5's multi-token-prediction head (the MTP draft for speculative decoding)
INDEX = "model.safetensors.index.json"

WEIGHTS = (".safetensors", ".bin", ".pt", ".pth", ".index.json")   # the merged model writes its own index


def merge(base: str, adapter: Path, out: Path, revision: str | None = None, dtype: str = "bfloat16") -> None:
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    # the base's own class (Qwen3_5ForConditionalGeneration), so the vision tower is saved too and vLLM loads it as-is
    arch = transformers.AutoConfig.from_pretrained(base, revision=revision).architectures[0]
    model = getattr(transformers, arch).from_pretrained(base, revision=revision, dtype=getattr(torch, dtype),
                                                        device_map="cpu")
    model = PeftModel.from_pretrained(model, str(adapter))
    # one LoRA-wrapped layer's base weight before the merge: if it is unchanged after, the adapter never loaded
    layer = next(n.rsplit(".lora_A", 1)[0] for n, _ in model.named_modules() if n.endswith(".lora_A"))
    mod = model.get_submodule(layer)
    before = mod.base_layer.weight.detach().clone()
    A, B = mod.lora_A["default"].weight.detach().float(), mod.lora_B["default"].weight.detach().float()
    cfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]   # from the config, not PEFT's own scaling: an α copy must apply α / r once
    model = model.merge_and_unload()
    after = model.get_submodule(layer.split("base_model.model.", 1)[1]).weight
    if torch.equal(before, after):
        raise RuntimeError(f"merge changed nothing in {layer}: the adapter at {adapter} did not apply")
    ratio = alpha_check(before, after, A, B, scale)
    if abs(ratio - 1) > 0.05:   # 2.0 = α applied twice, 0.5 = once too few (R12 feedback: the α 16 config copy)
        raise RuntimeError(f"merge applied {ratio:.3f}x the adapter's α/r = {scale} in {layer}")
    print(f"alpha check: {layer} got {ratio:.4f} x (α/r = {scale})")
    model.save_pretrained(out)
    # tokenizer, chat template, processor and generation files as the base has them (never its weights or config)
    src = Path(base) if Path(base).is_dir() else Path(snapshot_download(base, revision=revision,
                                                                        ignore_patterns=[f"*{w}" for w in WEIGHTS]))
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(WEIGHTS) and not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
    full = Path(base) if Path(base).is_dir() else Path(snapshot_download(base, revision=revision,
                                                                         allow_patterns=["*.safetensors", "*.json"]))
    if mtp_names(full):   # Qwen3.5's checkpoint has the MTP head; save_pretrained dropped it: put it back (count checked)
        print(f"mtp: copied {copy_mtp(full, out)} tensors from the base")


def alpha_check(base_w, merged_w, A, B, scale: float) -> float:
    """How many times scale·B·A the merge added to one weight: the least-squares fit of (merged − base) on scale·B·A,
    in fp32. 1.0 = right; robust to bf16 rounding of the merged weight, which is about the size of the update itself."""
    d = (merged_w.float() - base_w.float()).flatten()
    u = (scale * (B.float() @ A.float())).flatten()
    return float(d @ u / (u @ u))


def _mtp_config_keys(cfg, path=()):
    for k, v in (cfg.items() if isinstance(cfg, dict) else ()):
        if "mtp" in k and not isinstance(v, dict):
            yield (*path, k), v
        yield from _mtp_config_keys(v, (*path, k))


def _weight_map(d: Path) -> dict[str, str]:
    """name -> shard file of a checkpoint folder: its index, or the one model.safetensors' header."""
    if (d / INDEX).exists():
        return json.loads((d / INDEX).read_text())["weight_map"]
    return {k: "model.safetensors" for k in ops.read(d / "model.safetensors")[0] if k != "__metadata__"}


def mtp_names(base_dir: Path) -> list[str]:
    """The base checkpoint's mtp.* tensors (none: a model saved by transformers, e.g. a test's tiny one)."""
    return sorted(k for k in _weight_map(base_dir) if MTP.search(k))


def copy_mtp(base_dir: Path, out: Path) -> int:
    """Put the base checkpoint's MTP head into a merged folder: save_pretrained drops it (the model class has no MTP
    submodule; R12 feedback, seen in llm-compressor's oneshot too). The mtp.* tensors are copied byte for byte into
    out/model-mtp.safetensors and indexed; config keys naming mtp are restored from the base and must then match.
    Returns how many tensors were copied (must be the base's count, never 0)."""
    wm = _weight_map(base_dir)
    names = sorted(k for k in wm if MTP.search(k))
    if not names:
        raise ValueError(f"{base_dir}: no mtp.* tensors in the base index")
    header, tensors = {}, {}
    for f in sorted({wm[k] for k in names}):
        with open(base_dir / f, "rb") as fh:   # seek to each tensor: a shard is gigabytes
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
            for k in (k for k in names if wm[k] == f):
                a, b = h[k]["data_offsets"]
                fh.seek(8 + n + a)
                header[k], tensors[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"]}, fh.read(b - a)
    ops.write(out / "model-mtp.safetensors", header, tensors)
    idx_path = out / INDEX
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"metadata": {}, "weight_map": _weight_map(out)}
    idx["weight_map"].update({k: "model-mtp.safetensors" for k in names})
    idx_path.write_text(json.dumps(idx, indent=2))
    base_cfg, out_cfg = json.loads((base_dir / "config.json").read_text()), json.loads((out / "config.json").read_text())
    for path, v in _mtp_config_keys(base_cfg):
        node = out_cfg
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node.setdefault(path[-1], v)   # restored when dropped; a different value is a real mismatch
        if node[path[-1]] != v:
            raise ValueError(f"merged config {'.'.join(path)} = {node[path[-1]]}, base has {v}")
    (out / "config.json").write_text(json.dumps(out_cfg, indent=2))
    copied = sum(1 for k in ops.read(out / "model-mtp.safetensors")[0] if k != "__metadata__")
    if copied != len(names):
        raise ValueError(f"copied {copied} mtp tensors, the base has {len(names)}")
    return copied


if __name__ == "__main__":
    from pokesage import settings

    cfg = settings.load("finetune")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("adapter", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--base", default=cfg.base_model)
    ap.add_argument("--revision", default=cfg.revision)
    a = ap.parse_args()
    merge(a.base, a.adapter, a.out, a.revision)

"""LoRA adapter copies for R8 (plan 46 §6): the attention-stripped arm and the α variants of a snapshot.

Pure Python over the safetensors format (8-byte little-endian header length, a JSON header of name -> dtype, shape and
byte range, then the tensor bytes), so it runs anywhere without torch. Promoted from Phase 2's temp_files/scripts/m7
p2_salvage.sh (strip) and p2_mlptrain.sh (α copy): needed a second time, so integral with a test (CLAUDE.md).
    python -m pokesage.finetune.adapter_ops strip SRC_DIR DST_DIR
    python -m pokesage.finetune.adapter_ops alpha SRC_DIR DST_DIR ALPHA
"""
from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"
MLP = ["gate_proj", "up_proj", "down_proj"]


def read(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8:8 + n]), raw[8 + n:]


def write(path: Path, header: dict, tensors: dict[str, bytes]) -> None:
    """header: name -> {dtype, shape} (plus `__metadata__`); offsets are recomputed contiguous in header order."""
    out, data, pos = {}, [], 0
    for k, v in header.items():
        if k == "__metadata__":
            out[k] = v
            continue
        b = tensors[k]
        out[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [pos, pos + len(b)]}
        data.append(b)
        pos += len(b)
    h = json.dumps(out, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)   # the format pads the header to 8 bytes
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(data))


def strip_attention(src: Path, dst: Path) -> int:
    """dst = src's adapter with only the MLP LoRA tensors (`.mlp.`): the E-fork's third arm, all layers trained,
    served as MLP-only. Returns how many tensors were kept."""
    header, body = read(src / WEIGHTS)
    keep = {k: v for k, v in header.items() if k == "__metadata__" or ".mlp." in k}
    tensors = {k: body[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in keep.items() if k != "__metadata__"}
    if not tensors:
        raise ValueError(f"{src}: no `.mlp.` tensors to keep")
    dst.mkdir(parents=True, exist_ok=True)
    write(dst / WEIGHTS, keep, tensors)
    cfg = json.loads((src / CONFIG).read_text())
    cfg["target_modules"] = MLP
    (dst / CONFIG).write_text(json.dumps(cfg, indent=2))
    return len(tensors)


def with_alpha(src: Path, dst: Path, alpha: int) -> None:
    """dst = src with lora_alpha changed (the E15 α 24 / 16 copies): same weights, the update scaled by alpha / r."""
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / WEIGHTS, dst / WEIGHTS)
    cfg = json.loads((src / CONFIG).read_text())
    cfg["lora_alpha"] = alpha
    (dst / CONFIG).write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "strip":
        print(f"kept {strip_attention(Path(a[0]), Path(a[1]))} MLP tensors -> {a[1]}")
    elif cmd == "alpha":
        with_alpha(Path(a[0]), Path(a[1]), int(a[2]))
    else:
        raise SystemExit(__doc__)

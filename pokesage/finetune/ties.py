"""TIES merge of two LoRA adapters into one (R12 #5, plan 55): R8's all-layer adapter (tool use) plus Phase 2's MLP
knowledge, without PEFT's add_weighted_adapter (its own LoRA paths merge A and B separately or need matching targets).

Per MLP module present in both: each adapter's full update ΔW = (α/r)·B·A is weighted, trimmed to its largest
`density` share of magnitudes, each entry's sign is elected by the weighted sum, the agreeing values are averaged
(TIES, Yadav et al. 2023; PEFT's ties definition), and the result is compressed back to rank `rank` by randomized SVD.
R8's other modules are copied exactly: zero-padded to `rank` with α/r folded into B. Every module then has one rank and
α = rank (scale 1), which vLLM needs (serve with --max-lora-rank ≥ rank).
    python -m pokesage.finetune.ties R8_DIR P2_DIR OUT_DIR --w-p2 0.5 [--w-r8 1.0 --density 0.2 --rank 64]
Torch on CPU (the train venv); tested in tests/test_finetune_ties.py on the T4 notebook.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"


def ties_delta(deltas: list, weights: list[float], density: float):
    import torch
    trimmed = []
    for w, d in zip(weights, deltas):
        d = w * d.float()
        k = int(round(density * d.numel()))
        if 0 < k < d.numel():   # keep the k largest magnitudes
            cut = d.abs().flatten().kthvalue(d.numel() - k).values
            d = torch.where(d.abs() > cut, d, torch.zeros_like(d))
        trimmed.append(d)
    s = torch.stack(trimmed)
    agree = (torch.sign(s) == torch.sign(s.sum(0))) & (s != 0)
    return (s * agree).sum(0) / agree.sum(0).clamp(min=1)


def to_lora(delta, rank: int):
    """(A, B) with B @ A ≈ delta, rank `rank`: randomized SVD in fp32, singular values split evenly."""
    import torch
    U, S, V = torch.svd_lowrank(delta.float(), q=min(rank + 8, *delta.shape), niter=4)
    root = S[:rank].sqrt()
    return (V[:, :rank] * root).T.contiguous(), (U[:, :rank] * root).contiguous()


def merge_dirs(r8: Path, p2: Path, out: Path, w_r8: float, w_p2: float, density: float, rank: int) -> int:
    import torch
    from safetensors.torch import load_file, save_file
    c8, c2 = json.loads((r8 / CONFIG).read_text()), json.loads((p2 / CONFIG).read_text())
    s8, s2 = c8["lora_alpha"] / c8["r"], c2["lora_alpha"] / c2["r"]
    t8, t2 = load_file(str(r8 / WEIGHTS)), load_file(str(p2 / WEIGHTS))
    mods8 = {k[:-len(".lora_A.weight")] for k in t8 if k.endswith(".lora_A.weight")}
    mods2 = {k[:-len(".lora_A.weight")] for k in t2 if k.endswith(".lora_A.weight")}
    if extra := mods2 - mods8:
        raise ValueError(f"{len(extra)} Phase 2 modules not in R8, e.g. {sorted(extra)[0]}")
    dtype, out_t, merged = t8[next(iter(t8))].dtype, {}, 0
    for m in sorted(mods8):
        A8, B8 = t8[f"{m}.lora_A.weight"].float(), t8[f"{m}.lora_B.weight"].float()
        if m in mods2:
            d2 = s2 * t2[f"{m}.lora_B.weight"].float() @ t2[f"{m}.lora_A.weight"].float()
            A, B = to_lora(ties_delta([s8 * B8 @ A8, d2], [w_r8, w_p2], density), rank)
            merged += 1
        else:   # exact copy, padded: B' A' = (α/r)·B·A
            A, B = torch.zeros(rank, A8.shape[1]), torch.zeros(B8.shape[0], rank)
            A[:A8.shape[0]], B[:, :B8.shape[1]] = A8, s8 * B8
        out_t[f"{m}.lora_A.weight"], out_t[f"{m}.lora_B.weight"] = A.to(dtype), B.to(dtype)
    out.mkdir(parents=True, exist_ok=True)
    save_file(out_t, str(out / WEIGHTS))
    cfg = {**c8, "r": rank, "lora_alpha": rank, "rank_pattern": {}, "alpha_pattern": {}}
    cfg["ties"] = {"r8": str(r8), "p2": str(p2), "w_r8": w_r8, "w_p2": w_p2, "density": density, "merged_modules": merged}
    (out / CONFIG).write_text(json.dumps(cfg, indent=2))
    return merged


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("r8", type=Path)
    ap.add_argument("p2", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--w-p2", type=float, required=True)
    ap.add_argument("--w-r8", type=float, default=1.0)
    ap.add_argument("--density", type=float, default=0.2)
    ap.add_argument("--rank", type=int, default=64)
    a = ap.parse_args()
    print(f"ties: {merge_dirs(a.r8, a.p2, a.out, a.w_r8, a.w_p2, a.density, a.rank)} MLP modules merged -> {a.out}")

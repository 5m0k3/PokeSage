"""The fake box's venv python: the Mac's python on the box's own code, with what can't run on a Mac stubbed.
serve: the retrieval index self-check (78 s here, tested on its own) is recorded and skipped.
train: `-m pokesage.finetune.train --run R` writes what train.py leaves (metrics, checkpoints, prepared rows, final/);
`-m pokesage.finetune.merge SRC DST` makes DST (torch training and merging are tested on Colab)."""
import os
import runpy
import sys
from pathlib import Path

kind, args = sys.argv[1], sys.argv[2:]
calls = os.environ.get("FAKEBOX_CALLS")
mod = args[1] if len(args) > 1 and args[0] == "-m" else None
if calls:
    with open(calls, "a") as f:
        f.write(f"{kind}-python {' '.join(args)}\n")
if mod == "pokesage.retrieval.bench":
    sys.exit(0)
if args[:1] == ["-c"] and "flashinfer" in args[1]:   # setup's FlashInfer sampler build (needs CUDA): FAKEBOX_FLASHINFER=fail
    sys.exit(1 if os.environ.get("FAKEBOX_FLASHINFER") == "fail" else 0)
if kind == "train" and mod == "pokesage.finetune.train":
    # what train.py leaves (plans 26, 48): its loaded-model line, prepared rows, a loss line every logging step, val
    # losses and a checkpoint every save step, adapters/step-N with --keep-adapters, final/ unless --stop-at ends it first.
    # Knobs: FAKEBOX_OOM (comma list of --max-batch-tokens that run out of memory), FAKEBOX_NAN (step whose loss is NaN),
    # FAKEBOX_CONV1D_SPEED (tok/s factor when the causal-conv1d kernel is on PYTHONPATH; default 1.2)
    import json
    opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d
    run, steps, save = opt("--run"), int(opt("--max-steps", 390)), int(opt("--save-steps", 65))
    stop, log_every = int(opt("--stop-at", 0)) or steps, int(opt("--logging-steps", 10))
    mlp = opt("--targets") == "mlp"
    d = Path(opt("--out") or f"runs/finetune/{run}")
    # an entry "32768" runs out of memory without --max-len; "32768/24576" also with it (E13's fallback fails too)
    budget = f"{opt('--max-batch-tokens')}" + (f"/{opt('--max-len')}" if "--max-len" in args else "")
    if budget in os.environ.get("FAKEBOX_OOM", "").split(","):
        sys.exit("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 13.50 GiB")
    print("loaded Qwen3_5ForConditionalGeneration from Qwen/Qwen3.5-9B "
          "(want Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a)")
    d.mkdir(parents=True, exist_ok=True)
    first = 1
    if "--resume" in args:
        done = [int(c.name.split("-")[1]) for c in d.glob("checkpoint-*")]
        first = max(done, default=0) + 1
    (d / "train.prepared.jsonl").write_text("".join(json.dumps({"id": f"r{i}", "input_ids": [1, 2, 3, 4],
                                                                "labels": [-100, -100, 3, 4], "tier": "L3"}) + "\n" for i in range(20)))
    speed = 2000.0 * (float(os.environ.get("FAKEBOX_CONV1D_SPEED", 1.2)) if "conv1d" in os.environ.get("PYTHONPATH", "") else 1)
    names = ["mlp.down_proj"] + ([] if mlp else ["self_attn.q_proj", "linear_attn.in_proj_qkv"])
    def adapter(dst):
        dst.mkdir(parents=True, exist_ok=True)
        hdr = {f"base_model.model.model.layers.0.{n}.lora_A.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}
               for i, n in enumerate(names)}
        raw = json.dumps(hdr).encode()
        (dst / "adapter_model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0\0" * len(names))
        (dst / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 32, "peft_type": "LORA",
            "target_modules": ["gate_proj", "up_proj", "down_proj"] + ([] if mlp else ["q_proj", "in_proj_qkv"])}))
    with open(d / "train_metrics.jsonl", "a") as f:
        for s in range(first, min(stop, steps) + 1):
            if s == int(os.environ.get("FAKEBOX_NAN", 0)):
                f.write(json.dumps({"step": s, "loss": float("nan")}) + "\n")
                sys.exit("loss is NaN at step %d: stopping (train.py should_stop)" % s)
            if s % log_every == 0 or s == steps:
                f.write(json.dumps({"step": s, "loss": round(0.5 + 1 / s, 4), "tokens_per_s": speed}) + "\n")
            if s % save == 0 or s == steps or s == stop:   # --stop-at saves its step (train.py's StopAt callback)
                f.write(json.dumps({"step": s, "eval_all_loss": 0.6, "eval_l12_loss": 0.5, "eval_l34_loss": 0.7}) + "\n")
                (d / f"checkpoint-{s}").mkdir(exist_ok=True)
                (d / f"checkpoint-{s}" / "trainer_state.json").write_text(json.dumps({"global_step": s}))
                (d / f"checkpoint-{s}" / "optimizer.pt").write_text("fake optimizer state")
                if "--keep-adapters" in args:
                    adapter(d / "adapters" / f"step-{s}")
    (d / "run_config.json").write_text(json.dumps({"argv": args}))
    if stop < steps:
        print(f"stopped at step {stop}; resume with --resume")
        sys.exit(0)
    adapter(d / "final")
    sys.exit(0)
if args[:1] and args[0].endswith(("ops/e13.py", "ops/gpu_check.py")) and args[1:2] in (["kernel"], []):
    # plan 51: the GPU speed check and the DeltaNet kernel check need CUDA; their verdicts run on fake numbers.
    # FAKEBOX_TFLOPS (default 180), FAKEBOX_GPU_SLOW (slowdown samples, 0), FAKEBOX_DELTANET (kernel module)
    sys.path.insert(0, str(Path(args[0]).parent))
    if args[0].endswith("gpu_check.py"):
        import gpu_check
        sys.exit(gpu_check.main(lambda: (float(os.environ.get("FAKEBOX_TFLOPS", 180)),
                                         int(os.environ.get("FAKEBOX_GPU_SLOW", 0)), 8)))
    import e13
    e13.kernel(lambda: os.environ.get("FAKEBOX_DELTANET", "fla.ops.gated_delta_rule.chunk"))
    sys.exit(0)
if kind == "train" and args[:1] and args[0].endswith("ops/e13.py") and args[1:2] == ["preflight"]:
    # E13's preflight needs torch (run on Colab and the box): FAKEBOX_PREFLIGHT=fail
    print("E13 preflight on 32 rows (fake): " + ("FAIL" if os.environ.get("FAKEBOX_PREFLIGHT") == "fail" else "PASS"))
    sys.exit(1 if os.environ.get("FAKEBOX_PREFLIGHT") == "fail" else 0)
if kind == "train" and mod == "pokesage.finetune.merge":
    if os.environ.get("FAKEBOX_ALPHA") == "bad":   # R12: merge.py's α check (an α copy applied twice)
        sys.exit("RuntimeError: merge applied 2.000x the adapter's α/r = 0.5 in base_model.model.model.layers.0.mlp.down_proj")
    Path(args[3]).mkdir(parents=True, exist_ok=True)
    (Path(args[3]) / "model.safetensors").write_text("fake merged")
    print("alpha check: ... got 1.0000 x (α/r = 0.5)\nmtp: copied 15 tensors from the base")
    sys.exit(0)
if kind == "train" and mod == "pokesage.finetune.ties":   # R12 TIES (torch: tested on Colab): an adapter folder, rank 64
    import json
    out = Path(args[4])
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    (out / "adapter_config.json").write_text(json.dumps({"r": 64, "lora_alpha": 64, "peft_type": "LORA"}))
    sys.exit(0)
if kind == "quant":   # R12 AWQ venv (llm-compressor needs CUDA): FAKEBOX_AWQ=fail
    if args[:1] == ["-c"]:
        sys.exit(0)
    if mod == "pokesage.finetune.quant":
        if os.environ.get("FAKEBOX_AWQ") == "fail":
            sys.exit("torch.OutOfMemoryError: CUDA out of memory during AWQ calibration (fake)")
        import json
        out = Path(args[3])
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "compressed-tensors"}}))
        (out / "model.safetensors").write_text("fake awq")
        sys.exit(0)
if mod:
    sys.argv = [mod, *args[2:]]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)
elif args and args[0] == "-c":
    sys.argv = ["-c", *args[2:]]
    exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})
else:
    os.execv(sys.executable, [sys.executable, *args])

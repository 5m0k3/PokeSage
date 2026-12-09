"""R8 02_prep (plan 51): is this GPU fast enough to train on? 15 s of bf16 8192^2 matrix multiplies in the serve venv,
with nvidia-smi's thermal / hardware slowdown flags sampled every 2 s. A slow or power-capped L40S used to show only at
the tripwire's smoke, after hours of training on it (F77). Promoted from temp_files/scripts/m7/p2_host_check.sh (its
second use). Exit 1 below GPU_MIN_TFLOPS (default 145 = 80% of Phase 2's measured 180 at the 350 W cap, FT_book.md) or
on any slowdown sample. Run it before anything else uses the GPU (prep_step does), or the number reads low.
Usage: $SERVE_PY scripts/m7/ops/gpu_check.py"""
import os
import subprocess
import sys
import time

FLAGS = "clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_slowdown"


def measure(seconds: float = 15.0) -> tuple[float, int, int]:
    """(TFLOPS, samples with a slowdown flag active, samples) from a bf16 GEMM loop on cuda:0."""
    import torch
    smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={FLAGS}", "--format=csv,noheader", "-l", "2"],
                           stdout=subprocess.PIPE, text=True)
    n = 8192
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):   # warm-up: cuBLAS picks its kernel
        a @ b
    torch.cuda.synchronize()
    t, k = time.time(), 0
    while time.time() - t < seconds:
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        k += 10
    tflops = 2 * n ** 3 * k / (time.time() - t) / 1e12
    smi.terminate()
    lines = [ln for ln in smi.communicate()[0].splitlines() if ln.strip()]
    slow = sum("Active" in ln.replace("Not Active", "") for ln in lines)   # "Not Active" contains "Active" (Phase 1 bug)
    return tflops, slow, len(lines)


def verdict(tflops: float, slow: int, samples: int, floor: float) -> tuple[bool, str]:
    ok = tflops >= floor and slow == 0
    msg = f"GPU CHECK tflops={tflops:.0f} (floor {floor:.0f}) slowdown={slow}/{samples}"
    return ok, msg + ("" if ok else ": too slow or throttled for R8 training; rent another host (F77)")


def main(measure=measure) -> int:
    ok, msg = verdict(*measure(), float(os.environ.get("GPU_MIN_TFLOPS", 145)))
    print(msg, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

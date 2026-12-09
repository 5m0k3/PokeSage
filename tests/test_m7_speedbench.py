"""scripts/m7/ops/speedbench.py (R12, plan 55 Task 3): one-request decode and prefill speeds from vLLM's measured
per-request times, against the fake vLLM (25 ms per output token, 0.1 ms per uncached prompt token)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fakebox.fake_vllm import start

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "m7" / "ops" / "speedbench.py"


def run(tmp_path, port, *args):
    return subprocess.run([sys.executable, str(SCRIPT), *args, "--out", str(tmp_path / "speed")], capture_output=True,
                          text=True, env={**os.environ, "VLLM_URL": f"http://127.0.0.1:{port}"})


def test_speedbench_against_fake_vllm(tmp_path):
    p, port = start("serve", "Qwen/Qwen3.5-9B", "--port", "0", "--enable-per-request-metrics")
    try:
        r = run(tmp_path, port, "base", "--repeats", "2", "--burst48", "1")
    finally:
        p.kill()
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "speed" / "base.json").read_text())
    assert res["model"] == "Qwen/Qwen3.5-9B"
    assert all(v == pytest.approx(40.0) for v in res["decode"].values()) and set(res["decode"]) == {"1k", "8k", "32k"}
    assert all(v == pytest.approx(10_000, rel=0.02) for v in res["prefill"].values())
    assert res["mean_itl_ms"]["8k"] == 25.0 and res["burst48_gen_tok_s"] > 0


def test_speedbench_refuses_a_server_without_metrics(tmp_path):
    p, port = start("serve", "Qwen/Qwen3.5-9B", "--port", "0")
    try:
        r = run(tmp_path, port, "base", "--repeats", "1")
        burst = run(tmp_path, port, "base-nometrics", "--burst-only", "--burst48", "1")
    finally:
        p.kill()
    assert r.returncode == 2 and "per-request metrics" in r.stderr
    assert burst.returncode == 0 and json.loads((tmp_path / "speed" / "base-nometrics.json").read_text())["decode"] == {}

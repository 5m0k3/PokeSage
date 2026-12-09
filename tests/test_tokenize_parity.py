"""E12 (plan 46, R7 step 04): scripts/m7/ops/tokenize_parity.py against the strict fake vLLM's /tokenize."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fakebox.fake_vllm import start

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/synth/c/final/train.jsonl"
pytestmark = pytest.mark.skipif(not TRAIN.exists() or not (ROOT / "data/models/qwen3_5_tokenizer/tokenizer.json").exists(),
                                reason="needs Dataset C (R5) and the Mac tokenizer file")


def parity(port: int, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts/m7/ops/tokenize_parity.py"), "--tokenizer", "mac", "--n", "1",
                           "--url", f"http://127.0.0.1:{port}", *extra], capture_output=True, text=True,
                          env={**os.environ, "VLLM_API_KEY": "k"}, timeout=600)


def test_every_shape_matches_the_server():
    p, port = start("serve", "Qwen/Qwen3.5-9B", "--port", "0", env={"VLLM_API_KEY": "k"})
    try:
        r = parity(port)
    finally:
        p.kill()
    assert r.returncode == 0 and "VERDICT PASS" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    seen = int(r.stdout.split("E12 tokenize parity: ")[1].split("/")[1].split()[0])
    assert seen >= 23   # one row per part x shape x mode (23 groups), every supervised turn


def test_a_refusing_server_fails_e12():
    p, port = start("serve", "some/other-model", "--port", "0", env={"VLLM_API_KEY": "k"})   # base not served: 404
    try:
        r = parity(port)
    finally:
        p.kill()
    assert r.returncode == 1 and "VERDICT FAIL" in r.stdout and "server 404" in r.stdout

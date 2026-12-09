"""Every agent system, thinking on and off, runs `eval run` as bench.sh starts it, against the strict fake vLLM on
:8000 and a fake embedder on :8089 (configs/llm.yaml and retrieval_qwen.yaml fix those ports). Any request the real
vLLM would reject fails here, on the Mac, instead of on the box (plan 22, task 3; 2026-11-22: every S2a row, HTTP 400).
"""
import json
import socket
import subprocess
import sys

import pytest

from fakebox.fake_vllm import start

AGENT = {"on": {"base": "pokesage-agent-vllm"},   # bench.sh agent(): thinking on is the alias as it is
         "off": {"base": "pokesage-agent-vllm", "thinking": False, "max_tokens": 4096,
                 "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}}
# runs go to tmp, not the repo's runs/; FAKE_OLD_NOTE puts back the pre-975f611 trailing schema note (regression check)
RUN = """import sys, pokesage.tracing as t; from pathlib import Path; t.PROJECT_ROOT = Path(sys.argv[1])
import os
if os.environ.get("FAKE_OLD_NOTE"):
    from pokesage.llm import client
    client._system_note = lambda m, note: [*m, {"role": "system", "content": note}]
from pokesage.eval.__main__ import main; sys.argv = ["eval", *sys.argv[2:]]; main()"""


def busy(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    if busy(8000) or busy(8089):
        pytest.skip("port 8000 or 8089 in use: the fake vLLM/embedder need them (configs fix the ports)")
    log = tmp_path_factory.mktemp("fake") / "requests.jsonl"
    v, _ = start("serve", "Qwen/Qwen3.5-9B", "--port", "8000", "--max-model-len", "73728", env={"FAKE_VLLM_LOG": str(log)})
    e, _ = start("--embedding", "--port", "8089")
    yield log
    v.kill(), e.kill()


def eval_run(tmp_path, system, think, **env):
    r = subprocess.run([sys.executable, "-c", RUN, str(tmp_path), "run", "--system", system, "--split", "dev",
                        "--limit", "2", "--no-grade", "--retrieval-config", "configs/retrieval_qwen.yaml",
                        "--workers", "2", "--agent", json.dumps(AGENT[think])],
                       capture_output=True, text=True, env={**__import__("os").environ, **env}, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads((tmp_path / "runs" / r.stdout.strip().splitlines()[-1].split("/")[-1] / "manifest.json").read_text())


@pytest.mark.parametrize("think", ["on", "off"])
@pytest.mark.parametrize("system", ["s0", "naive_rag", "s2a", "s2"])
@pytest.mark.needs_data("data/index/lancedb", "data/eval/v3/dev.jsonl")
def test_every_system_runs_clean_on_vllm(servers, tmp_path, system, think):
    before = len(servers.read_text().splitlines()) if servers.exists() else 0
    m = eval_run(tmp_path, system, think)
    reqs = [json.loads(l) for l in servers.read_text().splitlines()[before:]]
    assert m["totals"]["finished"] == 2 and m["totals"]["errors"] == 0, m["totals"]
    assert reqs and all(r["status"] == 200 for r in reqs), [r for r in reqs if r["status"] != 200][:3]
    assert all(r["thinking"] == (think == "on") for r in reqs)
    if system in ("s2a", "s2"):
        assert any(r["tools"] for r in reqs)
    if system == "s2a":
        assert any(r["tools"] and r["schema"] for r in reqs)   # the shape that broke on the box


@pytest.mark.needs_data("data/index/lancedb", "data/eval/v3/dev.jsonl")
def test_regression_trailing_system_note_fails_the_run(servers, tmp_path):
    m = eval_run(tmp_path, "s2a", "on", FAKE_OLD_NOTE="1")
    assert m["totals"]["errors"] == 2


def test_fake_vllm_queues_connections_like_uvicorn():
    # Colab Linux gate, 2026-11-23: with http.server's default backlog (5), Linux reset some of load80.py's 48
    # simultaneous requests; the Mac tolerated it, so only the Linux gate shows a regression of this line
    from fakebox.fake_vllm import Server
    assert Server.request_queue_size >= 2048 and Server.daemon_threads

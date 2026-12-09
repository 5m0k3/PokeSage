"""The fake box (plan 22, task 7): a copy of the repo's code in a temp folder, laid out like /workspace/pokesage on a
vast.ai host, with fake programs on PATH for everything outside our code (tests/fakebox/bin: nvidia-smi, rclone with
a local folder as Drive, vastai, uv, curl, ...) and the strict fake vLLM (fake_vllm.py) where vLLM would be. The real
setup.sh -> m7.sh -> serve.sh/bench.sh -> eval run -> agents path runs on it. Knobs (env): FAKEBOX_GPU, FAKEBOX_NET,
FAKEBOX_RCLONE, FAKEBOX_SHA, FAKEBOX_HF, and FAKE_VLLM_FAULTS (a JSON file: Box.faults(...))."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAKEBIN = Path(__file__).parent / "bin"
GNUBIN = Path("/opt/homebrew/opt/coreutils/libexec/gnubin")   # the box's GNU stat/date on a Mac (brew coreutils)
# data/ paths the box writes: real copies (MBs); everything else is a symlink. Not all of data/cache: 2.1 GB per box
# filled the Mac's disk (plan 22); only the judge cache in it is written.
WRITTEN = {"cache/judge_verdicts.jsonl", "index/queries", "eval/v3/baseline.json"}   # baseline: the bundle carries the Mac's
# every program outside our code must resolve to a fake, or the box would reach the real world: before HOME was set,
# the Mac's own uvx (~/.local/bin, first on env.sh's PATH) started the real 19 GB model download (2026-11-22)
SEALED = "uv uvx rclone vastai nvidia-smi nvcc curl sha256sum ldd setsid df tmux"
TESTS = ["conftest.py", "data_deps.py", "test_box_env.py", "fakebox", "fixtures"]   # the box's own suite (box_checks): small and fast; conftest imports data_deps


def _overlay(src: Path, dst: Path, rel: str = "") -> None:
    """dst mirrors src: symlinks for read-only data, real folders down to anything written (the policy stop file in
    data/synth must never reach the real repo), real copies of WRITTEN."""
    dst.mkdir(parents=True, exist_ok=True)
    for c in src.iterdir():
        r = f"{rel}{c.name}"
        if r in WRITTEN:
            (shutil.copytree if c.is_dir() else shutil.copy2)(c, dst / c.name)
        elif c.is_dir() and (r == "synth" or any(w.startswith(r + "/") for w in WRITTEN)):
            _overlay(c, dst / c.name, r + "/")
        else:
            (dst / c.name).symlink_to(c)


class Box:
    def __init__(self, tmp: Path, drive: Path, **knobs: str):
        self.ws, self.root, self.drive = tmp, tmp / "pokesage", drive
        self.calls_file = tmp / "calls"
        r = self.root
        ign = shutil.ignore_patterns("__pycache__", "node_modules", "*.pyc")
        for d in ("scripts", "configs", "pokesage"):
            shutil.copytree(REPO / d, r / d, ignore=ign)
        (r / "pokesage/tools/node/node_modules").symlink_to(REPO / "pokesage/tools/node/node_modules")
        (r / "tests").mkdir()
        for f in TESTS:
            src = REPO / "tests" / f
            shutil.copytree(src, r / "tests" / f, ignore=ign) if src.is_dir() else shutil.copy(src, r / "tests" / f)
        (r / "docs").mkdir()
        if (REPO / "docs/gpu_runbook.md").exists():
            shutil.copy(REPO / "docs/gpu_runbook.md", r / "docs")
        _overlay(REPO / "data", r / "data")
        tools = r / ".m7tools"   # llama.cpp and Node: as if downloaded (the GGUF is left to setup's curl + sha check)
        _exe(tools / "llama/llama-server", f'#!/bin/sh\nexec "{sys.executable}" "{r}/tests/fakebox/fake_vllm.py" --embedding "$@"\n')
        (tools / "node/bin").mkdir(parents=True)
        if shutil.which("node"):
            (tools / "node/bin/node").symlink_to(shutil.which("node"))
        (tmp / "faults.json").write_text("{}")
        gnu = f"{GNUBIN}:" if GNUBIN.is_dir() and not os.environ.get("FAKEBOX_NO_SHIMS") else ""
        self.env = {**os.environ, "PATH": f"{FAKEBIN}:{gnu}{os.environ['PATH']}", "M7_DRIVE": "fakedrive:Pokesage/Files",
                    "FAKEBOX_DRIVE": str(drive), "FAKEBOX_CALLS": str(self.calls_file), "HOSTS_FILE": str(tmp / "hosts"), "FAKEBOX_PY": sys.executable,
                    "FAKE_VLLM_FAULTS": str(tmp / "faults.json"), "M7_ROOT": str(r), "M7_WS": str(tmp),
                    "HOME": str(tmp),   # env.sh puts ~/.local/bin first: the Mac's real uv lives there
                    "CONTAINER_ID": "1", "GRADE_LANE": "mac", "BENCH_PAR": "2", "M7_LIMIT": "2", "BENCH_STAGGER_S": "0", "GPU_SAMPLE_S": "0.2",
                    "WARM_S": "1", "WIN_S": "1",   # the time-boxed sweep (steps 07-09, 12): seconds, not 15 min
                    "PYTHONDONTWRITEBYTECODE": "1", **knobs}
        for k in ("M7_OUT", "M7_STATE", "PYTHONPATH"):
            self.env.pop(k, None)
        where = subprocess.run(["bash", "-c", f". scripts/m7/env.sh; for c in {SEALED}; do command -v $c || echo MISSING-$c; done"],
                               cwd=r, env=self.env, capture_output=True, text=True).stdout.split()
        leaks = [w for w in where if not w.startswith(str(FAKEBIN))]
        if leaks:
            raise RuntimeError(f"fake box not sealed: these resolve outside tests/fakebox/bin: {leaks}")

    def faults(self, **f) -> None:
        (self.ws / "faults.json").write_text(json.dumps(f))

    def sh(self, *args: str, timeout: float = 900, **env) -> subprocess.CompletedProcess:
        """Run a command from the box's repo root, as in the box's tmux; output also goes to runner.log."""
        r = subprocess.run(list(args), cwd=self.root, capture_output=True, text=True, timeout=timeout,
                           env={**self.env, **{k: str(v) for k, v in env.items()}})
        with open(self.ws / "runner.log", "a") as f:
            f.write(r.stdout + r.stderr)
        return r

    def setup(self, **env) -> subprocess.CompletedProcess:
        return self.sh("bash", "scripts/m7/setup.sh", **env)

    def phase(self, n: int, decide=None, **env) -> subprocess.CompletedProcess:
        """m7.sh N until it stops for something other than a manual step; each manual step is marked done (after
        decide(step), which may write a settings line the way a person would at that pause)."""
        while True:
            r = self.sh("bash", "scripts/m7/m7.sh", str(n), **env)
            wait = [l.split()[1].split("/")[1].rstrip(":") for l in r.stdout.splitlines() if l.startswith("MANUAL ")]
            if r.returncode or not wait:
                return r
            if decide:
                decide(wait[0])
            m = self.sh("bash", "scripts/m7/m7.sh", "mark", str(n), wait[0])
            assert m.returncode == 0, m.stderr

    def calls(self) -> list[str]:
        return self.calls_file.read_text().splitlines() if self.calls_file.exists() else []

    def state(self) -> str:
        p = self.root / "state/current"
        return p.read_text().strip() if p.exists() else ""

    def done(self, phase: int) -> set[str]:
        d = self.root / "state" / str(phase)
        return {p.name for p in d.iterdir() if not p.name.endswith(".wait")} if d.exists() else set()

    def cleanup(self) -> None:
        """Everything this box started (servers, lanes, evals): their command lines hold the box's path."""
        subprocess.run(["pkill", "-f", str(self.root)], capture_output=True)
        time.sleep(0.5)
        subprocess.run(["pkill", "-9", "-f", str(self.root)], capture_output=True)


def _exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)

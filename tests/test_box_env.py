"""Tests run as if on the M7 box: every secret variable holds a canary, and a test whose output shows one fails
(2026-11-22: a test read the box's real CMD_API_KEY and printed it; on the Mac the variable was unset)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from conftest import CANARY, SECRET_NAMES


def test_secret_vars_hold_canaries():
    # the box names always; .env's key names only where a .env exists (the Mac, not the box: the fake box caught that)
    for n in ("CMD_API_KEY", "VLLM_API_KEY", "VAST_API_KEY", "CONTAINER_API_KEY", "commandcode_key_vastai",
              "RCLONE_CONFIG_GDRIVE_TOKEN", "openrouter_key"):
        assert n in SECRET_NAMES, n
    assert all(os.environ[n].startswith(CANARY) for n in SECRET_NAMES)


def test_canary_override_allowed(monkeypatch):
    monkeypatch.setenv("CMD_API_KEY", "k")   # a test may set its own dummy key; only canaries count as leaks
    assert os.environ["CMD_API_KEY"] == "k"


def test_leak_hook_fails_a_test_that_prints_a_canary(tmp_path):
    for f in ("conftest.py", "data_deps.py"):   # conftest imports data_deps
        shutil.copy(Path(__file__).parent / f, tmp_path / f)
    (tmp_path / "test_leaky.py").write_text(
        "import os\n\ndef test_leaks():\n    print(os.environ['CMD_API_KEY'])\n\n"
        "def test_quiet():\n    assert os.environ['CMD_API_KEY']\n")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0 and "secret canary leaked" in r.stdout
    assert "1 failed, 1 passed" in r.stdout

"""Shared test setup. Once `pokesage-judge` is set in configs/llm.yaml, `eval run` grades knowledge rows with the live
judge; tests must never make a live call, so the runner gets no judge unless a test patches one in. Tests of
judge_or_none itself take the `real_judge_or_none` fixture (it builds a client but never calls it)."""

import os
import re
from pathlib import Path

import pytest

from data_deps import HINT, first_missing, missing_data
from pokesage.eval import runner

_REAL = runner.judge_or_none

# Every test runs as if on the M7 box, where the secrets are set (2026-11-22: a test read the box's real CMD_API_KEY
# and printed it; on the Mac the variable was unset, so no test run had seen it). Each secret name holds a canary,
# and so does every key name in .env, so guards.load_env (setdefault) can never bring a real value into a test.
CANARY = "CANARY-SECRET-"
_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
SECRET_NAMES = tuple(dict.fromkeys(
    ["CMD_API_KEY", "VLLM_API_KEY", "OPENROUTER_API_KEY", "VAST_API_KEY", "CONTAINER_API_KEY",
     "RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET", "RCLONE_CONFIG_GDRIVE_TOKEN",
     "commandcode_key", "commandcode_key_vastai", "openrouter_key"]
    + (re.findall(r"(?m)^\s*([A-Za-z_]\w*)\s*=", _ENV_FILE.read_text()) if _ENV_FILE.exists() else [])))
for _n in SECRET_NAMES:
    os.environ[_n] = CANARY + _n   # at import: subprocesses started by tests inherit the canaries too
# env.sh reads the instance id and key from PID 1 when unset: on the box that gave a test the real ones and it destroyed
# the instance (R8, 2026-12-02). Every test and subprocess sees no PID 1; a test that needs one passes its own file
os.environ["PROC1_ENVIRON"] = "/nonexistent/proc1_environ"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if CANARY in rep.longreprtext + rep.capstdout + rep.capstderr:
        rep.outcome = "failed"
        rep.longrepr = f"secret canary leaked: the test's output shows a {CANARY}* value (a secret read from the env)\n\n" \
                       + rep.longreprtext
    elif rep.failed and call.excinfo and (p := missing_data(call.excinfo.value)):
        # a fresh clone has no git-ignored data (wiki-derived, not redistributed): skip, naming what to build
        rep.outcome, rep.longrepr = "skipped", (str(item.path), item.location[1] or 0, f"Skipped: needs {p} ({HINT})")


def pytest_runtest_setup(item):
    m = item.get_closest_marker("needs_data")
    if m and (p := first_missing(m.args)):
        pytest.skip(f"needs {p} ({HINT})")


@pytest.fixture(autouse=True)
def no_live_judge(monkeypatch):
    monkeypatch.setattr(runner, "judge_or_none", lambda cfg=None: None)


@pytest.fixture
def real_judge_or_none():
    return _REAL


@pytest.fixture(autouse=True)
def no_real_stop_file(monkeypatch, tmp_path):
    """A PolicyStop raised in a test must never write the real data/synth/POLICY_STOP.md (it blocks every later run)."""
    from pokesage.llm import guards
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    monkeypatch.delenv("POLICY_403", raising=False)   # the box exports it (env.sh); tests check the default unless they set it
    monkeypatch.delenv("POLICY_REFUSAL", raising=False)


# No test may write into the repo's runs/ (2026-11-22: on the box a test started real evals there, and they went to
# Drive). The session fails when runs/ gained an entry while it ran.
_RUNS = Path(__file__).resolve().parents[1] / "runs"


def _runs_now() -> set:
    return set(os.listdir(_RUNS)) if _RUNS.is_dir() else set()


_BEFORE = pytest.StashKey[set]()


def pytest_sessionstart(session):
    session.config.stash[_BEFORE] = _runs_now()


def pytest_sessionfinish(session, exitstatus):
    new = _runs_now() - session.config.stash.get(_BEFORE, _runs_now())
    if new:
        print(f"\nFAIL: tests wrote into {_RUNS}: {sorted(new)} (send runs to tmp_path)")
        session.exitstatus = 1

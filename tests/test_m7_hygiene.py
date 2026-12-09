"""Guards against the other weak spots found after Phase 1 (plan 22, task 6c): secrets in logs going to Drive, a stale
or uncommitted bundle reaching the box, box scripts no test runs, and runbook numbers drifting from the code."""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
M7 = REPO / "scripts" / "m7"


def exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def test_scrub_removes_secret_values_from_logs(tmp_path):
    # end-phase with a fake rclone that records what each copied log holds at copy time
    token = '{"access_token":"ya29.tok/en","refresh_token":"1//re"}'   # quotes and slashes, as the Drive token
    out = tmp_path / "out"
    (out / "logs").mkdir(parents=True)
    (out / "logs" / "runner.log").write_text(f"key judge-key-123456 printed\ntoken {token}\n")
    (out / "logs" / "eval.log").write_text("json " + __import__("json").dumps({"t": token}) + "\n")
    exe(tmp_path / "bin" / "rclone", f'#!/bin/sh\n[ "$1" = copy ] && [ "$2" = "{out}" ] && cat {out}/logs/*.log > {tmp_path}/uploaded\nexit 0\n')
    exe(tmp_path / "bin" / "vastai", "#!/bin/sh\nexit 0\n")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "M7_BOX": "1", "M7_NO_WAIT": "1",
           "M7_OUT": str(out), "M7_STATE": str(tmp_path / "state"), "CONTAINER_ID": "1",
           "CMD_API_KEY": "judge-key-123456", "RCLONE_CONFIG_GDRIVE_TOKEN": token}
    r = subprocess.run(["bash", str(M7 / "m7.sh"), "end-phase"], capture_output=True, text=True, env=env)
    up = (tmp_path / "uploaded").read_text()
    assert r.returncode == 0, r.stderr
    assert "judge-key-123456" not in up and "ya29" not in up and up.count("REDACTED") == 3


def git(d, *a):
    subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t"})


@pytest.fixture
def repo(tmp_path):
    """A tiny git repo with the m7 scripts and the pins file, committed."""
    d = tmp_path / "repo"
    for f in ("env.sh", "bundle.sh", "ops/gate.sh"):
        exe(d / "scripts/m7" / f, (M7 / f).read_text())
    (d / "configs").mkdir()
    (d / "configs/finetune.yaml").write_text((REPO / "configs/finetune.yaml").read_text())
    git(d, "init", "-q")
    git(d, "add", ".")
    git(d, "commit", "-qm", "x")
    return d


def test_bundle_refuses_dirty_tree(repo):
    (repo / "configs/finetune.yaml").write_text("changed: 1\n")
    r = subprocess.run(["bash", str(repo / "scripts/m7/bundle.sh")], capture_output=True, text=True)
    assert r.returncode == 1 and "uncommitted changes" in r.stderr


def gate(repo, tmp_path, git_sha, drive_sha=None):
    b = repo / "out/bundle"
    b.mkdir(parents=True)
    (b / "GIT_SHA").write_text(git_sha + "\n")
    subprocess.run(["tar", "-czf", str(b / "pokesage_m7_x.tar.gz"), "-C", str(b), "GIT_SHA"], check=True)
    (b / "pokesage_m7_x.tar.gz.sha256").write_text("abc  pokesage_m7_x.tar.gz\n")
    exe(tmp_path / "bin" / "rclone", f'#!/bin/sh\necho "{drive_sha or "abc  pokesage_m7_x.tar.gz"}"\n')
    return subprocess.run(["bash", str(repo / "scripts/m7/ops/gate.sh")], capture_output=True, text=True,
                          env={**os.environ, "GATE_SKIP_TESTS": "1", "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})


def head(repo):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def test_gate_rejects_stale_bundle(repo, tmp_path):
    r = gate(repo, tmp_path, "deadbeef")
    assert r.returncode == 1 and "built from deadbeef" in r.stderr


def test_gate_rejects_a_bundle_not_on_drive(repo, tmp_path):
    r = gate(repo, tmp_path, head(repo), drive_sha="other  pokesage_m7_x.tar.gz")
    assert r.returncode == 1 and "differs" in r.stderr


def test_gate_passes_the_tested_bundle(repo, tmp_path):
    r = gate(repo, tmp_path, head(repo))
    assert r.returncode == 0 and "GATE PASS" in r.stdout


def test_every_box_script_is_exercised():
    # a box script no test runs meets the box first (setup.sh and bundle.sh had no test until plan 22)
    tests = "".join(p.read_text() for p in (REPO / "tests").glob("test_*.py"))
    names = sorted(p.name for p in M7.rglob("*") if p.suffix in (".sh", ".py") and "locks" not in p.parts
                   and "__pycache__" not in p.parts)
    missing = [n for n in names if n not in tests]
    assert not missing, f"no test names these box scripts: {missing}"


def test_runbook_numbers_match_config():
    runbook = REPO / "docs/gpu_runbook.md"
    if not runbook.exists():
        pytest.skip("docs/gpu_runbook.md is git-ignored: present on the Mac and in the bundle only")
    import importlib.util
    spec = importlib.util.spec_from_file_location("offers", M7 / "offers.py")
    offers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offers)
    disks = " / ".join(str(offers.PHASES[p][0]) for p in (1, 2, 3, 4))
    text = runbook.read_text()
    assert f"{disks} GB" in text, f"the runbook's per-phase disk is not {disks} GB (scripts/m7/offers.py PHASES)"
    max_len = re.search(r"^MAX_MODEL_LEN=(\d+)", (M7 / "env.sh").read_text(), re.M)[1]
    assert f"--max-model-len {max_len}" in text

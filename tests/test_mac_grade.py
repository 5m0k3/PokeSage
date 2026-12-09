"""scripts/m7/mac_grade.sh (plan 46, R7): copy finished box runs to the Mac, grade them there, write the baseline.
The box is a local folder reached through tests/test_m7_ops.py's fake ssh; `eval grade` and the judge preflight are
stubbed (PY wrapper), so no judge call is made."""
import json
import os
import subprocess
import sys
from pathlib import Path

from test_m7_ops import FAKE_SSH, exe

REPO = Path(__file__).resolve().parents[1]
PY_STUB = f"""#!/bin/sh
# preflight -> $PREFLIGHT_RC; `eval grade RUN` -> every row correct; anything else -> the real python
case "$*" in
  *preflight*) exit "${{PREFLIGHT_RC:-0}}" ;;
  *"pokesage.eval grade"*) sed -i '' 's/"ungraded"/"correct"/' "$4/results.jsonl" 2>/dev/null || sed -i 's/"ungraded"/"correct"/' "$4/results.jsonl"; exit 0 ;;
esac
exec "{sys.executable}" "$@"
"""


def box_with_runs(tmp, n_base=12):
    box = tmp / "box"
    (box / "out").mkdir(parents=True)
    keys = [f"base-v3|s{i} dev3 on base" for i in range(n_base)] + ["smoke|s2 dev3 on base --limit 2"]
    ids = [f"R{i}" for i in range(len(keys))]
    (box / "out/runs.map").write_text("".join(f"{k}\t{i}\n" for k, i in zip(keys, ids)))
    (box / "out/runs.done").write_text("".join(f"{i}\n" for i in ids))
    for i in ids:
        (box / "runs" / i).mkdir(parents=True)
        (box / "runs" / i / "results.jsonl").write_text(
            json.dumps({"id": "q1", "verdict": "ungraded", "grader": "judge", "error": None}) + "\n")
        (box / "runs" / i / "manifest.json").write_text("{}")
    return box, ids


def run(tmp, box, **env):
    mac = tmp / "mac"
    mac.mkdir(exist_ok=True)
    e = {**os.environ, "SSH": str(exe(tmp / "fake_ssh", FAKE_SSH)), "T": str(tmp), "PY": str(exe(tmp / "py", PY_STUB)),
         "M7_ROOT": str(box), "MAC_ROOT": str(mac), "POLL": "0", "MAX_S": "3600", "NOTIFY": "0", "RETRY_S": "0",
         **{k: str(v) for k, v in env.items()}}
    return subprocess.run(["bash", str(REPO / "scripts/m7/mac_grade.sh"), "7"], capture_output=True, text=True, env=e,
                          timeout=120), mac


def test_preflight_failure_alerts_and_grades_nothing(tmp_path):
    box, _ = box_with_runs(tmp_path)
    r, mac = run(tmp_path, box, PREFLIGHT_RC=1)
    assert r.returncode == 1 and "judge preflight failed" in r.stdout and not (mac / "runs").exists()


def test_grades_every_run_but_smoke_then_writes_the_baseline(tmp_path):
    box, ids = box_with_runs(tmp_path)
    (tmp_path / "mac/data/eval/v3").mkdir(parents=True)
    r, mac = run(tmp_path, box)
    assert r.returncode == 0 and "R7 GRADING DONE" in r.stdout, r.stdout + r.stderr
    assert (mac / "logs/mac_grade/7.graded").read_text().split() == ids[:12]   # the smoke run is never graded
    assert not (mac / "runs" / ids[12]).exists()
    b = json.loads((mac / "data/eval/v3/baseline.json").read_text())
    assert len(b["runs"]) == 12 and all(v["acc"] == 1.0 for v in b["runs"].values())


def test_waits_while_base_runs_are_missing(tmp_path):
    box, _ = box_with_runs(tmp_path, n_base=11)                              # one base run not finished yet
    r, mac = run(tmp_path, box, MAX_S="1")                                   # 1 s of polling, then it gives up
    assert r.returncode == 1 and "MAX_S reached" in r.stdout and not (mac / "data/eval/v3/baseline.json").exists()


def test_restored_runs_of_earlier_phases_are_never_copied_over_the_mac_copy(tmp_path):
    # R7 2026-12-01: the box restores Phase 1-2 runs from Drive; the loop copied 107 of them over the Mac's own copies
    box, ids = box_with_runs(tmp_path)
    (box / "out/runs.map").write_text((box / "out/runs.map").read_text() + "base-dev|s2 dev on base\tOLD\n")
    (box / "out/runs.done").write_text((box / "out/runs.done").read_text() + "OLD\n")
    (box / "runs/OLD").mkdir(parents=True)
    (box / "runs/OLD/results.jsonl").write_text("box copy\n")
    (box / "runs/OLD/manifest.json").write_text("{}")
    (tmp_path / "mac/runs/OLD").mkdir(parents=True)
    (tmp_path / "mac/runs/OLD/results.jsonl").write_text("mac copy\n")
    (tmp_path / "mac/data/eval/v3").mkdir(parents=True)
    r, mac = run(tmp_path, box)
    assert r.returncode == 0 and "R7 GRADING DONE" in r.stdout, r.stdout + r.stderr
    assert (mac / "runs/OLD/results.jsonl").read_text() == "mac copy\n"
    assert "OLD" not in (mac / "logs/mac_grade/7.graded").read_text().split()


def test_copies_every_finished_run_in_one_call(tmp_path):
    box, ids = box_with_runs(tmp_path)
    (tmp_path / "mac/data/eval/v3").mkdir(parents=True)
    r, mac = run(tmp_path, box)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "argv").read_text().count("tar -C") == 1   # 12 runs, one tar (plan 48 Task 5)


def test_box_gone_mid_queue_grades_from_drive(tmp_path):
    """The box is destroyed before the Mac copied its runs: Drive's copy (end-phase's) is graded instead."""
    import shutil
    box, ids = box_with_runs(tmp_path)
    phase = tmp_path / "drive/Pokesage/Files/phase"
    shutil.copytree(box / "out", phase / "out")
    shutil.copytree(box / "runs", phase / "runs")
    shutil.rmtree(box)
    (tmp_path / "mac/data/eval/v3").mkdir(parents=True)
    fake = REPO / "tests/fakebox/bin"
    r, mac = run(tmp_path, box, PATH=f"{fake}:{os.environ['PATH']}", FAKEBOX_DRIVE=tmp_path / "drive",
                 FAKEBOX_CALLS=tmp_path / "calls", M7_DRIVE="fakedrive:Pokesage/Files")
    assert r.returncode == 0 and "R7 GRADING DONE" in r.stdout, r.stdout + r.stderr
    assert (mac / "logs/mac_grade/7.graded").read_text().split() == ids[:12]
    assert not (mac / f"runs/{ids[0]}/trace.jsonl").exists()   # only results + manifest are fetched

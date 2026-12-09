"""The M7 ops scripts (scripts/m7/ops: watcher, health check, dead-man guard, SSH wrapper, secret sender, resource
logger, sweep tools, manual-step checkers). Phase 1 (2026-11-22) wrote them on the paid box and tested their alerts only
by real incidents; here each one is fed a fabricated box state (a tree under tmp_path, fake nvidia-smi/tmux/df/ssh on
PATH) and must react as designed, including staying quiet when nothing is wrong (plan 22, task 6)."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from data_deps import EVAL_SETS

REPO = Path(__file__).resolve().parents[1]
OPS = REPO / "scripts" / "m7" / "ops"
GNUBIN = Path("/opt/homebrew/opt/coreutils/libexec/gnubin")   # the box's GNU stat/date on a Mac (brew coreutils)
HEALTHY_GPU = "30, 60, 2400, 2520, Not Active, Not Active"


def exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


class Box:
    """A fabricated box: M7_ROOT tree, M7_WS dir, fake binaries. env() is what a script on the box would see."""

    def __init__(self, tmp: Path):
        self.tmp, self.root, self.ws, self.bin = tmp, tmp / "root", tmp / "ws", tmp / "bin"
        for d in (self.root / "out" / "logs", self.root / "state" / "1", self.ws):
            d.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / "scripts/m7/env.sh", exe(self.root / "scripts/m7/env.sh", ""))
        shutil.copytree(OPS, self.root / "scripts/m7/ops")   # the bundle carries ops/: the watcher runs health.py there
        exe(self.bin / "nvidia-smi", '#!/bin/sh\necho "$FAKE_GPU"\n')
        exe(self.bin / "tmux", '#!/bin/sh\nexit "${FAKE_TMUX_RC:-0}"\n')
        exe(self.bin / "df", '#!/bin/sh\nif [ -n "$FAKE_DF_GB" ]; then echo "Filesystem 1024-blocks Used Available Capacity Mounted"; '
                             'echo "x 1 1 $((FAKE_DF_GB * 1048576)) 1% /w"; else exec /bin/df "$@"; fi\n')
        # pgrep sees only the processes this test started (proc()): the Mac's own phase monitors and evals, running
        # while these tests run, made the "nothing runs" tests fail (gate.sh FAIL, 2026-11-23)
        self.pids = tmp / "pids"
        self.pids.touch()
        exe(self.bin / "pgrep", f'#!/bin/sh\n/usr/bin/pgrep "$@" | grep -Fxf "{self.pids}"\n')
        self.procs = []

    def env(self, **kw):
        gnu = f"{GNUBIN}:" if GNUBIN.is_dir() and not os.environ.get("FAKEBOX_NO_SHIMS") else ""
        return {**os.environ, "PATH": f"{self.bin}:{gnu}{os.environ['PATH']}", "M7_ROOT": str(self.root),
                "M7_WS": str(self.ws), "FAKE_GPU": HEALTHY_GPU, "FAKE_DF_GB": "500",   # not the Mac's own free disk
                **{k: str(v) for k, v in kw.items()}}

    def proc(self, cmdline: str):
        """A process whose command line reads `cmdline` (what pgrep/pkill patterns see)."""
        p = subprocess.Popen(["bash", "-c", f'exec -a "{cmdline}" sleep 60'])
        self.procs.append(p)
        with self.pids.open("a") as f:
            f.write(f"{p.pid}\n")
        time.sleep(0.2)
        return p

    def run(self, phase="1", **kw):
        r = subprocess.run([sys.executable, str(OPS / "health.py"), phase], capture_output=True, text=True,
                           env=self.env(**kw), timeout=60)
        assert r.returncode == 0, r.stderr
        keys = dict(l.split(" ", 1) for l in r.stdout.splitlines() if " " in l and not l.startswith("ALERT "))
        alerts = dict(l[6:].split(" ", 1) for l in r.stdout.splitlines() if l.startswith("ALERT "))
        return keys, alerts


@pytest.fixture
def box(tmp_path):
    b = Box(tmp_path)
    yield b
    for p in b.procs:   # kill and reap: an unreaped zombie still matches pgrep -f on macOS
        p.kill()
        p.wait()


# ------------------------------------------------------------------ health.py: each alert fires, and stays quiet
def test_fake_pgrep_sees_only_the_box(box):
    mine = box.proc("python -m pokesage.eval run --system mine")
    other = subprocess.Popen(["bash", "-c", 'exec -a "python -m pokesage.eval run --system other" sleep 60'])
    try:
        time.sleep(0.2)
        r = subprocess.run(["pgrep", "-f", "pokesage.eval run"], capture_output=True, text=True, env=box.env())
        assert r.stdout.split() == [str(mine.pid)]
    finally:
        other.kill()
        other.wait()


def test_health_quiet_on_a_healthy_box(box):
    keys, alerts = box.run()
    assert alerts == {} and keys["CUR"] == "none" and keys["GPU"] == "30"
    assert (box.root / "out/.operator_seen").exists()   # the guard's sign that the operator is polling


def test_gpu_throttle_alert_fires_only_when_active(box):
    # the old check matched "Active" inside "Not Active": it alerted on every healthy GPU, so a real throttle was lost
    assert "gpu-throttle" not in box.run()[1]
    assert "gpu-throttle" in box.run(FAKE_GPU="30, 80, 1200, 2520, Active, Not Active")[1]
    assert "gpu-hot" in box.run(FAKE_GPU="30, 89, 2400, 2520, Not Active, Not Active")[1]


def run_with_errors(box, rid, n, errs, key="base-dev|s2a dev on base"):
    (box.root / "out/runs.map").open("a").write(f"{key}\t{rid}\n")
    d = box.root / "runs" / rid
    d.mkdir(parents=True)
    d.joinpath("results.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "error": "RuntimeError: API 400" if i < errs else None}) + "\n"
                                                   for i in range(n)))


def test_run_errors_alert_on_finished_runs_and_smoke_runs(box):
    run_with_errors(box, "r-full", 40, 40)          # S2a: 40/40 in seconds, finished unseen (2026-11-22)
    run_with_errors(box, "r-smoke", 2, 2, "smoke|s2a dev on base --limit 2")
    run_with_errors(box, "r-ok", 40, 1)             # 2.5%: a healthy run
    alerts = box.run()[1]
    assert {"run-errors:r-full", "run-errors:r-smoke"} <= set(alerts) and "run-errors:r-ok" not in alerts


def test_refusal_rows_raise_the_policy_alert(box):
    # POLICY_REFUSAL=error on the box (user, 2026-11-23): a refusal fails its row; the error lives in results.jsonl only
    (box.root / "out/runs.map").write_text("base-dev|s0 dev on ft-main\tr1\n")
    d = box.root / "runs/r1"
    d.mkdir(parents=True)
    d.joinpath("results.jsonl").write_text(json.dumps({"id": "q", "error": "RuntimeError: model refused (not a stop: "
                                                       "POLICY_REFUSAL=error): I can't help"}) + "\n")
    alerts = box.run()[1]
    assert "1 rows with a model refusal" in alerts["policy-line"]


def test_policy_drive_grade_and_disk_alerts(box):
    (box.root / "out/logs/s2a.log").write_text("RuntimeError: API 403 (not a stop: POLICY_403=error): Forbidden\n")
    (box.ws / "runner.log").write_text("warning: Drive sync failed; the next step retries it\n")
    (box.root / "out/logs/grade.log").write_text("eval grade failed for runs/x\n")
    alerts = box.run(FAKE_DF_GB=5)[1]
    assert {"policy-line", "drive-sync", "grade-failures", "disk-low"} <= set(alerts)


def test_grade_backlog_alert_only_for_the_box_lane(box):
    ids = [f"r{i}" for i in range(9)]
    (box.root / "out/runs.map").write_text("".join(f"base-dev|s0 dev on base\t{i}\n" for i in ids) + "smoke|s0 x\tsm\n")
    (box.root / "out/runs.done").write_text("\n".join(ids + ["sm"]) + "\n")
    assert "grade-backlog" in box.run(GRADE_LANE="box")[1]
    assert "grade-backlog" not in box.run(GRADE_LANE="mac")[1]   # graded on the Mac at the pauses: expected


def test_tmux_gone_alert(box):
    assert "tmux-gone" in box.run(FAKE_TMUX_RC=1)[1]


def test_lane_and_status_alerts_while_the_runner_runs(box):
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 1")
    p = box.root / "out/logs/status.log"
    p.write_text("status\n")
    os.utime(p, (time.time() - 1200, time.time() - 1200))
    keys, alerts = box.run()
    assert keys["ALIVE"] == "yes" and {"lane-dead:telemetry", "lane-dead:status", "status-stale"} <= set(alerts)


def test_servers_down_while_evals_run(box):
    box.proc("python -m pokesage.eval run --system s0 --resume x")
    keys, alerts = box.run()
    assert keys["EVALS"] == "1"
    if not any(socket.socket().connect_ex(("127.0.0.1", p)) == 0 for p in (8000, 8089)):
        assert {"vllm-down", "embedder-down"} <= set(alerts)


def test_fuse_80_alert(box):
    est = int(re.search(r"^EST_H=\(\d+ (\d+)", (REPO / "scripts/m7/env.sh").read_text(), re.M)[1])   # Phase 1's estimate
    (box.root / "out/costs.jsonl").write_text(json.dumps({"phase": 1, "step": "x", "seconds": int(est * 3600 * 1.5 * 0.85),
                                                          "end": "2026-11-22T00:00:00Z"}) + "\n")
    assert "fuse-80" in box.run()[1]


def test_fuse_ignores_an_earlier_phases_last_cost_line(box):
    """R12 (2026-12-07): on a fresh host the newest cost line was R8's, 67 h old, and the running step was counted from
    it ("fuse: 67 h of 15 h"). The running step now counts from when m7.sh wrote it to state/current."""
    box.proc("bash scripts/m7/m7.sh 1")
    (box.root / "out/costs.jsonl").write_text(json.dumps({"phase": 8, "step": "x", "seconds": 100,
                                                          "end": "2026-11-22T00:00:00Z"}) + "\n")
    (box.root / "state/current").write_text("p1 05_step\n")
    keys, alerts = box.run()
    assert "fuse-80" not in alerts and float(keys["USED_H"]) < 0.1


def test_fuse_counts_the_running_step(box):
    box.proc("bash scripts/m7/m7.sh 1")
    est = int(re.search(r"^EST_H=\(\d+ (\d+)", (REPO / "scripts/m7/env.sh").read_text(), re.M)[1])
    (box.root / "state/current").write_text("p1 05_step\n")
    t = time.time() - est * 3600 * 1.5 * 0.85
    os.utime(box.root / "state/current", (t, t))
    assert "fuse-80" in box.run()[1]


def test_same_state_gives_identical_alert_lines(box):
    run_with_errors(box, "r-full", 40, 40)
    a, b = box.run(FAKE_GPU="30, 89, 1200, 2520, Active, Active")[1], box.run(FAKE_GPU="30, 89, 1200, 2520, Active, Active")[1]
    assert a == b and a


def test_est_h_comes_from_env_sh(box):
    env_sh = box.root / "scripts/m7/env.sh"
    env_sh.write_text(re.sub(r"^EST_H=\([^)]*\)", "EST_H=(0 1 1 1 1)", env_sh.read_text(), flags=re.M))
    (box.root / "out/costs.jsonl").write_text(json.dumps({"phase": 1, "step": "x", "seconds": 4800, "end": "2026-11-22T00:00:00Z"}) + "\n")
    assert "fuse-80" in box.run()[1]   # 4800 s >= 0.8 x 1 h x 1.5: the fuse read env.sh's value


def telemetry(box, rows):
    """telemetry.csv rows (running, gen_tokens), one per 15 s ending now."""
    iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
    n = len(rows)
    (box.root / "out/telemetry.csv").write_text("utc,running,gen_tokens\n" + "".join(
        f"{iso(time.time() - 15 * (n - 1 - i))},{run},{gen}\n" for i, (run, gen) in enumerate(rows)))


def goodput_box(box, ok_rows, then_rows, span_s=2000):
    """An s0-on run (4,500 tokens a row) with ok_rows done now and then_rows 700 s ago; history starts span_s ago."""
    box.proc("python -m pokesage.eval run --system s0 --resume R1")
    (box.root / "out/runs.map").write_text("base-dev|s0 dev on base\tR1\n")
    (box.root / "runs/R1").mkdir(parents=True)
    (box.root / "runs/R1/results.jsonl").write_text("".join(
        json.dumps({"error": None}) + "\n" for _ in range(ok_rows)))
    now = time.time()
    (box.root / "out/.goodput.json").write_text(json.dumps([[now - span_s, 0], [now - 700, then_rows * 4500]]))


def test_goodput_alert_on_slow_server(box):
    goodput_box(box, ok_rows=10, then_rows=9)            # 4,500 useful tokens in 700 s: 6 tok/s vs 450 expected
    assert "goodput-low" in box.run(GOODPUT_BASE_TOK_S=450)[1]


def test_goodput_quiet_at_the_expected_rate(box):
    goodput_box(box, ok_rows=110, then_rows=10)          # 450,000 tokens in 700 s: 643 tok/s
    assert "goodput-low" not in box.run(GOODPUT_BASE_TOK_S=450)[1]


def test_goodput_quiet_during_warmup(box):
    goodput_box(box, ok_rows=10, then_rows=9, span_s=900)   # evals started 15 min ago: S2 rows take ~20 min
    assert "goodput-low" not in box.run(GOODPUT_BASE_TOK_S=450)[1]


def test_goodput_quiet_in_a_steps_tail(box):
    goodput_box(box, ok_rows=10, then_rows=9)
    telemetry(box, [(1, 100 * i) for i in range(10)])    # 1 request in flight of C=48: the last rows of a step
    assert "goodput-low" not in box.run(GOODPUT_BASE_TOK_S=450)[1]


def test_no_tokens_alert(box):
    box.proc("python -m pokesage.eval run --system s0 --resume R1")
    telemetry(box, [(8, 5000)] * 30)                     # 7.5 min of a flat generation counter
    assert "no-tokens" in box.run()[1]
    telemetry(box, [(8, 5000 + i) for i in range(30)])
    assert "no-tokens" not in box.run()[1]


# ------------------------------------------------------------------ guard.sh: the dead-man switch
def guard(box, deadline_in=3600, seen_ago=0, end_rc=0, **kw):
    exe(box.root / "scripts/m7/m7.sh",
        f'#!/bin/sh\necho "m7.sh $*${{END_ACTION:+ END_ACTION=$END_ACTION}}" >> {box.tmp}/calls\nexit {end_rc}\n')
    s = box.root / "out/.operator_seen"
    s.touch()
    os.utime(s, (time.time() - seen_ago, time.time() - seen_ago))
    return subprocess.run(["bash", str(OPS / "guard.sh"), str(int(time.time() + deadline_in))], capture_output=True,
                          text=True, timeout=60, env=box.env(DEADMAN_S=60, SLEEP_S=0, RETRY_S=0, ONCE=1, **kw))


def calls(box):
    p = box.tmp / "calls"
    return p.read_text().splitlines() if p.exists() else []


def test_guard_ends_phase_when_operator_gone_and_nothing_runs(box):
    r = guard(box, seen_ago=120)
    assert r.returncode == 0 and "operator away" in r.stdout and calls(box) == ["m7.sh end-phase"]


def test_guard_leaves_a_working_step_alone(box):
    box.proc("python -m pokesage.eval run --system s2")
    r = guard(box, seen_ago=120)
    assert r.returncode == 0 and calls(box) == []


def test_guard_ends_at_the_credit_deadline_even_while_working(box):
    box.proc("python -m pokesage.eval run --system s2")
    r = guard(box, deadline_in=-1)
    assert "deadline reached" in r.stdout and calls(box) == ["m7.sh end-phase"]


def test_guard_quiet_while_the_operator_polls(box):
    assert guard(box, seen_ago=0).returncode == 0 and calls(box) == []


def test_guard_keeps_the_box_when_end_phase_fails(box):
    r = guard(box, seen_ago=120, end_rc=1)
    assert r.returncode == 1 and calls(box) == ["m7.sh end-phase"] * 3 and "box kept up" in r.stdout


def test_guard_ends_a_stalled_step(box):
    box.proc("python -m pokesage.eval run --system s2")
    (box.root / "out/logs/status.log").write_text("p1 18_base_dev | STALL: no tokens for 30 min\n")
    r = guard(box, seen_ago=120)
    assert "stalled" in r.stdout and calls(box) == ["m7.sh end-phase"]


# plan 51 (F79): a decision nobody answers, or a manual stop nobody resolves, stops the box at WAIT_FUSE_S (90 min),
# even while the operator's watcher polls: Drive copy and check, then `vastai stop` (the disk and its state stay)
def aged(p: Path, minutes: float, text: str = "{}"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    t = time.time() - minutes * 60
    os.utime(p, (t, t))


def test_guard_stops_not_destroys_after_a_90_min_decision_wait(box):
    box.proc("bash scripts/m7/m7.sh 8")   # the runner sits in decide's wait loop
    aged(box.root / "out/decisions/efork.want", 91)
    r = guard(box)
    assert "waiting for a decision" in r.stdout and calls(box) == ["m7.sh end-phase END_ACTION=stop"], r.stdout


def test_guard_stops_after_a_90_min_manual_stop(box):
    (box.root / "state").mkdir(exist_ok=True)
    (box.root / "state/current").write_text("p8 idle\n")
    aged(box.root / "state/8/06_arms_65", 200, "")
    aged(box.root / "state/8/10_efork.wait", 91, "1796000000")
    r = guard(box)
    assert "waiting for a decision" in r.stdout and calls(box) == ["m7.sh end-phase END_ACTION=stop"], r.stdout


def test_guard_dead_man_leaves_a_pending_wait_to_the_fuse(box):
    # R8 2026-12-03: the tripwire's manual stop was 46 min old, the operator's watcher had lapsed, and the dead-man
    # ("away, nothing running") ran end-phase with the default destroy; a pending wait belongs to the 90-min stop fuse
    (box.root / "state").mkdir(exist_ok=True)
    (box.root / "state/current").write_text("p8 idle\n")
    aged(box.root / "state/8/06_arms_65", 100, "")
    aged(box.root / "state/8/07_tripwire.wait", 46, "1796000000")
    r = guard(box, seen_ago=120)
    assert r.returncode == 0 and calls(box) == [], r.stdout


@pytest.mark.parametrize("answered, minutes", [(False, 60), (True, 120)])
def test_guard_leaves_a_fresh_or_answered_wait_alone(box, answered, minutes):
    box.proc("bash scripts/m7/m7.sh 8")
    aged(box.root / "out/decisions/efork.want", minutes)
    if answered:
        aged(box.root / "out/decisions/efork.json", 1)
    assert guard(box).returncode == 0 and calls(box) == []


def test_guard_ignores_a_resolved_or_other_phase_wait(box):
    (box.root / "state").mkdir(exist_ok=True)
    (box.root / "state/current").write_text("p8 idle\n")
    aged(box.root / "state/2/14_presence.wait", 3000, "1")   # restored from an older phase
    aged(box.root / "state/8/10_efork.wait", 120, "1")
    aged(box.root / "state/8/10_efork", 5, "")               # marked done after it (mark also deletes the .wait)
    assert calls(box) == [] and guard(box).returncode == 0 and calls(box) == []


# ------------------------------------------------------------------ Mac side: fake ssh, box.sh, put_secret.sh, watch.sh
FAKE_SSH = """#!/usr/bin/env bash
# fake ssh: logs argv and stdin, fails the first FAIL_FIRST calls with 255 (the vast.ai proxy), else runs the command
n=$(cat "$T/n" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$T/n"
printf '%s\\n' "$@" >> "$T/argv"
cat > "$T/in.$n"; cat "$T/in.$n" >> "$T/stdin"
[ "$n" -le "${FAIL_FIRST:-0}" ] && exit 255
[ -n "${HOOK_AT:-}" ] && [ "$n" -eq "$HOOK_AT" ] && bash -c "$HOOK"
bash -c "${@: -1}" < "$T/in.$n"
"""


@pytest.fixture
def ssh(tmp_path):
    return exe(tmp_path / "fake_ssh", FAKE_SSH)


def test_box_sh_retries_a_dropped_connection_once_delivered(tmp_path, ssh):
    r = subprocess.run(["bash", str(OPS / "box.sh"), f"echo ran >> {tmp_path}/out"], capture_output=True, text=True,
                       env={**os.environ, "SSH": str(ssh), "T": str(tmp_path), "FAIL_FIRST": "2", "RETRY_S": "0"})
    assert r.returncode == 0 and (tmp_path / "out").read_text() == "ran\n"


def test_box_sh_resends_stdin_on_retry(tmp_path, ssh):
    r = subprocess.run(["bash", str(OPS / "box.sh"), "-i", f"cat > {tmp_path}/copy"], input="file body\n", text=True,
                       env={**os.environ, "SSH": str(ssh), "T": str(tmp_path), "FAIL_FIRST": "1", "RETRY_S": "0"})
    assert r.returncode == 0 and (tmp_path / "copy").read_text() == "file body\n"


def test_box_sh_gives_up_after_six_tries(tmp_path, ssh):
    r = subprocess.run(["bash", str(OPS / "box.sh"), "true"], capture_output=True, text=True,
                       env={**os.environ, "SSH": str(ssh), "T": str(tmp_path), "FAIL_FIRST": "99", "RETRY_S": "0"})
    assert r.returncode == 255 and "failed 6 times" in r.stderr


def test_put_secret_never_puts_the_value_in_a_command_line(tmp_path, ssh):
    (tmp_path / ".env").write_text("other = x\nthrowaway_key = 'sekrit-value-1234'\n")
    exe(tmp_path / "bin" / "tmux", '#!/bin/sh\n[ "$1" = capture-pane ] && echo "CHECK CMD_API_KEY len=17"\nexit 0\n')
    r = subprocess.run(["bash", str(OPS / "put_secret.sh"), "CMD_API_KEY", "throwaway_key"], capture_output=True, text=True,
                       env={**os.environ, "SSH": str(ssh), "T": str(tmp_path), "REPO": str(tmp_path), "FAIL_FIRST": "1",
                            "RETRY_S": "0", "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    assert r.returncode == 0 and "len=17" in r.stdout and "expected len=17" in r.stdout
    assert "sekrit" not in (tmp_path / "argv").read_text()                 # never on any ssh command line
    assert (tmp_path / "stdin").read_text().count("sekrit-value-1234") == 1  # once, on the load-buffer call's stdin
    assert "sekrit" not in r.stdout + r.stderr


def test_put_secret_can_target_another_window(tmp_path, ssh):
    # R8 2026-12-03: the guard restart needed its secrets in m7:1; m7:0 held the training runner (its C-c would kill it)
    (tmp_path / ".env").write_text("throwaway_key = 'sekrit-value-1234'\n")
    exe(tmp_path / "bin" / "tmux", '#!/bin/sh\n[ "$1" = capture-pane ] && echo "CHECK CMD_API_KEY len=17"\nexit 0\n')
    r = subprocess.run(["bash", str(OPS / "put_secret.sh"), "CMD_API_KEY", "throwaway_key"], capture_output=True, text=True,
                       env={**os.environ, "SSH": str(ssh), "T": str(tmp_path), "REPO": str(tmp_path), "W": "m7:1",
                            "RETRY_S": "0", "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    argv = (tmp_path / "argv").read_text()
    assert r.returncode == 0 and "-t m7:1" in argv and "m7:0" not in argv


def watch(box, ssh, logdoc, **kw):
    env = box.env(**{"SSH": ssh, "T": box.tmp, "POLL": "0.2", "MAX_S": "30", "IDLE_S": "0", "VASTAI": "false",
                     "LOGMD_DOC": logdoc, "NOTIFY": "0", **kw})   # NOTIFY=0: no phone pushes from tests
    return subprocess.run(["bash", str(OPS / "watch.sh"), "1"], capture_output=True, text=True, env=env, timeout=60)


@pytest.fixture
def logdoc(tmp_path):
    d = tmp_path / "logs.md"
    d.write_text("## Tracker events\n<!-- start:events -->\n")
    return d


def test_watch_wakes_once_for_a_new_alert(box, ssh, logdoc):
    # healthy at arm time; a 403 line appears before the 3rd poll: one HEALTH ALERT, logged to the doc
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 1")   # a runner is up (else: RUNNER NOT RUNNING)
    r = watch(box, ssh, logdoc, HOOK_AT="3", HOOK=f"echo 'API 403' > {box.root}/out/logs/x.log")
    assert r.stdout.startswith("HEALTH ALERT: policy-line") and "HEALTH ALERT" in logdoc.read_text()


def test_watch_does_not_wake_for_a_standing_alert(box, ssh, logdoc):
    (box.root / "out/logs/x.log").write_text("API 403\n")   # present when armed: only the heartbeat repeats it
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 1")
    r = watch(box, ssh, logdoc, MAX_S="2")
    assert r.stdout.startswith("HEARTBEAT") and "standing alerts: policy-line" in r.stdout


def test_watch_reports_an_idle_box_at_a_manual_step(box, ssh, logdoc):
    (box.root / "state/1/04_template_parity.wait").write_text(str(int(time.time())))
    r = watch(box, ssh, logdoc, FAKE_GPU="0, 40, 210, 2520, Not Active, Not Active")
    assert r.stdout.startswith(("MANUAL STEP WAITING", "BOX IDLE"))


def test_watch_missing_health_script_is_not_unreachable(box, ssh, logdoc, tmp_path):
    r = watch(box, ssh, logdoc, M7_ROOT=tmp_path / "nowhere")   # the snapshot's fallback must exit 0
    assert "health.py missing" in r.stdout and "UNREACHABLE" not in r.stdout


def test_watch_unreachable_after_five_failed_polls(box, ssh, logdoc):
    assert watch(box, ssh, logdoc, FAIL_FIRST="99").stdout.startswith("BOX UNREACHABLE")


def fake_vastai(box, credit):
    return exe(box.tmp / "fake_vastai", f"""#!/bin/sh
case "$2" in user) echo '{{"credit": {credit}}}' ;; instances) echo '[{{"dph_total": 0.62}}]' ;; esac
""")


def test_watch_writes_the_guard_deadline_from_the_credit(box, ssh, logdoc):
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 1")
    t0 = time.time()
    watch(box, ssh, logdoc, MAX_S="1", VASTAI=fake_vastai(box, 7.76))
    dl = int((box.root / "out/.deadline").read_text())
    assert abs(dl - (t0 + (7.76 - 1.0) / 0.62 * 3600)) < 30   # reserve $1 (env.sh), 0.62 $/h: ~10.9 h


def test_topup_moves_the_deadline(box, ssh, logdoc):
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 1")
    watch(box, ssh, logdoc, MAX_S="1", VASTAI=fake_vastai(box, 3.0))
    before = int((box.root / "out/.deadline").read_text())
    watch(box, ssh, logdoc, MAX_S="1", VASTAI=fake_vastai(box, 13.0))   # the user topped up $10 mid-run
    assert int((box.root / "out/.deadline").read_text()) - before == pytest.approx(10 / 0.62 * 3600, abs=30)


def test_watch_credit_low_at_reserve_plus_one(box, ssh, logdoc):
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 1")
    assert watch(box, ssh, logdoc, VASTAI=fake_vastai(box, 1.9)).stdout.startswith("CREDIT LOW: $1.90")
    assert not watch(box, ssh, logdoc, MAX_S="1", VASTAI=fake_vastai(box, 2.1)).stdout.startswith("CREDIT LOW")


def test_guard_uses_the_deadline_file(box):
    (box.root / "out/.deadline").write_text(str(int(time.time()) - 1))   # the watcher's latest: credit nearly gone
    r = guard(box, deadline_in=3600)
    assert "deadline now" in r.stdout and "deadline reached" in r.stdout and calls(box) == ["m7.sh end-phase"]


def test_guard_falls_back_when_the_deadline_file_is_bad(box):
    (box.root / "out/.deadline").write_text("garbage\n")
    assert guard(box, deadline_in=3600).returncode == 0 and calls(box) == []   # argv deadline, far away
    assert "deadline reached" in guard(box, deadline_in=-1).stdout             # argv deadline, passed


def test_reslog_stops_when_the_box_is_gone(tmp_path, ssh, logdoc):
    # after end-phase destroys the box the logger must stop by itself (6 unreachable tries), not poll for MAX_H
    r = subprocess.run(["bash", str(OPS / "reslog.sh")], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "SSH": str(ssh), "T": str(tmp_path), "FAIL_FIRST": "99", "RETRY_S": "0",
                            "RES_S": "0", "LOGMD_DOC": str(logdoc)})
    assert "unreachable 6 times, stopping" in r.stdout
    assert "scripts/m7/ops/resources.py" in (tmp_path / "argv").read_text()   # the bundled copy, no hand copy


# ------------------------------------------------------------------ resources.py, logmd.py
def test_resources_row_shows_a_dash_across_a_counter_reset(box):
    proc = box.tmp / "proc"
    (proc / "net").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 16000000 kB\nMemAvailable: 8000000 kB\n")
    (proc / "net/dev").write_text("Inter-|\n face |\n  eth0: 1000 0 0 0 0 0 0 0 2000 0 0 0 0 0 0 0\n")
    now = time.time()
    hdr = "utc,gpu_util,mem_used_mib,mem_total_mib,power_w,temp_c,running,waiting,kv_usage,preemptions,prompt_tokens,gen_tokens,cpu_vllm,cpu_embedder,cpu_harness,cpu_train\n"
    row = lambda t, gen: f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))},90,40000,46000,250,80,30,0,0.3,0,1000,{gen},50,10,5,0\n"
    (box.root / "out/telemetry.csv").write_text(hdr + row(now - 120, 900000) + row(now - 60, 50))   # vLLM restarted
    r = subprocess.run([sys.executable, str(OPS / "resources.py"), "300"], capture_output=True, text=True,
                       env=box.env(M7_PROC=proc))
    cells = [c.strip() for c in r.stdout.split("|")]
    assert r.returncode == 0 and cells[9] == "–" and cells[13] == "7.6"   # gen tok/s; RAM used GiB


def test_logmd_puts_the_newest_entry_on_top(logdoc):
    """User, 2026-11-23: newest entries first in finetuning_logs.md."""
    for t in ("one", "two"):
        subprocess.run([sys.executable, str(OPS / "logmd.py"), "events"], input=t, text=True, check=True,
                       env={**os.environ, "LOGMD_DOC": str(logdoc)})
    assert logdoc.read_text() == "## Tracker events\n<!-- start:events -->\ntwo\none\n"


def test_logmd_puts_a_new_table_row_under_the_header(tmp_path):
    d = tmp_path / "logs.md"
    d.write_text("## R\n<!-- start:resources -->\n| t | x |\n|---|---|\n| 09:00 | 1 |\n\n## Next\n")
    subprocess.run([sys.executable, str(OPS / "logmd.py"), "resources"], input="| 09:05 | 2 |", text=True, check=True,
                   env={**os.environ, "LOGMD_DOC": str(d)})
    assert d.read_text() == "## R\n<!-- start:resources -->\n| t | x |\n|---|---|\n| 09:05 | 2 |\n| 09:00 | 1 |\n\n## Next\n"


# ------------------------------------------------------------------ sweep tools
def test_sweep_steady_term_leaves_no_eval_running(tmp_path):
    root = tmp_path / "root"
    shutil.copytree(REPO / "scripts", root / "scripts")
    (root / "configs").mkdir()
    shutil.copy(REPO / "configs/finetune.yaml", root / "configs")
    exe(root / "scripts/m7/serve.sh", "#!/bin/sh\nexit 0\n")
    exe(root / ".venv-serve/bin/python", "#!/bin/sh\ntrap 'kill $!' TERM\nsleep 60 &\nwait\n")   # an eval run that never ends by itself
    r = subprocess.run(["bash", str(root / "scripts/m7/ops/sweep_steady.sh"), "32"], capture_output=True, text=True,
                       timeout=120, env={**os.environ, "M7_ROOT": str(root), "WARM_S": "3", "WIN_S": "1", "C": "4"})
    time.sleep(1)
    left = subprocess.run(["pgrep", "-f", f"{root}/.venv-serve/bin/[p]ython"], capture_output=True, text=True).stdout
    assert "start sweep-steady" not in r.stderr and left == "", left


def test_sweep_report_numbers_for_a_fabricated_window(tmp_path):
    out, t0 = tmp_path / "out", 1_800_000_000
    out.mkdir()
    for which, t, gen in (("start", t0, 1000), ("end", t0 + 100, 31000)):
        (out / f"sweep_c32.{which}").write_text(f"vllm:generation_tokens_total {gen}\nvllm:prompt_tokens_total {gen * 3}\n"
                                                f"vllm:request_success_total {gen // 100}\nvllm:num_preemptions_total 0\n{t}\n")
    iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
    (out / "telemetry.csv").write_text("utc,running,waiting,kv_usage,power_w\n" + f"{iso(t0 + 50)},30,2,0.5,250\n")
    (out / "runs.map").write_text("sweep-steady/c32|s0 dev on base\tR1\n")
    run = tmp_path / "runs/R1"
    run.mkdir(parents=True)
    (run / "results.jsonl").write_text(json.dumps({"error": None}) + "\n" + json.dumps({"error": "RuntimeError: API: APITimeoutError"}) + "\n")
    (run / "trace.jsonl").write_text("".join(json.dumps({"name": "llm answer", "start": iso(t0 + 10 + i) + "+00:00", "duration_ms": 1000 * (i + 1),
                                                         "attrs": {"langfuse.observation.type": "generation", "node": "answer"}}) + "\n" for i in range(10)))
    r = subprocess.run([sys.executable, str(OPS / "sweep_report.py"), "c32"], capture_output=True, text=True,
                       env={**os.environ, "M7_ROOT": str(tmp_path), "TZ": "Asia/Kolkata"})   # a non-UTC clock
    assert r.returncode == 0, r.stderr
    assert "output 300 tok/s" in r.stdout and "rows 2, errors 1" in r.stdout
    assert re.search(r"node answer +calls +10 ", r.stdout)   # the window caught the spans (UTC parsed as UTC)


def sweep_json(out, tag, tok_s, requests=500, timeouts=0, preempt=0.0, p99=200.0, ret=40.0, errors=None):
    (out / f"sweep_{tag}.json").write_text(json.dumps({
        "tag": tag, "C": int(re.match(r"c(\d+)", tag)[1]), "window_s": 720, "tok_s": tok_s, "requests": requests,
        "preempt_share": preempt, "errors": timeouts if errors is None else errors, "timeouts": timeouts,
        "p99_s": p99, "ret_p95_ms": ret}))


def verdict(tmp_path, *args):
    return subprocess.run([sys.executable, str(OPS / "sweep_report.py"), *args], capture_output=True, text=True,
                          env={**os.environ, "M7_ROOT": str(tmp_path)})


def test_sweep_report_saves_the_numbers_the_verdicts_read(tmp_path):
    test_sweep_report_numbers_for_a_fabricated_window(tmp_path)
    w = json.loads((tmp_path / "out/sweep_c32.json").read_text())
    assert w["C"] == 32 and w["tok_s"] == 300 and w["requests"] == 300 and w["timeouts"] == 1 and w["errors"] == 1


def test_pick_c_takes_the_smallest_c_within_ten_percent(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    sweep_json(out, "c32", 700, p99=100)
    sweep_json(out, "c48", 820, p99=150)    # within 10% of the best (880): smaller than 64, so it wins
    sweep_json(out, "c64", 880, timeouts=0)
    r = verdict(tmp_path, "pick", "c32", "c48", "c64")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "step 10 embedder: PASS" in r.stdout and "settings.env: C=48" in r.stdout
    assert "thinking_on: node 225 s, wall 900 s" in r.stdout


def test_pick_c_skips_windows_with_timeouts_or_preemptions(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    sweep_json(out, "c32", 500)
    sweep_json(out, "c48", 900, timeouts=2)
    sweep_json(out, "c64", 950, preempt=0.02)
    r = verdict(tmp_path, "pick", "c32", "c48", "c64")
    assert "settings.env: C=32" in r.stdout


def test_pick_c_fails_on_dead_windows_and_slow_embedder(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    sweep_json(out, "c32", 0, requests=0, ret=float("nan"))
    sweep_json(out, "c48", 900, ret=300)
    r = verdict(tmp_path, "pick", "c32", "c48")
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "step 10 embedder: FAIL" in r.stdout and "EMBEDDER=embedder-gpu" in r.stdout
    sweep_json(out, "c48", 0, requests=0)
    r = verdict(tmp_path, "pick", "c32", "c48")
    assert r.returncode == 1 and "no window had requests" in r.stderr and "Traceback" not in r.stderr
    assert "no sweep_c99.json" in verdict(tmp_path, "pick", "c99").stderr


def test_prefix_verdict(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    sweep_json(out, "c48", 800)
    sweep_json(out, "c48prefix", 850)
    assert "PREFIX_CACHE=1" in verdict(tmp_path, "prefix", "c48", "c48prefix").stdout   # +6.2%
    sweep_json(out, "c48prefix", 830)
    assert "PREFIX_CACHE=0" in verdict(tmp_path, "prefix", "c48", "c48prefix").stdout   # +3.8%: under 5%
    sweep_json(out, "c48prefix", 900, errors=3)
    assert "PREFIX_CACHE=0" in verdict(tmp_path, "prefix", "c48", "c48prefix").stdout   # errors with it on
    sweep_json(out, "c48prefix", 0, requests=0)
    r = verdict(tmp_path, "prefix", "c48", "c48prefix")
    assert r.returncode == 1 and "no requests" in r.stderr


def vtree(tmp_path, runs: dict, spans: dict | None = None):
    """A box tree for verdicts.py: runs.map + results.jsonl per run (+ gzipped traces, as bench.sh leaves them)."""
    import gzip
    (tmp_path / "out/logs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "out/runs.map").write_text("".join(f"{k}\tR{i}\n" for i, k in enumerate(runs)))
    for i, (k, rs) in enumerate(runs.items()):
        d = tmp_path / f"runs/R{i}"
        d.mkdir(parents=True)
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        if spans and k in spans:
            with gzip.open(d / "trace.jsonl.gz", "wt") as f:
                f.writelines(json.dumps(x) + "\n" for x in spans[k])


def vrun(tmp_path, *args, **env):
    return subprocess.run([sys.executable, str(OPS / "verdicts.py"), *args], capture_output=True, text=True,
                          env={**os.environ, "M7_ROOT": str(tmp_path), **env})


def prow(ok, first=True, error=None):
    return {"verdict": "correct" if ok else "wrong", "meta": {"schema_first_try": first}, "error": error}


def gspan(ms=1000, thinking=False, reasoning="r", sends=1, start="2026-11-22T10:00:00+00:00", **attrs):
    return {"name": "llm answer", "start": start, "duration_ms": ms,
            "attrs": {"langfuse.observation.type": "generation", "thinking": thinking,
                      "langfuse.observation.output": {"text": "t", "reasoning": reasoning if thinking else ""},
                      "sends": [{"hash": "h", "response": {"choices": [{}]}}] * sends, **attrs}}   # as trace.jsonl holds them


def presence_runs(on0_correct, on0_first, off_err=None):
    on15 = [prow(i < 20, first=i < 20) for i in range(40)]                  # 50% correct, 20 first-try
    on0 = [prow(i < on0_correct, first=i < on0_first) for i in range(40)]
    off = [prow(True)] * 39 + [prow(True, error=off_err)]
    return {"presence/p15|s2 dev on base --pilot": on15, "presence/p0|s2 dev on base --pilot": on0,
            "presence/p15|s2 dev off base --pilot": off, "presence/p0|s2 dev off base --pilot": off}


def test_presence_verdict_uses_zero_only_on_both_gains(tmp_path):
    vtree(tmp_path, presence_runs(23, 26), {"presence/p0|s2 dev off base --pilot": [gspan(ms=10_000)] * 10})
    r = vrun(tmp_path, "presence")
    assert r.returncode == 0, r.stderr
    assert "settings.env: PRESENCE_ON=0" in r.stdout                        # +7.5 points, +6 first-try events
    assert "thinking off:" in r.stdout and "PRESENCE_OFF" not in r.stdout and "vllm_off: node 15 s, wall 180 s" in r.stdout


def test_presence_verdict_keeps_1_5_on_points_alone(tmp_path):
    vtree(tmp_path, presence_runs(25, 22))                                  # +12.5 points but only +2 events
    assert "PRESENCE_ON" not in vrun(tmp_path, "presence").stdout


def test_presence_verdict_fails_on_ungraded_rows_off_timeouts_and_no_runs(tmp_path):
    runs = presence_runs(20, 20)
    runs["presence/p0|s2 dev on base --pilot"][0]["verdict"] = "ungraded"
    vtree(tmp_path / "a", runs)
    r = vrun(tmp_path / "a", "presence")
    assert r.returncode == 1 and "ungraded" in r.stderr
    vtree(tmp_path / "b", presence_runs(20, 20, off_err="RuntimeError: API: APITimeoutError"))
    r = vrun(tmp_path / "b", "presence")
    assert r.returncode == 1 and "client timeouts in the off runs" in r.stderr
    (tmp_path / "c").mkdir()
    r = vrun(tmp_path / "c", "presence")
    assert r.returncode == 1 and "no presence runs" in r.stderr and "Traceback" not in r.stderr


def eta_tree(tmp_path, spans, start=100, end=110, probes=""):
    shutil.copytree(REPO / "scripts", tmp_path / "scripts")
    (tmp_path / "configs").mkdir()
    shutil.copy(REPO / "configs/finetune.yaml", tmp_path / "configs")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/eval").symlink_to(REPO / "data/eval")   # bench.sh --need counts the questions
    vtree(tmp_path, {"pilot|s0 dev on base --pilot": [prow(True)]}, {"pilot|s0 dev on base --pilot": spans})
    for name, n in (("pilot.start", start), ("pilot.end", end)):
        (tmp_path / f"out/metrics_{name}").write_text(f'vllm:request_success_total{{model_name="m"}} {n}\n1000\n')
    (tmp_path / "out/logs/probe.log").write_text(probes)
    (tmp_path / "state").mkdir()
    (tmp_path / "state/settings.env").write_text("C=32\n")
    sweep_json(tmp_path / "out", "c32", 800)


@pytest.mark.needs_data(*EVAL_SETS)
def test_trace_eta_passes_when_every_request_has_a_span(tmp_path):
    # 8 sends + 2 probe requests = the 10 vLLM answered; the probe outside the window doesn't count
    eta_tree(tmp_path, [gspan(thinking=True, sends=2)] * 4, probes="1000 2 ok\n9999 3 ok\n")
    r = vrun(tmp_path, "trace-eta", USD_PER_H="0.62")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "phase 1 rest: base-dev 11.7M tokens -> 4.1 h, $2.52" in r.stdout   # measured TOKENS_PER_Q (Pause 1)


def test_trace_eta_counts_only_vllm_spans_and_real_reasoning(tmp_path):
    """2026-11-23 Japan: the grading lane's judge spans (CommandCode) sit in the pilot traces; counted as vLLM sends they
    gave '-22 vLLM requests without a span' and 4 'thinking-on spans without reasoning'. A vLLM span whose model wrote
    0 reasoning tokens has nothing to trace either."""
    spans = [gspan(thinking=True, sends=2, backend="vllm", reasoning_tokens=40)] * 4 \
        + [gspan(thinking=True, reasoning="", sends=1, backend="vllm", reasoning_tokens=0)] * 2 \
        + [gspan(thinking=True, reasoning="", sends=1, backend="commandcode", node="judge", reasoning_tokens=0)] * 3
    eta_tree(tmp_path / "a", spans)                                                   # 8 + 2 vLLM sends = 10
    r = vrun(tmp_path / "a", "trace-eta", USD_PER_H="0.62")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "10 answered sends" in r.stdout and "2 thinking-on spans with 0 reasoning tokens" in r.stdout
    eta_tree(tmp_path / "b", [gspan(thinking=True, reasoning="", sends=5, backend="vllm", reasoning_tokens=300)] * 2)
    r = vrun(tmp_path / "b", "trace-eta")                                             # reasoning made but not traced
    assert r.returncode == 1 and "2 thinking-on spans without reasoning" in r.stderr


def test_trace_eta_fails_on_missing_spans_reasoning_or_snapshots(tmp_path):
    eta_tree(tmp_path / "a", [gspan(thinking=True, sends=2)] * 4)                   # 8 sends, vLLM answered 10
    r = vrun(tmp_path / "a", "trace-eta")
    assert r.returncode == 1 and "+2 vLLM requests without a span" in r.stderr
    eta_tree(tmp_path / "b", [gspan(thinking=True, reasoning="", sends=5)] * 2)
    r = vrun(tmp_path / "b", "trace-eta")
    assert r.returncode == 1 and "2 thinking-on spans without reasoning" in r.stderr
    eta_tree(tmp_path / "c", [gspan(sends=10)], start=50, end=10)                   # a vLLM restart in between
    r = vrun(tmp_path / "c", "trace-eta")
    assert r.returncode == 1 and "restarted" in r.stderr and "Traceback" not in r.stderr


# ------------------------------------------------------------------ manual-step checkers
class CharTok:
    """One token per character; the real Qwen3.5 chat template (jinja2)."""
    def apply_chat_template(self, messages, tokenize=False, enable_thinking=True, add_generation_prompt=False):
        from fakebox.fake_vllm import TEMPLATE
        return TEMPLATE.render(messages=messages, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_template_parity_passes_with_the_real_template_and_catches_a_drift():
    import importlib.util
    spec = importlib.util.spec_from_file_location("template_parity", OPS / "template_parity.py")
    template_parity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template_parity)   # its tokenizer import waits for __main__: transformers isn't on the Mac
    from test_finetune_data import row
    pick = [row(0, reasoning="Because."), row(1)]
    assert template_parity.check(pick, CharTok()) == 0

    class Drifted(CharTok):   # a tokenizer whose decode differs from the template: what a wrong pin would look like
        def decode(self, ids):
            return super().decode(ids).replace("<|im_start|>assistant", "<|im_start|>bot")
    assert template_parity.check(pick, Drifted()) > 0


def test_embedder_cosine_fails_a_wrong_embedder():
    from fakebox.fake_vllm import start
    if socket.socket().connect_ex(("127.0.0.1", 8089)) == 0:
        pytest.skip("port 8089 in use")
    store = REPO / "data/index/queries/text_hashes.txt"
    if not store.exists():
        pytest.skip("no question vectors here")
    p, _ = start("--embedding", "--port", "8089")   # hash vectors: nothing like the reference model's
    try:
        r = subprocess.run([sys.executable, str(OPS / "embedder_cosine.py"), str(len(store.read_text().split()))],
                           capture_output=True, text=True, cwd=REPO, timeout=120)
    finally:
        p.kill()
    assert r.returncode == 1 and "FAIL (< 0.999)" in r.stdout


# ------------------------------------------------------------------ static checks over every box script
SCRIPTS = sorted(p for p in (REPO / "scripts" / "m7").rglob("*") if p.suffix in (".sh", ".py") and "locks" not in p.parts)


@pytest.mark.parametrize("script", [p for p in SCRIPTS if p.parent == OPS and p.suffix == ".sh"], ids=lambda p: p.name)
def test_ops_shell_scripts_parse_and_are_executable(script):
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert os.access(script, os.X_OK)


def test_pkill_patterns_cannot_match_themselves():
    # 2026-11-22: `pkill -f 'a|b'` sent over ssh matched its own remote shell (whose command line holds the pattern)
    pat = re.compile(r"""p(?:kill|grep)\s+(?:-\w+\s+)*-f\s+(?:--\s+)?(['"])(.+?)\1""")
    found = [(p.name, m[2]) for p in SCRIPTS for m in pat.finditer(p.read_text())]
    assert len(found) >= 8
    bad = [(f, x) for f, x in found if "[" not in x and not x.startswith("--resume $")]
    assert not bad, bad


def test_no_json_inside_tmux_send_keys():
    # 2026-11-22: nested JSON quoting inside `tmux send-keys` lost step 05's start command; send a script name instead
    lines = [l for p in SCRIPTS for l in p.read_text().splitlines() if "send-keys" in l]
    assert lines and not [l for l in lines if "{" in l.split("send-keys", 1)[1].replace("${", "")]


# ------------------------------------------------------------------ R6 Task 2: Phase 2's open monitor items (plan 46)
def test_no_tokens_quiet_right_after_a_vllm_restart(box):
    box.proc("python -m pokesage.eval run --system s0 --resume R1")
    telemetry(box, [(8, 5000)] * 30)                     # flat counter, but vLLM restarted 2 min ago
    (box.root / "out/vllm.args").write_text("serve x")
    os.utime(box.root / "out/vllm.args", (time.time() - 120, time.time() - 120))
    assert "no-tokens" not in box.run()[1]
    os.utime(box.root / "out/vllm.args", (time.time() - 700, time.time() - 700))
    assert "no-tokens" in box.run()[1]


def test_goodput_counts_prefill_as_work(box):
    # an S2a-on run: 1,700 output + 66,000 prompt tokens a row (0.06 each) = 5,660 useful per row
    box.proc("python -m pokesage.eval run --system s2a --resume R1")
    (box.root / "out/runs.map").write_text("base-dev|s2a dev on base\tR1\n")
    (box.root / "runs/R1").mkdir(parents=True)
    (box.root / "runs/R1/results.jsonl").write_text(json.dumps({"error": None}) + "\n" * 1 + "".join(
        json.dumps({"error": None}) + "\n" for _ in range(69)))
    now = time.time()
    (box.root / "out/.goodput.json").write_text(json.dumps([[now - 2000, 0], [now - 700, 10 * 5660]]))
    # 60 rows in 700 s: output only = 146 tok/s (< 225, would alert); with prefill = 485 tok/s
    assert "goodput-low" not in box.run(GOODPUT_BASE_TOK_S=450)[1]


def test_job_ignores_grading(box):
    box.proc("python -m pokesage.eval grade runs/R1")
    assert box.run()[0]["JOB"] == "0"
    box.proc("python -m pokesage.eval run --system s0")
    assert box.run()[0]["JOB"] == "1"


def test_drive_low_alert(box):
    (box.root / "out/drive_about.json").write_text(json.dumps({"total": 15e9, "free": 4e9}))
    assert "drive-low" in box.run()[1]
    (box.root / "out/drive_about.json").write_text(json.dumps({"total": 15e9, "free": 9e9}))
    assert "drive-low" not in box.run()[1]
    (box.root / "out/drive_about.json").write_text("rclone: error")   # an rclone error text never crashes the poll
    assert "drive-low" not in box.run()[1]


def test_watch_wakes_for_a_step_already_waiting_at_arm(box, ssh, logdoc):
    (box.root / "state/1/05_serving_check.wait").write_text(str(int(time.time())))
    box.proc("python -m pokesage.eval run --system s0")   # busy, so only the waiting step can wake it
    r = watch(box, ssh, logdoc, MAX_S="5")
    assert r.stdout.startswith("MANUAL STEP WAITING: 05_serving_check.wait"), r.stdout


def test_phase_7_on_grades_on_the_mac_so_no_grade_lane_alert(box):
    box.proc(f"bash {box.root}/scripts/m7/m7.sh 7")   # the runner is up; telemetry and status lanes are not
    _, alerts = box.run("7")
    assert "lane-dead:grade" not in alerts and "lane-dead:status" in alerts


def test_fakebox_pgrep_never_matches_itself(tmp_path):
    """Linux pgrep doesn't leave out its ancestors (macOS's does): the wrapper's own command line holds the pattern,
    so without the exclusion `pgrep -f -- "--resume ID "` found a phantom run (Colab Linux gate, 2026-12-01)."""
    r = subprocess.run([str(REPO / "tests/fakebox/bin/pgrep"), "-f", "--", "--resume zz-self-check "], cwd=tmp_path,
                       capture_output=True, text=True, env={**os.environ, "M7_ROOT": str(tmp_path)})
    assert r.returncode != 0 and r.stdout == ""
    p = subprocess.Popen(["bash", "-c", 'exec -a "x --resume zz-self-check " sleep 30'], cwd=tmp_path)
    try:
        time.sleep(0.3)
        r = subprocess.run([str(REPO / "tests/fakebox/bin/pgrep"), "-f", "--", "--resume zz-self-check "], cwd=tmp_path,
                           capture_output=True, text=True, env={**os.environ, "M7_ROOT": str(tmp_path)})
        assert r.stdout.split() == [str(p.pid)]
    finally:
        p.kill(), p.wait()


def test_decision_wait_and_decision_alerts(box):
    """R8 (plan 48; 30 min since plan 51): a question the Mac leaves unanswered, and the alert a decision carries."""
    d = box.root / "out/decisions"
    d.mkdir(parents=True)
    (d / "efork.want").write_text("{}")
    alerts = box.run("8")[1]
    assert "decision-wait:efork" not in alerts                               # just asked
    os.utime(d / "efork.want", (time.time() - 1500, time.time() - 1500))
    assert "decision-wait:efork" not in box.run("8")[1]                     # 25 min: not yet
    os.utime(d / "efork.want", (time.time() - 1900, time.time() - 1900))
    (d / "e27.json").write_text(json.dumps({"settings": {}, "alert": "E27: arm B failed (rejected): A kept"}))
    alerts = box.run("8")[1]
    assert "decision-wait:efork" in alerts and alerts["decision:e27"].startswith("E27: arm B failed")
    (d / "efork.json").write_text("{}")
    assert "decision-wait:efork" not in box.run("8")[1]                     # answered


@pytest.mark.parametrize("notify, pushed", [("1", True), ("0", False)])
def test_watch_pushes_to_the_phone_on_manual(box, ssh, logdoc, tmp_path, notify, pushed):
    """Plan 51 (F79): a manual step (or a decision-wait alert) also goes to the phone, through deal_watch.notify."""
    (box.root / "state/1/05_serving_check.wait").write_text(str(int(time.time())))
    box.proc("python -m pokesage.eval run --system s0")
    rec = tmp_path / "pushed"
    py = exe(tmp_path / "py", f'#!/bin/sh\necho "$@" >> {rec}\n')   # records the notify call instead of sending it
    r = watch(box, ssh, logdoc, NOTIFY=notify, NOTIFY_PY=str(py))
    assert r.stdout.startswith("MANUAL STEP WAITING")
    assert rec.exists() is pushed and (not pushed or "MANUAL STEP WAITING" in rec.read_text())


# ------------------------------------------------------------------ R12 (plan 55)
def r12_trace(box, rid, metrics: list):
    import gzip
    d = box.root / "runs" / rid
    d.mkdir(parents=True)
    with gzip.open(d / "trace.jsonl.gz", "wt") as f:
        for m in metrics:
            f.write(json.dumps({"name": "llm s2a", "attrs": {"langfuse.observation.type": "generation",
                                                             **({"vllm_metrics": m} if m else {})}}) + "\n")


def test_nometrics_alert_on_r12_runs(box):
    good = {"time_to_first_token_ms": 1.0, "generation_time_ms": 2.0}
    (box.root / "out/runs.map").write_text("r12-q|s2a dev3 on ft-merged\tA\nr12-q|s0 dev3 on ft-merged\tB\n")
    (box.root / "out/runs.done").write_text("A\nB\n")
    r12_trace(box, "A", [good] * 19 + [None])        # 1 in 20: 5%, not more
    r12_trace(box, "B", [good] * 8 + [None] * 2)     # 20%
    _, alerts = box.run("12")
    assert set(k for k in alerts if k.startswith("nometrics")) == {"nometrics:B"}

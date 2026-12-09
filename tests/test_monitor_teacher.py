"""scripts/monitor_teacher.sh: one status block for a live process, then it ends by itself at its time limit."""
import json
import shutil
import sys
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


MAC_ONLY = pytest.mark.skipif(shutil.which("caffeinate") is None, reason="scripts/r4_run.sh is a Mac tool (caffeinate)")


@pytest.fixture(autouse=True)
def _python(monkeypatch):
    """monitor_teacher.sh runs this interpreter (the box and the Colab gate have no .venv/bin/python)."""
    monkeypatch.setenv("PY", sys.executable)


def test_monitor_reports_calls_failures_and_screen_progress_then_ends(tmp_path):
    (tmp_path / "judge").mkdir()
    (tmp_path / "jobs.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n')
    (tmp_path / "results.jsonl").write_text('{"id": "a", "ok": true}\n{"id": "b", "ok": false}\n')
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"ts": "2026-11-26T09:00:00+00:00", "cost_usd": 0.5, "input_tokens": 1000, "cached_tokens": 500}) + "\n")
    (tmp_path / "judge" / "ledger.jsonl").write_text(json.dumps({"ts": "2026-11-26T09:00:00+00:00", "cost_usd": 0.1, "input_tokens": 200, "cached_tokens": 100}) + "\n")
    (tmp_path / "judge" / "screen_total.txt").write_text("4")
    (tmp_path / "judge" / "screen.jsonl").write_text('{"verdict": "pass"}\n{"verdict": "error"}\n')
    out = subprocess.run(["bash", str(ROOT / "scripts" / "monitor_teacher.sh"), "T", str(tmp_path), str(os.getpid()), "1", "1"],
                         capture_output=True, text=True, timeout=60).stdout
    assert "T: 2/3 done" in out and "1 failed" in out and "$0.500" in out and "cache 50.0% (1/1 hits)" in out
    assert "judge (GLM): 1 calls, $0.100, cache 50.0% (1/1 hits)" in out
    assert "screen: 2/4 (50%), 1 pass, 0 fail, 1 errors" in out and "monitor ended" in out


def _c2_dir(tmp_path, reasoning, n=30):
    from tests.test_grounded import ANS, _job
    d = tmp_path / "c2_deepseek-cc"
    d.mkdir(parents=True)
    (d / "jobs.jsonl").write_text("".join(json.dumps({**_job(), "id": f"s{i}"}) + "\n" for i in range(n)))
    (d / "results.jsonl").write_text("".join(json.dumps({"id": f"s{i}", "ok": True, "content": json.dumps(ANS), "reasoning": reasoning}) + "\n"
                                             for i in range(n)))
    return d


def test_monitor_alerts_on_code_fail_rate(tmp_path):
    from pokesage.synth import alerts
    from tests.test_grounded import THINK
    assert alerts.alerts(_c2_dir(tmp_path / "ok", THINK), spend=[]) == []
    bad = alerts.alerts(_c2_dir(tmp_path / "bad", THINK + " Its Speed is 187."), spend=[])
    assert any("code checks fail on 30/30" in a for a in bad)


def test_monitor_alerts_on_meta_talk(tmp_path):
    from pokesage.synth import alerts
    from tests.test_grounded import THINK
    out = alerts.alerts(_c2_dir(tmp_path, THINK + " Need not mention requirements."), spend=[])
    assert any("instruction talk in 30/30" in a for a in out)


def test_monitor_alerts_on_window_spend(tmp_path):
    from datetime import datetime, timezone
    from pokesage.synth import alerts
    out = alerts.alerts(tmp_path, spend=[(datetime.now(timezone.utc), "commandcode", 13.5)])
    assert any("window spend $13.50" in a for a in out)


def test_monitor_exits_when_pid_gone(tmp_path):
    p = subprocess.Popen(["sleep", "0"]); p.wait()   # a pid that is already gone
    out = subprocess.run(["bash", str(ROOT / "scripts" / "monitor_teacher.sh"), "T", str(tmp_path), str(p.pid), "1", "60"],
                         capture_output=True, text=True, timeout=30).stdout
    assert "monitor ended" in out and "alive=no" in out


@MAC_ONLY
def test_r4_run_refuses_on_policy_stop(tmp_path):
    """scripts/r4_run.sh must not start anything while a policy event is unresolved (CLAUDE.md)."""
    import shutil
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "data" / "synth").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "r4_run.sh", repo / "scripts" / "r4_run.sh")
    (repo / "data" / "synth" / "POLICY_STOP.md").write_text("flagged")
    r = subprocess.run(["bash", str(repo / "scripts" / "r4_run.sh"), "c1-pilot"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 3 and "REFUSED" in r.stderr and not (repo / "temp_files").exists()
    r = subprocess.run(["bash", str(repo / "scripts" / "r4_run.sh"), "nope"], capture_output=True, text=True, timeout=30)
    (repo / "data" / "synth" / "POLICY_STOP.md").unlink()
    r = subprocess.run(["bash", str(repo / "scripts" / "r4_run.sh"), "nope"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "unknown step" in r.stderr


def test_monitor_alerts_on_c4_code_fail_and_meta_talk(tmp_path):
    from pokesage.synth import alerts
    d = tmp_path / "c4_pilot_deepseek-1017"
    d.mkdir()
    run = {"id": "c4/two_hop/s1", "kind": "two_hop", "question": "What type is Garchomp?", "on": True,
           "outputs": [[], ["Garchomp is Dragon/Ground."]],
           "final": json.dumps({"answer_type": "answer", "answer": "Dragon/Ground.", "value": None, "game_assumed": [],
                                "assumptions": [], "citations": ["E2"], "confidence": "high", "flags": []})}
    (d / "runs.jsonl").write_text(json.dumps(run) + "\n")
    (d / "results.jsonl").write_text(json.dumps({
        "id": "c4/two_hop/s1", "ok": True,
        "content": json.dumps({"turn_thinks": ["The task asks me to look up Garchomp. " * 6, "Garchomp is Dragon/Ground."], "final": None}),
    }) + "\n")
    out = alerts.alerts(d, spend=[])
    assert any("code checks fail on 1/1" in a for a in out) and any("instruction talk in 1/1" in a for a in out)


def test_monitor_and_alerts_for_c5_eval_dir(tmp_path):
    from datetime import datetime, timezone
    from pokesage.synth import alerts

    d = tmp_path / "20261128T093000Z-s2a-abc123"
    d.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    (d / "manifest.json").write_text(json.dumps({"started": started}))
    (d / "results.jsonl").write_text(
        json.dumps({"id": "q1", "error": None}) + "\n" + json.dumps({"id": "q2", "error": "RuntimeError: boom"}) + "\n"
    )
    (d / "ledger.jsonl").write_text(
        json.dumps({"ts": started, "provider": "openrouter-teacher", "model": "qwen/qwen3.8-flash", "cost_usd": 0.2, "input_tokens": 1000, "cached_tokens": 600}) + "\n"
        + json.dumps({"ts": started, "provider": "commandcode", "model": "z-ai/glm-5.3-flash", "cost_usd": 0.05, "input_tokens": 400, "cached_tokens": 100}) + "\n"
    )
    (d / "trace.jsonl").write_text(
        json.dumps({"name": "llm s2a", "attrs": {"node": "s2a", "retries": 1, "langfuse.observation.output": {"reasoning": "The task asks me to answer."}}}) + "\n"
    )
    env = {**os.environ, "MONITOR_TOTAL": "4"}
    out = subprocess.run(["bash", str(ROOT / "scripts" / "monitor_teacher.sh"), "C5", str(d), str(os.getpid()), "1", "1"],
                         capture_output=True, text=True, timeout=60, env=env).stdout
    assert "C5: 2/4 done (50%), 1 failed, retries 1 (50% of calls), $0.200, cache 60.0% (1/1 hits)" in out
    assert "C5 eval-judge (GLM): 1 calls, $0.050, cache 25.0% (1/1 hits)" in out
    al = alerts.alerts(d, spend=[])
    assert any("run errors on 1/2" in a for a in al) and any("instruction talk in 1/1" in a for a in al)


def test_cap_line_and_alert_count_only_capped_providers_since_the_campaign_start():
    from datetime import timedelta
    from pokesage import settings
    from pokesage.synth import alerts
    cap = settings.load("llm").spend_cap
    t = cap.since + timedelta(minutes=1)
    spend = [(t, "openrouter-teacher", 0.25), (t, "commandcode", 9.0), (cap.since - timedelta(days=1), "openrouter", 9.0)]
    assert alerts.cap_line(spend) == f"spend $0.250 / cap ${cap.usd:.2f}"
    assert not any("cap" in a for a in alerts.alerts(ROOT / "nothing", spend=spend))
    over = [(t, "openrouter-teacher", cap.usd * 0.85)]
    out = alerts.alerts(ROOT / "nothing", spend=over)
    assert any("> 80% of the" in a for a in out) and not any("window spend" in a for a in out)


def test_monitor_shows_smogon_audit_and_other_export_models(tmp_path):
    (tmp_path / "judge").mkdir()
    row = {"ts": "2026-11-28T09:00:00+00:00", "cost_usd": 0.1, "input_tokens": 200, "cached_tokens": 20}
    (tmp_path / "jobs.jsonl").write_text('{"id": "a"}\n')
    (tmp_path / "judge" / "ledger.jsonl").write_text(
        json.dumps({**row, "model": "z-ai/glm-5.3-flash"}) + "\n" + json.dumps({**row, "model": "deepseek/deepseek-v4.1-flash-1017"}) + "\n")
    (tmp_path / "judge" / "smogon_screen.jsonl").write_text('{"verdict": "pass"}\n{"verdict": "fail"}\n')
    out = subprocess.run(["bash", str(ROOT / "scripts" / "monitor_teacher.sh"), "T", str(tmp_path), str(os.getpid()), "1", "1"],
                         capture_output=True, text=True, timeout=60).stdout
    assert "T judge (GLM): 1 calls, $0.100, cache 10.0% (1/1 hits)" in out
    assert "T judge (deepseek/deepseek-v4.1-flash-1017): 1 calls, $0.100, cache 10.0% (1/1 hits)" in out
    assert "T smogon audit: 2 done, 1 pass, 1 fail, 0 errors" in out and "/ cap $" in out


def _stub_repo(tmp_path):
    """A copy of r4_run.sh next to a stub python that records its arguments and, for a new run, makes its dir."""
    import shutil
    repo = tmp_path / "repo"
    for d in ("scripts", ".venv/bin", "runs", "temp_files/r4", "data/synth"):
        (repo / d).mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "r4_run.sh", repo / "scripts" / "r4_run.sh")
    py = repo / ".venv" / "bin" / "python"
    py.write_text('#!/bin/sh\necho "$@"\ncase "$*" in *--resume*) ;; *) mkdir -p runs/20990101T000000Z-new ;; esac\n')
    py.chmod(0o755)
    (repo / "temp_files/r4/canary.txt").write_text("a\nb\nc\n")
    for name, n in (("q2_s2a", 299), ("q2_s2", 199), ("q3_s2a", 7)):
        (repo / f"temp_files/r4/c5_{name}_ids.txt").write_text("".join(f"{i}\n" for i in range(n)))
    return repo


@MAC_ONLY
def test_r4_run_q2_uses_the_q2_ids_and_resumes_the_same_dir(tmp_path):
    import time
    repo = _stub_repo(tmp_path)
    for step, system, total in (("c5-q2-s2a", "s2a", 299), ("c5-q2-s2", "s2", 199)):
        r = subprocess.run(["bash", str(repo / "scripts" / "r4_run.sh"), step], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "RESUME": "abc"})
        assert r.returncode == 0 and "RUN DIR runs/abc" in r.stdout, r.stdout + r.stderr
        assert f"MONITOR_TOTAL={total} scripts/monitor_teacher.sh {step} runs/abc" in r.stdout and " 180 1790" in r.stdout
        assert "judge_batch submit" in r.stdout and "eval grade" not in r.stdout
        time.sleep(1)
        args = (repo / f"temp_files/r4/{step}.log").read_text()
        assert f"--system {system} " in args and f"--ids temp_files/r4/c5_q2_{system}_ids.txt" in args
        assert "--resume abc" in args and "--no-grade --workers 12" in args
    r = subprocess.run(["bash", str(repo / "scripts" / "r4_run.sh"), "c5-q2-s2a"], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "IDS": "temp_files/r4/canary.txt"})
    assert "RUN DIR runs/20990101T000000Z-new" in r.stdout and "MONITOR_TOTAL=3 " in r.stdout
    args = (repo / "temp_files/r4/c5-q2-s2a.log").read_text()
    assert "--ids temp_files/r4/canary.txt" in args and "--resume" not in args


def test_monitor_shows_batch_progress_and_does_not_call_a_waiting_batch_idle(tmp_path):
    (tmp_path / "judge").mkdir()
    (tmp_path / "jobs.jsonl").write_text('{"id": "a"}\n')
    old = tmp_path / "ledger.jsonl"
    old.write_text(json.dumps({"ts": "2026-11-26T09:00:00+00:00", "cost_usd": 0.1}) + "\n")
    os.utime(old, (1, 1))   # nothing in the ledger for ages: the batch's polls are the sign of life
    rows = [{"id": "batch-aaaa1111", "status": "in_progress", "completed": 0, "total": 224, "elapsed_s": 60},
            {"id": "batch-aaaa1111", "status": "in_progress", "completed": 120, "total": 224, "elapsed_s": 240}]
    (tmp_path / "judge" / "batches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = subprocess.run(["bash", str(ROOT / "scripts" / "monitor_teacher.sh"), "T", str(tmp_path), str(os.getpid()), "1", "1"],
                         capture_output=True, text=True, timeout=60).stdout
    assert "T batch aaaa1111: in_progress 120/224, 4 min" in out and out.count("T batch") >= 1 and "NO CALL" not in out


@MAC_ONLY
def test_r4_run_has_q3_q4_and_no_step_that_regenerates_a_finished_quarter(tmp_path):
    repo = _stub_repo(tmp_path)
    run = lambda step: subprocess.run(["bash", str(repo / "scripts" / "r4_run.sh"), step], capture_output=True, text=True, timeout=60)
    r = run("c5-q3-s2a")
    assert r.returncode == 0 and "MONITOR_TOTAL=7 " in r.stdout, r.stdout + r.stderr
    assert "--ids temp_files/r4/c5_q3_s2a_ids.txt" in (repo / "temp_files/r4/c5-q3-s2a.log").read_text()
    r = run("c5-q4-s2")   # its id list is missing: refuse rather than run the whole dataset
    assert r.returncode == 2 and "no id list" in r.stderr
    for step in ("c5-rest-s2a", "c5-rest-s2", "c5-full-s2a", "c5-full-s2"):
        assert run(step).returncode == 2, step


def test_a_resumed_runs_monitor_judges_idle_and_eta_from_this_session(tmp_path):
    import time
    from datetime import datetime, timedelta, timezone
    d = tmp_path / "run"
    d.mkdir()
    now = datetime.now(timezone.utc)
    (d / "manifest.json").write_text(json.dumps({"started": (now - timedelta(hours=1)).isoformat()}))
    (d / "results.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "error": None}) + "\n" for i in range(20)))
    row = lambda t: json.dumps({"ts": t.isoformat(), "model": "qwen", "cost_usd": 0.001}) + "\n"
    old = "".join(row(now - timedelta(hours=1)) for _ in range(40))
    (d / "ledger.jsonl").write_text(old)
    os.utime(d / "ledger.jsonl", (time.time() - 3600,) * 2)
    mon = lambda: subprocess.run(["bash", str(ROOT / "scripts" / "monitor_teacher.sh"), "R", str(d), str(os.getpid()), "1", "1"],
                                 capture_output=True, text=True, timeout=60, env={**os.environ, "MONITOR_TOTAL": "100"}).stdout
    assert "NO CALL" not in mon()
    # 60 new calls over the last minute at 2 calls a row: 80 rows left take under 4 minutes, not hours
    (d / "ledger.jsonl").write_text(old[:0] + old + "".join(row(now - timedelta(seconds=60 - i)) for i in range(60)))
    (d / "results.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "error": None}) + "\n" for i in range(50)))
    out = mon()
    assert any(f"ETA {m} min" in out for m in range(0, 5)), out

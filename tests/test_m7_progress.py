"""scripts/m7/ops/progress.py (plan 48): the 30-min snapshot reads rows, errors and measured cache per system from a
box's runs/ and traces, and telemetry for tok/s and the ETA. No network: the vLLM counter line says the server is down."""
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def span(inp, cached=None):
    a = {"input_tokens": inp, "output_tokens": 10, "langfuse.observation.input": "[]"}
    if cached is not None:
        a["cached_tokens"] = cached
    return json.dumps({"name": "llm", "attrs": a}) + "\n"


def make(tmp: Path, cached=True) -> Path:
    root = tmp / "box"
    (root / "scripts/m7").mkdir(parents=True)
    (root / "scripts/m7/env.sh").write_text('TOKENS_PER_Q=${TOKENS_PER_Q:-"s2:on=1000 s2a:on=100"}\n')
    (root / "out").mkdir()
    (root / "state").mkdir()
    (root / "state/current").write_text("p8 15_dev_w1\n")
    (root / "out/runs.map").write_text("v3-dev-w1|s2 dev3 on ft-a\tA\nv3-dev-w1|s2a dev3 on ft-a\tB\n")
    (root / "out/runs.done").write_text("B\n")
    for rid, n, err, spans in (("A", 100, 2, [(2000, 576), (3000, 1152)]), ("B", 300, 0, [(1000, 0)])):
        d = root / "runs" / rid
        d.mkdir(parents=True)
        (d / "results.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "error": "x" if i < err else None}) + "\n"
                                                 for i in range(n)))
        (d / "trace.jsonl").write_text("".join(span(i, c if cached else None) for i, c in spans) + '{"half a line')
    now = datetime.now(timezone.utc)
    rows = ["utc,gpu_util,running,preemptions,temp_c,gen_tokens"]
    for k, m in enumerate((20, 10, 0)):   # 600 tok/s over the last 20 min
        rows.append(f"{(now - timedelta(minutes=m)).strftime('%Y-%m-%dT%H:%M:%SZ')},{90 if k else 60},48,0,70,{k * 360000}")
    (root / "out/telemetry.csv").write_text("\n".join(rows) + "\n")
    return root


def run(root: Path) -> str:
    env = {**os.environ, "M7_ROOT": str(root), "M7_OUT": str(root / "out"), "VLLM_URL": "http://127.0.0.1:9"}
    env.pop("M7_LIMIT", None)
    env.pop("TOKENS_PER_Q", None)
    r = subprocess.run([sys.executable, str(REPO / "scripts/m7/ops/progress.py")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_rows_errors_cache_and_eta(tmp_path):
    out = run(make(tmp_path))
    assert "step: p8 15_dev_w1" in out
    assert "100/300  err 2" in out and "300/300  err 0" in out and "DONE" in out
    assert "rows 400/600, errors 2" in out
    # s2: (576 + 1152) / 5000 = 34.6%; s2a: 0 / 1000
    assert "prefix cache by system (measured): s2 34.6%, s2a 0.0%" in out
    assert "600 gen tok/s" in out and "< 80% on 33% of samples" in out
    assert "0.20M output tokens left" in out   # 200 s2 questions x 1000, s2a is done
    assert "server not up" in out


def test_blank_telemetry_cells_do_not_crash(tmp_path):
    # R8 2026-12-02: with vLLM down, telemetry.sh writes empty counter cells and the snapshot crashed (ValueError)
    root = make(tmp_path)
    t = root / "out/telemetry.csv"
    lines = t.read_text().splitlines()
    t.write_text("\n".join(lines[:-1] + [",".join(lines[-1].split(",")[:2] + ["", "", "", ""])]) + "\n")
    assert "rows 400/600" in run(root)


def test_spans_without_cached_tokens_say_not_reported(tmp_path):
    assert "CACHE NOT REPORTED" in run(make(tmp_path, cached=False))


def test_progress_reads_the_real_cached_tokens_span(tmp_path):
    # plan 49 Task 2 step 6: a real R8 vLLM span (07_tripwire, ft-all65) with integer cached_tokens 5,760 of 6,238
    root = make(tmp_path)
    real = json.loads((REPO / "tests/fixtures/vllm_cached_tokens_span.json").read_text())
    assert isinstance(real["attrs"]["cached_tokens"], int)
    (root / "runs/A/trace.jsonl").write_text(json.dumps(real) + "\n")
    assert "prefix cache by system (measured): s2 92.3%" in run(root)


def test_mac_wrapper_adds_credit_runway_and_graded_count(tmp_path):
    """ops/progress.sh (the Mac's 30-min check-in): the box's snapshot over ssh, then credit, runway and graded runs."""
    import os
    import subprocess
    from test_m7_ops import FAKE_SSH, exe
    box = tmp_path / "box"
    (box / "scripts/m7/ops").mkdir(parents=True)
    (box / "scripts/m7/ops/progress.py").write_text("print('step: p8 06_arms_65')\n")
    (box / "runs/finetune/all").mkdir(parents=True)   # plan 49: the training block comes over as a tar
    (box / "runs/finetune/all/status.json").write_text('{"step": 40, "max_steps": 390, "time": "2026-12-02T10:00:00"}')
    (box / "runs/finetune/all/run_config.json").write_text('{"stop_at": 65}')
    vast = exe(tmp_path / "vastai", "#!/bin/sh\necho '{\"credit\": 25.0}'\n")
    env = {**os.environ, "SSH": str(exe(tmp_path / "fake_ssh", FAKE_SSH)), "T": str(tmp_path), "M7_ROOT": str(box),
           "VASTAI": str(vast), "PRICE": "0.6", "RETRY_S": "0"}
    r = subprocess.run(["bash", str(Path(__file__).resolve().parents[1] / "scripts/m7/ops/progress.sh"), "99"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0 and "step: p8 06_arms_65" in r.stdout, r.stderr
    assert "train: all step 40/390 (stop at 65)" in r.stdout and "phase 99: " in r.stdout, r.stdout + r.stderr
    (Path(__file__).resolve().parents[1] / "logs/progress_train_99.json").unlink(missing_ok=True)
    assert "graded on the Mac: 0 runs (phase 99); credit $25.0 (runway 40.0 h to the $1 reserve)" in r.stdout

"""scripts/m7/ops/progress_train.py (plan 49): the Mac-side training/efficiency block of the R8 snapshot. Pure function
over the box files progress.sh tars over; no network."""
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/m7/ops"))
import progress_train as pt  # noqa: E402

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc).timestamp()


def metrics(losses, tps=2600.0, start=10, val=None):
    lines = [{"step": start + 10 * i, "loss": x, "lr": 9e-5, "grad_norm": 0.4, "tokens_per_s": tps}
             for i, x in enumerate(losses)]
    if val:
        lines.append({"step": val[0], "eval_all_loss": val[1]})
    return "".join(json.dumps(x) + "\n" for x in lines)


def status(step, t=NOW, max_steps=390):
    stamp = datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return json.dumps({"step": step, "max_steps": max_steps, "time": stamp})


def telem(rows):
    head = "utc,gpu_util,mem_used_mib,mem_total_mib,power_w,temp_c,running,waiting,kv_usage,preemptions,prompt_tokens,gen_tokens"
    out = [head]
    for mins_ago, mem, prompt, gen in rows:
        t = datetime.fromtimestamp(NOW - 60 * mins_ago, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        out.append(f"{t},95,{mem},46068,330,72,40,12,0.62,0,{prompt},{gen}")
    return "\n".join(out) + "\n"


def files(**kw):
    """path -> (text, mtime)"""
    return {k.replace("__", "/").replace("_DOT_", "."): (v, NOW) for k, v in kw.items()}


def run_files(arm_step=100, stop_at=195):
    return {
        "runs/finetune/all/status.json": (status(arm_step), NOW),
        "runs/finetune/all/run_config.json": (json.dumps({"stop_at": stop_at}), NOW),
        "runs/finetune/all/train_metrics.jsonl": (metrics([1.4, 1.3, 1.2, 1.1, 1.0, 0.95, 0.9, 0.9, 0.9, 0.88],
                                                          val=(100, 0.87)), NOW),
    }


def test_train_line_reports_speed_loss_and_eta():
    prev = {"all": [80, NOW - 800]}   # 20 steps in 800 s = 40 s/step
    lines, state = pt.summarise(run_files(), NOW, 0.497, prev)
    t = next(x for x in lines if x.startswith("train: "))
    assert "all step 100/390 (stop at 195)" in t
    assert "40.0 s/step" in t and "2600 tok/s" in t
    assert "loss 0.880" in t and "first-50 mean 1.200" in t and "val 0.870 @100" in t
    eta = datetime.fromtimestamp(NOW + 95 * 40, timezone.utc) + timedelta(hours=5, minutes=30)
    assert f"ETA step 195 {eta:%H:%M} IST" in t
    assert state["all"][0] == 100


def test_first_snapshot_has_no_measured_speed_yet():
    lines, _ = pt.summarise(run_files(), NOW, None, {})
    assert "s/step ?" in next(x for x in lines if x.startswith("train: "))


def test_train_flags_nan_and_slow():
    f = run_files()
    f["runs/finetune/all/train_metrics.jsonl"] = (metrics([1.4, 1.3, float("nan")], tps=1500.0), NOW)
    lines, _ = pt.summarise(f, NOW, None, {})
    flags = next(x for x in lines if x.startswith("train flags:"))
    assert "NaN/inf loss" in flags and "tok/s < 2000" in flags


def test_loss_rise_is_flagged():
    f = run_files()
    f["runs/finetune/all/train_metrics.jsonl"] = (metrics([1.0, 1.0, 1.0, 1.0, 1.0, 1.6, 1.7]), NOW)
    lines, _ = pt.summarise(f, NOW, None, {})
    assert "loss > 1.5x first-50" in next(x for x in lines if x.startswith("train flags:"))


def test_gpu_line_flags_memory_over_90():
    f = run_files()
    f["out/telemetry.csv"] = (telem([(40, 30000, 0, 0), (20, 42500, 0, 0), (5, 41000, 0, 0)]), NOW)
    g = next(x for x in pt.summarise(f, NOW, None, {})[0] if x.startswith("gpu: "))
    assert "mem peak 41.5/45.0 GiB (92%)" in g and "!! mem > 90%" in g


def test_serving_line_from_telemetry_deltas():
    f = {"out/telemetry.csv": (telem([(20, 40000, 1_000_000, 100_000), (0, 40000, 13_000_000, 820_000)]), NOW)}
    s = next(x for x in pt.summarise(f, NOW, None, {})[0] if x.startswith("serving: "))
    assert "prompt 10000 tok/s" in s and "gen 600 tok/s" in s and "KV 62%" in s and "waiting 12" in s


def test_serving_line_skipped_when_counters_flat():
    f = {"out/telemetry.csv": (telem([(20, 40000, 5, 5), (0, 40000, 5, 5)]), NOW)}
    assert not any(x.startswith("serving: ") for x in pt.summarise(f, NOW, None, {})[0])


def test_training_left_counts_unmarked_steps_and_dropped_arm():
    f = {"runs/finetune/all/status.json": (status(65), NOW), "runs/finetune/mlp/status.json": (status(65), NOW - 5),
         "state/8/06_arms_65": ("", NOW), "state/8/07_tripwire": ("", NOW), "state/settings.env": ("ARMS=mlp\n", NOW),
         "out/costs.jsonl": (json.dumps({"phase": 8, "seconds": 7200, "usd": 1.0}) + "\n"
                             + json.dumps({"phase": 7, "seconds": 9999, "usd": 9.0}) + "\n", NOW)}
    p = next(x for x in pt.summarise(f, NOW, 0.5, {"all": [55, NOW - 400]})[0] if x.startswith("phase 8: "))
    # 08: mlp only, 65 -> 195 = 130; 11: 195 -> 390 = 195; 325 steps at 40 s/step
    assert "2.0 h used of EST 26 / fuse 39" in p   # plan 51: EST_H[8] 26 and "$1.00 spent" in p
    assert "training left 325 steps" in p and "3.6 h" in p


def test_phase_line_counts_only_its_own_phase():
    """R12 (2026-12-07): the readout summed R8's restored costs ("7 h used") at the start of phase 12."""
    f = {"out/costs.jsonl": (json.dumps({"phase": 8, "seconds": 25200, "usd": 3.5}) + "\n"
                             + json.dumps({"phase": 12, "seconds": 1800, "usd": 0.3}) + "\n", NOW)}
    p = next(x for x in pt.summarise(f, NOW, None, {}, phase=12)[0] if x.startswith("phase 12: "))
    assert p.startswith("phase 12: 0.5 h used") and "$0.30 spent" in p and "training left" not in p


def test_missing_files_print_dash_not_crash():
    lines, _ = pt.summarise({}, NOW, None, {})
    assert lines[0] == "train: -"


def test_cli_reads_a_tar_on_stdin(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, (text, _) in run_files().items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), int(NOW)
            tar.addfile(info, io.BytesIO(data))
    r = subprocess.run([sys.executable, str(REPO / "scripts/m7/ops/progress_train.py"), "--state",
                        str(tmp_path / "s.json")], input=buf.getvalue(), capture_output=True)
    assert r.returncode == 0, r.stderr
    assert b"train: all step 100/390" in r.stdout
    assert json.loads((tmp_path / "s.json").read_text())["all"][0] == 100


def test_old_phase_runs_are_ignored():
    # R8 2026-12-02: the Drive restore brought Phase 2's runs/finetune/main-r16mlp, and it showed as the active run
    f = run_files()
    f["runs/finetune/main-r16mlp/status.json"] = (status(1561, max_steps=1561), NOW + 60)
    lines, state = pt.summarise(f, NOW, None, {})
    assert lines[0].startswith("train: all step 100/390") and "main-r16mlp" not in state

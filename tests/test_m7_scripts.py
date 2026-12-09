"""The M7 box scripts (scripts/m7): they parse, and their dry runs work on a machine with no GPU and no network."""
import json
import math
import re
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from data_deps import EVAL_SETS

M7 = Path(__file__).resolve().parents[1] / "scripts" / "m7"
THINK_OFF = {"base": "pokesage-agent-vllm", "thinking": False, "max_tokens": 4096,
             "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}


def sh(*args, **env):
    full = {**os.environ, "M7_OUT": "/nonexistent-m7-out", **{k: str(v) for k, v in env.items()}}
    return subprocess.run(["bash", *map(str, args)], capture_output=True, text=True, env=full, check=True).stdout


@pytest.mark.parametrize("script", sorted(M7.glob("*.sh")), ids=lambda p: p.name)
def test_bash_syntax(script):
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.parametrize("script", sorted(p for p in M7.glob("*.sh") if p.name != "env.sh"), ids=lambda p: p.name)
def test_scripts_are_executable(script):
    # steps call "$M/serve.sh" etc. directly, and git archive keeps the mode: without +x they fail with 126
    assert os.access(script, os.X_OK)


@pytest.mark.parametrize("phase", ["1", "2", "3", "4", "7", "8", "9", "12"])
def test_m7_dry_run_lists_steps_and_skips_done(tmp_path, phase):
    rows = [l.split() for l in sh(M7 / "m7.sh", "--dry-run", phase, M7_STATE=tmp_path).splitlines()
            if l.split()[:1] in (["todo"], ["done"])]
    steps = [r[1] for r in rows]
    assert len(steps) >= 4 and all(r[0] == "todo" for r in rows)
    assert steps[-1].endswith("end_phase") and len(set(steps)) == len(steps)
    (tmp_path / phase).mkdir(exist_ok=True)
    (tmp_path / phase / steps[1]).touch()
    status = {l.split()[1]: l.split()[0] for l in sh(M7 / "m7.sh", "--dry-run", phase, M7_STATE=tmp_path).splitlines()
              if l.split()[:1] in (["todo"], ["done"])}
    assert status[steps[1]] == "done" and status[steps[0]] == "todo" and list(status) == steps
    assert not (tmp_path / "settings.env").exists()   # a dry run writes nothing but what the test touched


def test_m7_dry_run_end_phase(tmp_path):
    out = sh(M7 / "m7.sh", "--dry-run", "end-phase", M7_STATE=tmp_path)
    assert "rclone copy" in out and "vastai destroy" in out and "rsync" not in out   # destroy by default (plan 20)


@pytest.mark.parametrize("matrix,runs", [("base-dev", 14), ("ft-dev", 14), ("test-on", 8), ("test-off", 8),
                                         ("shuf-dev", 2), ("pilot", 4), ("sweep", 4), ("presence", 4),
                                         ("base-v3", 12)])
def test_bench_dry_run(tmp_path, matrix, runs):
    lines = [l for l in sh(M7 / "bench.sh", "--dry-run", matrix, C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
             .splitlines() if "pokesage.eval run" in l]
    assert len(lines) == runs
    assert "--system s2 " in lines[0] or matrix == "shuf-dev"   # S2, the longest, starts first
    workers = [int(l.split("--workers ")[1].split()[0]) for l in lines]
    assert 1 <= min(workers) and max(workers) <= 60 and workers[0] == max(workers)   # one pool of 1.25 C (plan 26)
    assert len({l.split()[0] for l in lines}) == 1 and lines[0].startswith("EVAL_SLOTS=")
    for l in lines:
        assert "--no-grade" in l and "--retrieval-config configs/retrieval_qwen.yaml" in l and "--resume " in l
        assert "--max-error-share 0.10 " in l
        agent = json.loads(l.split("--agent '")[1].split("'")[0])
        if agent.get("thinking") is False:
            assert {k: v for k, v in agent.items() if k != "model"} == THINK_OFF
        else:
            assert agent["base"] == "pokesage-agent-vllm"
        assert agent.get("model") in (None, "ft-main", "ft-shuf")
    assert not (tmp_path / "runs.map").exists()   # the dry run only prints


def test_bench_only_sys_keeps_the_matrix_keys_and_e1_check(tmp_path):
    # Phase 2 experiment B (user 2026-11-24): ft-main's S0 runs first, keyed as ft-dev rows so F reuses them; epoch_1
    # (served as ft-e1) on the same S0 dev rows, thinking on and off
    out = sh(M7 / "bench.sh", "--dry-run", "ft-dev", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path, ONLY_SYS="s0")
    keys = [l[4:] for l in out.splitlines() if l.startswith("key ")]
    assert keys == ["ft-dev|s0 dev on ft-main", "ft-dev|s0 dev off ft-main", "ft-dev|s0 adversarial on ft-main"]
    e1 = sh(M7 / "bench.sh", "--dry-run", "e1-check", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    assert [l[4:] for l in e1.splitlines() if l.startswith("key ")] == ["e1-check|s0 dev on ft-e1",
                                                                         "e1-check|s0 dev off ft-e1"]
    assert '"model":"ft-e1"' in e1


def test_bench_alpha_check_matrix(tmp_path):
    # plan 28: the final adapter at α 32/24/16 on S2a dev on + S0 dev on/off, full dev (paired against base by id)
    out = sh(M7 / "bench.sh", "--dry-run", "alpha-check", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    keys = [l[4:] for l in out.splitlines() if l.startswith("key ")]
    assert len(keys) == 9 and keys[0] == "alpha-check|s2a dev on ft-a32"
    assert {k.split()[-1] for k in keys} == {"ft-a32", "ft-a24", "ft-a16"}
    assert sum("|s2a dev on " in k for k in keys) == 3 and sum("|s0 dev off " in k for k in keys) == 3
    assert '"model":"ft-a16"' in out and "--limit" not in out


def test_bench_salvage_matrix(tmp_path):
    # plan 29: α 12/8, the MLP-only half, and the hybrid (base searches, ft-a32 writes the answer), longest first
    out = sh(M7 / "bench.sh", "--dry-run", "salvage", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    keys = [l[4:] for l in out.splitlines() if l.startswith("key ")]
    assert keys == ["salvage|" + k for k in (
        "s2a dev on hyb:ft-a32", "s2a dev on ft-a12", "s2a dev on ft-a8", "s2a dev on ft-mlp", "naive_rag dev on ft-a32",
        "s0 dev on ft-a12", "s0 dev on ft-a8", "s0 dev on ft-mlp", "s0 dev off ft-a12", "s0 dev off ft-a8", "s0 dev off ft-mlp")]
    hyb = json.loads(next(l for l in out.splitlines() if "--agent" in l and "compose_model" in l).split("--agent '")[1].split("'")[0])
    assert hyb == {"base": "pokesage-agent-vllm", "compose_model": "ft-a32"}   # tool turns stay on the base model
    assert "--limit" not in out


def test_bench_ft_dev_named_variant(tmp_path):
    # plan 29: F runs under the winner's own name, so no old `ft-dev|… ft-main` run (α 32) is resumed by mistake
    env = dict(C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    keys = lambda out: [l[4:] for l in out.splitlines() if l.startswith("key ")]
    named = keys(sh(M7 / "bench.sh", "--dry-run", "ft-dev", FT_DEV_MODEL="ft-a32", FT_DEV_AGENT_MODEL="hyb:ft-a32", **env))
    assert len(named) == 14
    for k in named:
        sys_ = k.split("|")[1].split()[0]
        want = "hyb:ft-a32" if sys_ in ("s2", "s2a") else "ft-a32"
        assert k.split()[3] == want, k
    default = keys(sh(M7 / "bench.sh", "--dry-run", "ft-dev", **env))
    assert len(default) == 14 and all(k.split()[3] == "ft-main" for k in default)


def test_bench_dry_run_reuses_run_ids_from_the_map(tmp_path):
    first = sh(M7 / "bench.sh", "--dry-run", "pilot", M7_OUT=tmp_path, M7_STATE=tmp_path)
    ids = [l.split("--resume ")[1].split()[0] for l in first.splitlines() if "--resume " in l]
    key = [l for l in first.splitlines() if l.startswith("key ")][0][4:]
    (tmp_path / "runs.map").write_text(f"{key}\t20990101T000000Z-s2-abcdef\n")
    again = sh(M7 / "bench.sh", "--dry-run", "pilot", M7_OUT=tmp_path, M7_STATE=tmp_path)
    assert "--resume 20990101T000000Z-s2-abcdef " in again and len(set(ids)) == len(ids)


def test_end_phase_never_stops_the_box_when_the_drive_copy_fails(tmp_path):
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "rclone").write_text("#!/bin/sh\nexit 1\n")
    (stubs / "vastai").write_text(f"#!/bin/sh\ntouch {tmp_path}/vastai_called\n")
    for f in stubs.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "M7_BOX": "1", "M7_NO_WAIT": "1",
           "M7_OUT": str(tmp_path / "out"), "M7_STATE": str(tmp_path / "state"), "CONTAINER_ID": "1",
           "VAST_API_KEY": "k"}
    r = subprocess.run(["bash", str(M7 / "m7.sh"), "end-phase"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and not (tmp_path / "vastai_called").exists()


def test_end_phase_dry_run_never_prints_the_key(tmp_path):
    out = sh(M7 / "m7.sh", "--dry-run", "end-phase", M7_STATE=tmp_path, CONTAINER_ID="1", VAST_API_KEY="sekrit-key")
    assert "sekrit-key" not in out


def test_bench_refuses_a_run_that_is_already_running(tmp_path):
    rid = "20990101T000000Z-s0-abcdef"
    (tmp_path / "runs.map").write_text(f"shuf-dev|s0 dev on ft-shuf\t{rid}\n")
    fake = subprocess.Popen(["bash", "-c", f'exec -a "python --resume {rid} --agent x" sleep 30'])
    # a copied tree with a stub python: on the box the real .venv-serve exists, and the real bench.sh started real
    # evals there (2 NaiveRAG runs, 384/384 rows errored, in the box's runs/ and on Drive; found 2026-11-22, plan 22)
    d, env = box(tmp_path)
    py = tmp_path / ".venv-serve" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\nexit 0\n")
    py.chmod(0o755)
    try:
        r = subprocess.run(["bash", str(d / "bench.sh"), "shuf-dev"], capture_output=True, text=True,
                           env={**env, "M7_OUT": str(tmp_path), "M7_STATE": str(tmp_path)})
    finally:
        fake.kill()
    assert r.returncode != 0 and f"run {rid} is already running" in r.stderr
    assert f"start shuf-dev|s0" not in r.stdout   # no second writer started


def test_env_pins_the_flashinfer_sampler():
    # R7 ran the native sampler (CUDA 12.1 image); R8/R9 use FlashInfer again (user, 2026-12-01; roadmap F35)
    out = subprocess.run(["bash", "-c", f". {M7}/env.sh; echo $VLLM_USE_FLASHINFER_SAMPLER"], capture_output=True,
                         text=True, check=True, env={k: v for k, v in os.environ.items() if k != "VLLM_USE_FLASHINFER_SAMPLER"})
    assert out.stdout.strip() == "1"


def test_settings_env_last_line_without_newline_counts(tmp_path):
    (tmp_path / "settings.env").write_text("C=32\nLR=2e-4")
    out = subprocess.run(["bash", "-c", f". {M7}/env.sh; echo $C $LR"], capture_output=True, text=True, check=True,
                         env={**{k: v for k, v in os.environ.items() if k not in ("C", "LR")}, "M7_STATE": str(tmp_path)})
    assert out.stdout.split() == ["32", "2e-4"]


# m7 decisions the runner exports (settings.env, phase defaults): on the box, box_checks runs this suite inside m7.sh,
# so they leaked in (R7 2026-12-01: GRAD_CKPT=unsloth and GRADE_LANE=mac failed two tests)
M7_SETTINGS = ("GRADE_LANE", "GRADE_PAR", "C", "PREFIX_CACHE", "PRESENCE_ON", "PRESENCE_OFF", "EMBEDDER", "GPU_UTIL",
               "SWEEP_TAG", "GRAD_CKPT", "SERVE_MODE", "LR", "RENDERING", "FT_MAIN", "FT_SHUF", "CONV1D",
               "PREFIX_MATCH_UNIT", "MAX_ERR_SHARE", "SMOKE_OF", "MODELS", "ARMS", "WINNER", "SCAN_BEST",
               "SCAN_260", "FINALISTS", "CANDIDATES", "SURVIVORS", "PICK", "MAX_BATCH_TOKENS", "MAX_LEN", "TRAIN_DATA")


def box(tmp_path, **stubs):
    """A copy of scripts/m7 under tmp_path (env.sh puts ROOT there), with some scripts replaced by stubs."""
    d = tmp_path / "scripts" / "m7"
    d.mkdir(parents=True)
    for f in M7.glob("*.sh"):
        (d / f.name).write_text(stubs.get(f.stem, f.read_text()))
        (d / f.name).chmod(0o755)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "finetune.yaml").write_text((M7.parents[1] / "configs" / "finetune.yaml").read_text())
    env = {k: v for k, v in os.environ.items()
           if k not in ("VAST_API_KEY", "CONTAINER_API_KEY", "FUSE_H", *M7_SETTINGS) and not k.startswith("_M7F_")}
    return d, {**env, "M7_BOX": "1", "M7_OUT": str(tmp_path / "out"), "M7_STATE": str(tmp_path / "state"),
               "VLLM_API_KEY": "k", "CMD_API_KEY": "k"}


def test_failed_step_and_fuse_show_in_status(tmp_path):
    d, env = box(tmp_path, setup="#!/bin/sh\nexit 7\n")
    r = subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env=env)
    assert r.returncode == 7 and not (tmp_path / "state" / "1" / "01_setup").exists()
    assert (tmp_path / "state" / "current").read_text().split() == ["p1", "FAILED", "01_setup", "rc=7"]
    status = subprocess.run(["bash", str(d / "status.sh"), "--once"], capture_output=True, text=True, env=env).stdout
    assert "RUNNER STOPPED: FAILED 01_setup rc=7" in status and "STALL" not in status
    r = subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env={**env, "FUSE_H": "0.0001"})
    assert r.returncode == 3 and "FUSE" in (tmp_path / "state" / "current").read_text()
    status = subprocess.run(["bash", str(d / "status.sh"), "--once"], capture_output=True, text=True, env=env).stdout
    assert "RUNNER STOPPED: FUSE before 01_setup" in status


def test_grade_lane_skips_sweep_runs(tmp_path):
    d, env = box(tmp_path)
    py = tmp_path / ".venv-serve" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/graded\n')
    py.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    (out / "runs.map").write_text("sweep/c32|s2 dev on base --limit 40\tid-sweep\nsweep/prefix|s0 dev on base --limit 40\t"
                                  "id-prefix\npresence/p15|s2 dev on base --pilot\tid-presence\nsmoke|s0 dev on base --limit 2\tid-smoke\n")
    (out / "runs.done").write_text("id-sweep\nid-prefix\nid-presence\nid-smoke\n")
    subprocess.run(["bash", str(d / "grade.sh"), "--once"], check=True, env=env)
    # 8 judge calls per run x GRADE_PAR 4 runs = 32 in flight, the rate proven on the Mac (Pause 1: 176 rows in 35 s)
    assert (tmp_path / "graded").read_text().split() == ["-m", "pokesage.eval", "grade", "runs/id-presence",
                                                         "--workers", "8"]


def run_step(tmp_path, phase, done, rclone="#!/bin/sh\nexit 0\n", **stubs):
    """m7.sh PHASE in a copied tree with the lanes stubbed and the steps in `done` already marked."""
    log = tmp_path / "calls"
    rec = f'#!/bin/sh\necho "$(basename "$0") $*" >> {log}\n'
    d, env = box(tmp_path, telemetry=rec, status=rec, grade=rec, **{"serve": rec, **stubs})
    (tmp_path / "state" / phase).mkdir(parents=True)
    for s in done:
        (tmp_path / "state" / phase / s).touch()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "rclone").write_text(rclone)
    (bin_ / "rclone").chmod(0o755)
    r = subprocess.run(["bash", str(d / "m7.sh"), phase], capture_output=True, text=True,
                       env={**env, "PATH": f"{bin_}:{env['PATH']}", "SERVE_MODE": "merged"})
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_merged_test_run_stops_when_the_base_server_fails(tmp_path):
    serve = f'#!/bin/sh\necho "serve.sh $*" >> {tmp_path}/calls\n[ "$1" = base ] && exit 1\nexit 0\n'
    r, calls = run_step(tmp_path, "3", ["01_box_checks", "02_health", "02b_smoke"], serve=serve,
                        bench=f'#!/bin/sh\necho "bench.sh $*" >> {tmp_path}/calls\n')
    assert r.returncode == 1 and not (tmp_path / "state" / "3" / "03_test_on").exists()
    assert "serve.sh base" in calls and not any(c.startswith(("bench.sh", "serve.sh merged")) for c in calls)
    assert (tmp_path / "state" / "current").read_text().startswith("p3 FAILED 03_test_on")


def test_train_step_passes_the_grad_ckpt_decision(tmp_path):
    py = tmp_path / ".venv-train" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\necho "train $*" >> {tmp_path}/calls\n')
    py.chmod(0o755)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "settings.env").write_text("GRAD_CKPT=off\n")
    r, calls = run_step(tmp_path, "2", ["01_box_checks", "02_train_venv", "03_memory_probe"])
    assert any(c.startswith("train -m pokesage.finetune.train --run smoke") and c.endswith("--grad-ckpt off") for c in calls), (calls, r.stderr)


def test_training_step_with_final_is_marked_not_retrained(tmp_path):
    (tmp_path / "runs" / "finetune" / "smoke" / "final").mkdir(parents=True)
    r, calls = run_step(tmp_path, "2", ["01_box_checks", "02_train_venv", "03_memory_probe"])
    assert r.returncode == 0 and "training smoke is done" in r.stdout
    assert (tmp_path / "state" / "2" / "04_smoke_train").exists() and "serve.sh stop" not in calls


def test_judge_lane_runs_on_the_box_unless_grade_lane_is_mac(tmp_path):
    # default box: the lane grades while the GPU works and needs a (throwaway) CMD_API_KEY; mac: no key, no lane
    rec = f'#!/bin/sh\necho "$(basename "$0") $*" >> {tmp_path}/calls\n'
    d, env = box(tmp_path, telemetry=rec, status=rec, grade=rec, serve=rec)
    env.pop("CMD_API_KEY")
    (tmp_path / "state" / "1").mkdir(parents=True)
    for s in ("01_setup", "02_box_checks", "03_preembed"):
        (tmp_path / "state" / "1" / s).touch()
    r = subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "CMD_API_KEY" in r.stderr
    r = subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env={**env, "GRADE_LANE": "mac"})
    assert r.returncode == 0 and "MANUAL 1/04_template_parity" in r.stdout
    time.sleep(1)   # lanes start in the background: give a wrongly started grade lane time to log
    calls = (tmp_path / "calls").read_text()
    assert "telemetry.sh" in calls and "grade.sh" not in calls
    r = subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env={**env, "CMD_API_KEY": "k"})
    for _ in range(50):   # lanes start in the background: wait for the stub to log
        if "grade.sh" in (tmp_path / "calls").read_text():
            break
        time.sleep(0.1)
    assert r.returncode == 0 and "grade.sh" in (tmp_path / "calls").read_text()


def test_grade_lane_grades_runs_in_parallel(tmp_path):
    d, env = box(tmp_path)
    py = tmp_path / ".venv-serve" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\nsleep 1\necho "$4" >> {tmp_path}/graded\n')
    py.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    ids = [f"id{i}" for i in range(4)]
    (out / "runs.map").write_text("".join(f"base-dev|s0 dev on base\t{i}\n" for i in ids))
    (out / "runs.done").write_text("\n".join(ids) + "\n")
    t = time.time()
    subprocess.run(["bash", str(d / "grade.sh"), "--once"], check=True, env={**env, "GRADE_PAR": "4"})
    assert time.time() - t < 3.5   # four 1 s judge runs side by side, not one after another
    assert sorted((tmp_path / "graded").read_text().split()) == [f"runs/{i}" for i in ids]
    assert sorted((out / "runs.graded").read_text().split()) == ids


def test_merged_mode_on_a_fresh_host_merges_before_serving(tmp_path):
    # destroy-between-phases: out/merged/ never leaves the old host, so phase 3 rebuilds it from the Drive adapter
    py = tmp_path / ".venv-train" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\necho "merge $*" >> {tmp_path}/calls\nmkdir -p "$4"\n')
    py.chmod(0o755)
    r, calls = run_step(tmp_path, "3", ["01_box_checks", "02_health", "02b_smoke"],
                        bench=f'#!/bin/sh\necho "bench.sh $*" >> {tmp_path}/calls\n')
    assert r.returncode == 0, r.stderr
    merge = calls.index("merge -m pokesage.finetune.merge runs/finetune/main/final out/merged/main")
    assert merge < next(i for i, c in enumerate(calls) if c.startswith("serve.sh merged"))
    r, calls = run_step(tmp_path / "again", "3", ["01_box_checks", "02_health", "02b_smoke"])   # merged copy present: no merge
    assert not any(c.startswith("merge") for c in calls)


def test_end_phase_check_ignores_status_files_written_during_the_copy(tmp_path):
    # R7 2026-12-01: sync_drive rewrites out/drive_about.json after its copy and the Mac watcher rewrites out/.deadline,
    # so `rclone check` of out/ always differed and end-phase never destroyed the box
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "rclone").write_text(f'#!/bin/sh\necho "rclone $*" >> {tmp_path}/calls\n')
    (stubs / "rclone").chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "M7_BOX": "1", "M7_NO_WAIT": "1",
           "M7_OUT": str(tmp_path / "out"), "M7_STATE": str(tmp_path / "state"), "END_ACTION": "stop"}
    subprocess.run(["bash", str(M7 / "m7.sh"), "end-phase"], capture_output=True, text=True, env=env)
    out_check = [c for c in (tmp_path / "calls").read_text().splitlines()
                 if c.startswith("rclone check --one-way") and "/phase/out" in c]
    assert len(out_check) == 1 and "--exclude drive_about.json" in out_check[0] and "--exclude .deadline" in out_check[0]
    assert "--exclude logs/guard.log" in out_check[0]   # R12 2026-12-07: the guard logs each deadline the watcher sets
    assert "--exclude .res_net" in out_check[0]   # R8 + R13: the Mac's reslog.sh rewrites it over SSH during the check


def test_end_phase_step_waits_for_the_last_steps_background_sync(tmp_path):
    """R12 2026-12-07: steps run in a subshell, so end_phase's own wait_sync could not wait on the runner's background
    sync, and `rclone check` compared sync.log while that sync still wrote it. The runner now waits first."""
    log = tmp_path / "calls"
    # the first copy (the background sync after 03_test_on) is slow; every later call is instant
    rclone = (f'#!/bin/sh\nif [ "$1" = copy ] && mkdir {tmp_path}/slow 2>/dev/null; then sleep 3; '
              f'echo "rclone slow copy done" >> {log}; fi\necho "rclone $1" >> {log}\n')
    py = tmp_path / ".venv-train" / "bin" / "python"   # merged mode merges before step 03
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\nexit 0\n")
    py.chmod(0o755)
    r, calls = run_step(tmp_path, "3", ["01_box_checks", "02_health", "02b_smoke"], rclone=rclone,
                        bench=f'#!/bin/sh\necho "bench.sh $*" >> {log}\n')
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "state" / "3" / "04_end_phase").exists()
    rc = [c for c in calls if c.startswith("rclone")]
    assert rc.index("rclone slow copy done") < rc.index("rclone check"), rc


def test_end_phase_syncs_question_vectors_then_destroys_by_default(tmp_path):
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "rclone").write_text(f'#!/bin/sh\necho "rclone $*" >> {tmp_path}/calls\n')
    (stubs / "vastai").write_text(f'#!/bin/sh\necho "vastai $*" >> {tmp_path}/calls\n')
    for f in stubs.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "M7_BOX": "1", "M7_NO_WAIT": "1",
           "M7_OUT": str(tmp_path / "out"), "M7_STATE": str(tmp_path / "state"), "CONTAINER_ID": "7",
           "VAST_API_KEY": "k"}
    for end, want in ((None, "vastai destroy instance 7"), ("stop", "vastai stop instance 7")):
        (tmp_path / "calls").unlink(missing_ok=True)
        e = {**env, "END_ACTION": end} if end else env
        r = subprocess.run(["bash", str(M7 / "m7.sh"), "end-phase"], capture_output=True, text=True, env=e)
        calls = (tmp_path / "calls").read_text().splitlines()
        assert r.returncode == 0, r.stderr
        assert any(c.startswith("rclone copy") and c.endswith("/phase/queries") for c in calls)
        assert any(c.startswith("rclone check --one-way") and c.endswith("/phase/queries") for c in calls)
        assert calls[-1] == want and "rclone copy" in r.stdout   # the Mac copy command needs no box
    r = subprocess.run(["bash", str(M7 / "m7.sh"), "end-phase"], capture_output=True, text=True,
                       env={**env, "END_ACTION": "delete"})
    assert r.returncode != 0 and "END_ACTION" in r.stderr


def test_box_checks_never_destroy_with_real_pid1_credentials(tmp_path):
    # R8 2026-12-02: box checks ran the test suite on the box; env.sh read the real instance key from PID 1 inside a test
    # and a test that runs end_phase destroyed the box. Box checks now check only the environment: no suite, no vastai
    rec = f'#!/bin/sh\necho "$(basename "$0") $*" >> {tmp_path}/calls\n'
    d, env = box(tmp_path, telemetry=rec, status=rec, grade=rec, serve=rec)
    py = tmp_path / ".venv-serve" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\necho "python $*" >> {tmp_path}/calls\nexit 0\n')
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text('#!/bin/sh\necho 8.9\n')
    (bin_ / "vastai").write_text(rec)
    for f in (py, bin_ / "nvidia-smi", bin_ / "vastai"):
        f.chmod(0o755)
    environ = tmp_path / "environ"
    environ.write_bytes(b"CONTAINER_ID=63674075\0CONTAINER_API_KEY=" + b"k" * 64 + b"\0")
    (tmp_path / "state" / "1").mkdir(parents=True)
    (tmp_path / "state" / "1" / "01_setup").touch()
    r = subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True,
                       env={**env, "PROC1_ENVIRON": str(environ), "PATH": f"{bin_}:{env['PATH']}"})
    calls = (tmp_path / "calls").read_text().splitlines()
    assert (tmp_path / "state" / "1" / "02_box_checks").exists(), r.stderr
    assert not any("pytest" in c for c in calls) and not any(c.startswith("vastai") for c in calls)
    assert any("import" in c and "vllm" in c for c in calls) and any("retrieval.bench index" in c for c in calls)


def test_bench_does_not_mark_a_failed_run_done(tmp_path):
    # eval run exits 4 when too many rows errored: the run must not land in runs.done, and bench fails
    d, env = box(tmp_path)
    py = tmp_path / ".venv-serve" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\nexit 4\n")
    py.chmod(0o755)
    r = subprocess.run(["bash", str(d / "bench.sh"), "shuf-dev"], capture_output=True, text=True,
                       env={**env, "C": "4"})
    assert r.returncode != 0 and "failed" in r.stderr
    assert not (tmp_path / "out" / "runs.done").exists()


def test_smoke_matrix_covers_every_later_row(tmp_path):
    def rows(matrix, **env):
        out = sh(M7 / "bench.sh", "--dry-run", matrix, M7_OUT=tmp_path, M7_STATE=tmp_path, **env)
        return [l for l in out.splitlines() if "pokesage.eval run" in l]
    for of, env in (("base-dev", {}), ("ft-dev", {}), ("test-on", {}), ("test-off", {}), ("base-v3", {}),
                    ("v3-test", {"MODELS": "ft-mlp390"})):
        smoke, full = rows("smoke", SMOKE_OF=of, **env), rows(of, **env)
        assert len(smoke) == len(full) and all(" --limit 2 " in l for l in smoke)
        strip = lambda l: l.split(" --workers")[0].replace(" --limit 2", "").split(" ", 1)[1]   # minus EVAL_SLOTS
        assert sorted(map(strip, smoke)) == sorted(map(strip, full))


def smoke_step(tmp_path, gpu_line):
    """m7.sh 1 from 06b_smoke with a fake nvidia-smi printing `gpu_line` (clock, max, sw slowdown, hw slowdown)."""
    rec = f'#!/bin/sh\necho "$(basename "$0") $*" >> {tmp_path}/calls\n'
    d, env = box(tmp_path, telemetry=rec, status=rec, grade=rec, serve=rec,
                 bench=f'#!/bin/sh\necho "bench.sh $* $SMOKE_OF" >> {tmp_path}/calls\nsleep 1\n')
    (tmp_path / "state" / "1").mkdir(parents=True)
    for s in ("01_setup", "02_box_checks", "03_preembed", "04_template_parity", "05_serving_check", "06_embedder_cosine"):
        (tmp_path / "state" / "1" / s).touch()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text(f'#!/bin/sh\necho "{gpu_line}"\n')
    (bin_ / "rclone").write_text("#!/bin/sh\nexit 0\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    return subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True,
                          env={**env, "PATH": f"{bin_}:{env['PATH']}", "GPU_SAMPLE_S": "0.1", "FUSE_H": "100"})


def test_smoke_step_fails_on_throttled_gpu(tmp_path):
    r = smoke_step(tmp_path, "1200, 2520, Active, Not Active")
    assert r.returncode == 5 and "GPU throttled" in r.stderr
    assert (tmp_path / "state" / "current").read_text().split() == ["p1", "FAILED", "06b_smoke", "rc=5"]
    assert "bench.sh smoke base-dev" in (tmp_path / "calls").read_text()   # the smoke ran before the verdict


def test_smoke_step_passes_on_a_cool_gpu(tmp_path):
    r = smoke_step(tmp_path, "2490, 2520, Not Active, Not Active")
    assert (tmp_path / "state" / "1" / "06b_smoke").exists(), r.stderr


def test_phase1_sweep_steps_are_time_boxed(tmp_path):
    # Korea, 2026-11-22: 40 rows per system measured S2's ~20 min/question tail for 3-4 h; the runner now runs the
    # time-boxed sweep the user chose there (plan 23, task 1)
    steps = {l.split()[1]: l.split(None, 2)[2] for l in sh(M7 / "m7.sh", "--dry-run", "1", M7_STATE=tmp_path).splitlines()
             if l.startswith("todo ")}
    for c in (32, 48, 64):
        assert steps[f"0{'789'[(c - 32) // 16]}_sweep_c{c}"] == f'bash "$M/ops/sweep_steady.sh" {c}'
    assert steps["12_prefix_cache_on"] == 'bash "$M/ops/sweep_steady.sh" "$C" prefix'
    assert not any("bench.sh\" sweep" in c or c.startswith("sweep ") for c in steps.values())


@pytest.mark.needs_data(*EVAL_SETS)
def test_workers_share_one_pool(tmp_path):
    # Phase 1 split 1.25 C workers by token need: the thinking-off runs got 1-3 workers and set an under-fed last hour.
    # Now one pool per matrix (user 2026-11-23, plan 26): every run's threads = its questions, capped at the pool, and
    # every run line carries the same EVAL_SLOTS, so at most 1.25 C questions are in flight in all
    out = sh(M7 / "bench.sh", "--dry-run", "base-dev", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    lines = out.splitlines()
    w = {k.split("|")[1]: int(l.split("--workers ")[1].split()[0]) for k, l in zip(lines[::2], lines[1::2])}
    assert w["s2 dev on base"] == w["s0 dev off base"] == 60 and w["s2 adversarial on base"] == 10
    assert {l.split()[0] for l in lines[1::2]} == {f"EVAL_SLOTS={tmp_path}/slots/base-dev:60"}
    assert sh(M7 / "bench.sh", "--dry-run", "pilot", C=32, WORKERS=7, M7_OUT=tmp_path, M7_STATE=tmp_path).count("--workers 7 ") == 4
    # matrices that run side by side keep separate pools (presence: TAG p15 and p0, C / 2 each)
    assert f"EVAL_SLOTS={tmp_path}/slots/presence-p0:30 " in sh(M7 / "bench.sh", "--dry-run", "presence", C=24, TAG="p0",
                                                                M7_OUT=tmp_path, M7_STATE=tmp_path)


def test_bench_fails_on_a_run_without_a_token_estimate(tmp_path):
    r = subprocess.run(["bash", str(M7 / "bench.sh"), "--need", "base-dev"], capture_output=True, text=True,
                       env={**os.environ, "M7_OUT": str(tmp_path), "M7_STATE": str(tmp_path), "TOKENS_PER_Q": "s2:on=1"})
    assert r.returncode != 0 and "TOKENS_PER_Q has no s2:off" in r.stderr


def p1_before(tmp_path, step):
    """Phase 1's steps before `step` (to mark them done)."""
    steps = [l.split()[1] for l in sh(M7 / "m7.sh", "--dry-run", "1", M7_STATE=tmp_path / "dry").splitlines()
             if l.startswith("todo ")]
    return steps[:steps.index(step)]


def test_presence_step_runs_both_values_at_once(tmp_path):
    # sequential vs concurrent: 0.76 h vs 0.56 h predicted at 800 tok/s (worker_sim.py, plan 23 task 2)
    bench = f'#!/bin/sh\necho "start $TAG C=$C on=$PRESENCE_ON" >> {tmp_path}/calls\nsleep 1\necho "end $TAG" >> {tmp_path}/calls\n'
    r, calls = run_step(tmp_path, "1", p1_before(tmp_path, "14_presence"), bench=bench)
    assert (tmp_path / "state" / "1" / "14_presence").exists(), r.stderr
    marks = [c for c in calls if c.startswith(("start", "end"))]
    assert sorted(marks[:2]) == ["start p0 C=24 on=0", "start p15 C=24 on="]   # both start before either ends
    assert sorted(marks[2:]) == ["end p0", "end p15"]


def test_presence_step_fails_if_either_value_fails(tmp_path):
    r, _ = run_step(tmp_path, "1", p1_before(tmp_path, "14_presence"),
                    bench='#!/bin/sh\n[ "$TAG" = p0 ] && exit 1\nexit 0\n')
    assert r.returncode != 0 and not (tmp_path / "state" / "1" / "14_presence").exists()


def test_bench_mlpo_check_matrix(tmp_path):
    # plan 29 Task 6: the MLP-only retrain at α 32 and 16, S2a on first (the long runs)
    out = sh(M7 / "bench.sh", "--dry-run", "mlpo-check", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    keys = [l[4:] for l in out.splitlines() if l.startswith("key ")]
    assert keys == ["mlpo-check|s2a dev on ft-mlpo", "mlpo-check|s2a dev on ft-mlpo16",
                    "mlpo-check|s0 dev on ft-mlpo", "mlpo-check|s0 dev on ft-mlpo16"]


def test_bench_final_check_matrix(tmp_path):
    # user 2026-11-25: full dev on the rank-16 finals at α 8 (all layers, MLP-only), the rank-32 MLP-only half at α 16
    # and run B (rank-16 MLP-only) step 450 at α 16
    out = sh(M7 / "bench.sh", "--dry-run", "final-check", C=48, M7_OUT=tmp_path, M7_STATE=tmp_path)
    keys = [l[4:] for l in out.splitlines() if l.startswith("key ")]
    assert len(keys) == 12 and keys[0] == "final-check|s2a dev on ft-r16a8"
    assert {k.split()[-1] for k in keys} == {"ft-r16a8", "ft-r16b8", "ft-mlp16", "ft-r16b450"}
    assert sum("|s0 dev off " in k for k in keys) == 4 and "--limit" not in out


def test_drive_sync_never_copies_optimizer_state_and_records_drive_space(tmp_path):
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "rclone").write_text(f'#!/bin/sh\necho "rclone $*" >> {tmp_path}/calls\n'
                                  f'[ "$1" = about ] && echo \'{{"free": 1}}\'\nexit 0\n')
    (stubs / "vastai").write_text("#!/bin/sh\n")
    for f in stubs.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "M7_BOX": "1", "M7_NO_WAIT": "1",
           "M7_OUT": str(tmp_path / "out"), "M7_STATE": str(tmp_path / "state"), "CONTAINER_ID": "7", "VAST_API_KEY": "k"}
    (M7.parents[1] / "runs").is_dir() or pytest.skip("needs a runs/ dir in the repo")
    r = subprocess.run(["bash", str(M7 / "m7.sh"), "end-phase"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    runs = [c for c in calls if c.split()[1] in ("copy", "check") and "/phase/runs" in c]
    assert runs and all('**/optimizer.pt' in c for c in runs)
    assert json.loads((tmp_path / "out/drive_about.json").read_text()) == {"free": 1}



@pytest.mark.parametrize("value", ["on", "off"])
def test_train_step_puts_the_conv1d_kernel_on_the_path_only_when_on(tmp_path, value):
    py = tmp_path / ".venv-train" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\necho "train PYTHONPATH=$PYTHONPATH" >> {tmp_path}/calls\n')
    py.chmod(0o755)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "settings.env").write_text(f"CONV1D={value}\n")   # E13's decision, as written on the box
    r, calls = run_step(tmp_path, "2", ["01_box_checks", "02_train_venv", "03_memory_probe"])
    paths = [c.split("=", 1)[1] for c in calls if c.startswith("train PYTHONPATH=")]
    assert paths, (calls, r.stderr)
    assert paths[0].startswith(f"{tmp_path}/.venv-train/conv1d") == (value == "on")


def test_box_helper_ignores_inherited_m7_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAD_CKPT", "unsloth")
    monkeypatch.setenv("GRADE_LANE", "mac")
    _, env = box(tmp_path)
    assert "GRAD_CKPT" not in env and "GRADE_LANE" not in env


def test_serve_reports_cached_tokens_and_takes_the_e27_levers(tmp_path):
    """Every server reports cached tokens per request; GPU_UTIL=auto leaves the KV pool to vLLM; PREFIX_MATCH_UNIT
    passes through (plan 48 §3)."""
    d, env = box(tmp_path)
    vllm = tmp_path / ".venv-serve" / "bin" / "vllm"
    vllm.parent.mkdir(parents=True)
    vllm.write_text("#!/bin/sh\nexit 1\n")   # exits at once: serve.sh has already recorded the command line
    vllm.chmod(0o755)
    for extra, want, absent in (({}, ["--enable-prompt-tokens-details", "--gpu-memory-utilization 0.90"], "--prefix-match-unit"),
                                ({"GPU_UTIL": "auto", "PREFIX_MATCH_UNIT": "64"},
                                 ["--enable-prompt-tokens-details", "--prefix-match-unit 64"], "--gpu-memory-utilization")):
        subprocess.run(["bash", str(d / "serve.sh"), "base"], capture_output=True, text=True, env={**env, **extra})
        args = (tmp_path / "out" / "vllm.args").read_text()
        assert all(w in args for w in want) and absent not in args, args
        assert "--enable-prefix-caching" in args   # on by default: Phase 1b's decision, not only Drive's settings.env


def test_env_reads_the_instance_id_and_key_from_pid1(tmp_path):
    # R7 2026-12-01: the Texas image exposed CONTAINER_ID / CONTAINER_API_KEY only in PID 1's environment
    environ = tmp_path / "environ"
    environ.write_bytes(b"PATH=/usr/bin\0CONTAINER_ID=63485051\0CONTAINER_API_KEY=" + b"k" * 64 + b"\0")
    env = {k: v for k, v in os.environ.items() if k not in ("CONTAINER_ID", "CONTAINER_API_KEY", "VAST_API_KEY")}
    out = subprocess.run(["bash", "-c", f". {M7}/env.sh; echo $CONTAINER_ID ${{#CONTAINER_API_KEY}} ${{#VAST_API_KEY}}"],
                         capture_output=True, text=True, check=True, env={**env, "PROC1_ENVIRON": str(environ)})
    assert out.stdout.split() == ["63485051", "64", "64"] and "k" * 64 not in out.stdout + out.stderr
    out = subprocess.run(["bash", "-c", f". {M7}/env.sh; echo $CONTAINER_ID"], capture_output=True, text=True, check=True,
                         env={**env, "PROC1_ENVIRON": str(environ), "CONTAINER_ID": "7"})
    assert out.stdout.strip() == "7"   # a value already set wins


def test_tests_never_see_pid1():
    # R8 2026-12-02: on the box, env.sh read the real instance id and key from PID 1 inside a test, and a test that ran
    # end_phase destroyed the box. conftest points PROC1_ENVIRON nowhere for every test and its subprocesses
    assert not Path(os.environ["PROC1_ENVIRON"]).exists()
    env = {k: v for k, v in os.environ.items() if k not in ("CONTAINER_ID", "CONTAINER_API_KEY", "VAST_API_KEY")}
    out = subprocess.run(["bash", "-c", f". {M7}/env.sh; echo id=$CONTAINER_ID"], capture_output=True, text=True,
                         check=True, env=env)
    assert out.stdout.strip() == "id="


def test_a_restarted_step_writes_a_fresh_status_line(tmp_path):
    d, env = box(tmp_path, setup="#!/bin/sh\nexit 7\n")
    subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env=env)
    (tmp_path / "out" / "logs" / "status.log").write_text("10:53Z p1 FAILED 01_setup rc=7 | runs: none\n")
    subprocess.run(["bash", str(d / "m7.sh"), "1"], capture_output=True, text=True, env=env)
    lines = (tmp_path / "out" / "logs" / "status.log").read_text().splitlines()
    assert len(lines) == 2 and " p1 01_setup |" in lines[-1]   # the step being run, not the old FAILED line


# ---------------------------------------------------------------- R8 / R9 (plan 48)
def keys(matrix, **env):
    out = sh(M7 / "bench.sh", "--dry-run", matrix, M7_OUT="/tmp/m7-none", M7_STATE="/tmp/m7-none", **env)
    return [l.split("|", 1)[1] for l in out.splitlines() if l.startswith("key ")]


def test_r8_r9_matrices():
    two = {"MODELS": "ft-a ft-b"}
    assert all(" base" not in k for m in ("tripwire", "probe", "s2-sanity", "v3-dev-w1", "v3-dev-w2") for k in keys(m, **two))
    assert all(k.split()[3] == "base" for k in keys("cache-ab")) and len(keys("cache-ab")) == 2
    w1 = keys("v3-dev-w1", **two)
    assert len(w1) == 14 and w1[0].startswith("s2 dev3 off") and not any(k.startswith("s2 dev3 on") for k in w1)
    assert keys("v3-dev-w2", **two) == ["s2 dev3 on ft-a", "s2 dev3 on ft-b"]
    test = keys("v3-test", MODELS="ft-mlp390")
    assert len(test) == 16 and test[0] == "s2 test3 on base" and {k.split()[3] for k in test} == {"base", "ft-mlp390"}
    # the probe rows match R7's base probe keys but for the model (the rules pair them by key)
    base = {k.replace(" base", " ft-a") for k in keys("base-v3") if "probe.jsonl" in k and not k.startswith("s2 ")}
    assert set(keys("probe", MODELS="ft-a")) == base
    r8 = keys("r8", **two)   # R8's smoke: every R8 matrix's rows, once
    assert len(r8) == len(set(r8)) == 2 + 6 + 2 + 14 + 2
    with pytest.raises(subprocess.CalledProcessError):   # no MODELS: no rows, a loud failure
        keys("probe")


def test_settings_written_mid_phase_reach_the_next_step_but_the_callers_values_win(tmp_path):
    (tmp_path / "settings.env").write_text("C=32\n")
    script = f'. {M7}/env.sh; echo "$C $WINNER"; echo WINNER=mlp >> {tmp_path}/settings.env; echo C=64 >> {tmp_path}/settings.env; load_settings; echo "$C $WINNER"'
    env = {k: v for k, v in os.environ.items() if k not in ("C", "WINNER") and not k.startswith("_M7F_")}
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={**env, "M7_STATE": str(tmp_path)})
    assert out.stdout.split("\n")[:2] == ["32 ", "64 mlp"]
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True,
                         env={**env, "M7_STATE": str(tmp_path), "C": "16"})
    assert out.stdout.split("\n")[1] == "16 mlp"   # C set by the caller wins over every settings.env line


def r8_box(tmp_path, done_until):
    """m7.sh 8 with every step before `done_until` marked done; serve/bench/lanes stubbed, rclone faked."""
    rec = f'#!/bin/sh\necho "$(basename "$0") $* MODELS=$MODELS" >> {tmp_path}/calls\n'
    d, env = box(tmp_path, telemetry=rec, status=rec, serve=rec, bench=rec)
    steps = [l.split()[1] for l in sh(M7 / "m7.sh", "--dry-run", "8", M7_STATE=tmp_path / "dry").splitlines() if l.startswith("todo")]
    (tmp_path / "state" / "8").mkdir(parents=True)
    for s in steps[:steps.index(done_until)]:
        (tmp_path / "state" / "8" / s).touch()
    (tmp_path / "state" / "8" / "18_end_phase").touch()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "rclone").write_text("#!/bin/sh\nexit 0\n")
    (bin_ / "rclone").chmod(0o755)
    return d, {**env, "PATH": f"{bin_}:{env['PATH']}", "FUSE_H": "100", "DECIDE_POLL_S": "0.1"}


def test_decision_handshake_writes_settings_and_the_next_step_uses_them(tmp_path):
    d, env = r8_box(tmp_path, "16_futility")
    (tmp_path / "state" / "settings.env").write_text("CANDIDATES=ft-mlp390 ft-mlp325\n")
    (tmp_path / "runs/finetune/mlp/adapters/step-390").mkdir(parents=True)
    p = subprocess.Popen(["bash", str(d / "m7.sh"), "8"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    want = tmp_path / "out" / "decisions" / "futility.want"
    for _ in range(100):
        if want.exists():
            break
        time.sleep(0.1)
    w = json.loads(want.read_text())
    assert w == {"rule": "futility", "matrices": ["v3-dev-w1"], "split": "dev3",
                 "models": {"ft-mlp390": "ft-mlp390", "ft-mlp325": "ft-mlp325"}}
    assert "waiting for the Mac's decision futility, idle" in (tmp_path / "state" / "current").read_text()
    (tmp_path / "out" / "decisions" / "futility.json").write_text(json.dumps({"settings": {"SURVIVORS": "ft-mlp390"}}))
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    assert "SURVIVORS=ft-mlp390" in (tmp_path / "state" / "settings.env").read_text()
    assert "bench.sh v3-dev-w2 MODELS=ft-mlp390" in (tmp_path / "calls").read_text()   # wave 2 ran the survivor only


def test_a_wait_decision_stops_the_runner_like_a_manual_step(tmp_path):
    d, env = r8_box(tmp_path, "13_s2_sanity")
    (tmp_path / "state" / "settings.env").write_text("FINALISTS=ft-mlp390\n")
    (tmp_path / "runs/finetune/mlp/adapters/step-390").mkdir(parents=True)
    (tmp_path / "out" / "decisions").mkdir(parents=True)
    (tmp_path / "out" / "decisions" / "sanity.json").write_text(json.dumps({"wait": True, "settings": {"CANDIDATES": ""}}))
    r = subprocess.run(["bash", str(d / "m7.sh"), "8"], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0 and "MANUAL 8/13_s2_sanity: decision needs you" in r.stdout, (r.stdout, r.stderr)
    assert (tmp_path / "state" / "8" / "13_s2_sanity.wait").exists() and not (tmp_path / "state" / "8" / "13_s2_sanity").exists()


def test_train_skips_an_arm_already_at_its_stop_step(tmp_path):
    d, env = r8_box(tmp_path, "06_arms_65")
    for arm in ("all", "mlp"):
        (tmp_path / f"runs/finetune/{arm}/adapters/step-65").mkdir(parents=True)
    r = subprocess.run(["bash", str(d / "m7.sh"), "8"], capture_output=True, text=True, env=env, timeout=60)
    assert "runs/finetune/all reached step 65" in r.stdout and "runs/finetune/mlp reached step 65" in r.stdout, r.stdout + r.stderr
    assert (tmp_path / "state" / "8" / "06_arms_65").exists()


def test_status_stalls_when_training_stops_moving(tmp_path):
    """A training step whose status.json stops moving shows STALL after 30 min (roadmap §5), like a stuck bench."""
    d, env = box(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "current").write_text("p8 06_arms_65")
    st = tmp_path / "runs/finetune/all/status.json"
    st.parent.mkdir(parents=True)
    st.write_text(json.dumps({"step": 40, "max_steps": 390}))
    once = lambda: subprocess.run(["bash", str(d / "status.sh"), "--once"], capture_output=True, text=True, env=env).stdout  # noqa: E731
    assert "train all 40/390" in once() and "STALL" not in once()
    sig = (tmp_path / "out/.status").read_text().split()
    (tmp_path / "out/.status").write_text(f"{sig[0]} {int(time.time()) - 1900} {sig[2]}\n")
    assert "STALL 31 min" in once()
    st.write_text(json.dumps({"step": 41, "max_steps": 390}))
    assert "STALL" not in once()


def tripwire_box(tmp_path, calls):
    """m7.sh 8 at the tripwire: fabricated tripwire runs with these tool calls per question, the real rules.py."""
    d, env = r8_box(tmp_path, "07_tripwire")
    py = tmp_path / ".venv-serve/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\nPYTHONPATH={M7.parents[1]} exec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    (tmp_path / "data/eval/v3").mkdir(parents=True)
    (tmp_path / "data/eval/v3/baseline.json").write_text(json.dumps({"runs": {}, "tripwire": {"calls_per_q": 2.45, "n": 40}}))
    (tmp_path / "out").mkdir(exist_ok=True)
    lines = []
    for arm, c in calls.items():
        (tmp_path / f"runs/finetune/{arm}/adapters/step-65").mkdir(parents=True)
        (tmp_path / f"runs/R-{arm}").mkdir(parents=True)
        (tmp_path / f"runs/R-{arm}/results.jsonl").write_text("".join(json.dumps(
            {"id": f"q{i}", "verdict": "ungraded", "meta": {"tool_calls": c}}) + "\n" for i in range(40)))
        lines.append(f"tripwire|s2a data/synth/c/final/probe.jsonl on ft-{arm}65 --ids data/synth/c/final/probe_ids/tripwire.txt\tR-{arm}")
    (tmp_path / "out/runs.map").write_text("\n".join(lines) + "\n")
    return subprocess.run(["bash", str(d / "m7.sh"), "8"], capture_output=True, text=True, env=env, timeout=120)


def test_tripwire_drops_one_arm_and_waits_when_both_trip(tmp_path):
    r = tripwire_box(tmp_path / "one", {"all": 1.0, "mlp": 2.0})   # all-layers stopped searching (< 0.7 x 2.45)
    assert (tmp_path / "one/state/8/07_tripwire").exists(), r.stdout + r.stderr
    assert "ARMS=mlp" in (tmp_path / "one/state/settings.env").read_text()
    assert "tripwire dropped all" in json.loads((tmp_path / "one/out/decisions/tripwire.json").read_text())["alert"]
    r = tripwire_box(tmp_path / "both", {"all": 1.0, "mlp": 1.0})
    assert r.returncode == 0 and "MANUAL 8/07_tripwire: decision needs you" in r.stdout, r.stdout + r.stderr


def test_a_caller_value_wins_over_settings_in_a_child_script(tmp_path):
    # presence() runs `C=$((C / 2)) bench.sh`: the child must keep the caller's C, not reload settings.env's
    (tmp_path / "settings.env").write_text("C=48\nCONV1D=on\n")
    script = f'. {M7}/env.sh; C=24 bash -c ". {M7}/env.sh; echo \\$C \\$CONV1D"; bash -c ". {M7}/env.sh; echo \\$C"'
    env = {k: v for k, v in os.environ.items() if k not in ("C", "CONV1D") and not k.startswith("_M7F_")}
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, env={**env, "M7_STATE": str(tmp_path)})
    assert out.stdout.split("\n")[:2] == ["24 on", "48"]


def test_only_stop_box_invokes_vastai_destroy_or_stop():
    """Plan 51 (F75's class): the morning's box was destroyed by code outside end-phase. Only m7.sh's stop_box, which
    end-phase reaches after every rclone check, may run `vastai destroy|stop`; deal_watch.py (Mac only) may pause the
    instance it just rented through the API. Any other path that can stop or destroy a box fails this test."""
    cli = re.compile(r"""\bvastai["']?\s*,?\s*["']?(destroy|stop|\$act|"\$act")\b""")
    api = re.compile(r"""["']stopped["']|instances/[^"']*["']\s*,\s*["']?DELETE""")
    m7 = (M7 / "m7.sh").read_text()
    a = m7.index("stop_box() {")
    stop_box = m7[a:m7.index("\n}\n", a)]
    bad = []
    for f in sorted((M7.parents[1] / "scripts").rglob("*")):
        if f.suffix not in (".sh", ".py") or not f.is_file():
            continue
        for n, line in enumerate(f.read_text().splitlines(), 1):
            code = line.split("#", 1)[0] if f.suffix == ".sh" else line
            if cli.search(code) and not (f.name == "m7.sh" and line in stop_box):
                bad.append(f"{f.relative_to(M7.parents[1])}:{n}: {line.strip()}")
            if api.search(code) and f.name != "deal_watch.py":
                bad.append(f"{f.relative_to(M7.parents[1])}:{n}: {line.strip()}")
    assert not bad, "a path outside end-phase can stop or destroy the box:\n" + "\n".join(bad)


@pytest.mark.parametrize("tflops, slow, ok", [(180, 0, True), (145, 0, True), (144, 0, False), (180, 1, False)])
def test_gpu_check_py_verdict(tflops, slow, ok, monkeypatch, capsys):
    """Plan 51 (F77): scripts/m7/ops/gpu_check.py passes at >= GPU_MIN_TFLOPS (145) with no slowdown sample."""
    sys.path.insert(0, str(M7 / "ops"))
    import gpu_check
    monkeypatch.delenv("GPU_MIN_TFLOPS", raising=False)
    assert gpu_check.main(lambda: (tflops, slow, 8)) == (0 if ok else 1)
    out = capsys.readouterr()
    assert f"tflops={tflops}" in out.out + out.err and ("F77" in out.err) is not ok


def test_serve_r12_switches(tmp_path):
    """R12 (plan 55): per-request metrics, MTP, FP8 and the LoRA rank are off / 32 unless asked for."""
    d, env = box(tmp_path)
    vllm = tmp_path / ".venv-serve" / "bin" / "vllm"
    vllm.parent.mkdir(parents=True)
    vllm.write_text("#!/bin/sh\nexit 1\n")
    vllm.chmod(0o755)
    args = lambda mode, extra, *a: (subprocess.run(["bash", str(d / "serve.sh"), mode, *a], capture_output=True, text=True,
                                                   env={**env, **extra}), (tmp_path / "out" / "vllm.args").read_text())[1]
    plain = args("base", {})
    assert not any(f in plain for f in ("--enable-per-request-metrics", "--speculative-config", "--quantization"))
    on = args("base", {"PER_REQ_METRICS": "1", "SPEC": "mtp", "QUANT": "fp8"})
    assert "--enable-per-request-metrics" in on and "--quantization fp8" in on
    assert '--speculative-config {"method":"mtp","num_speculative_tokens":1}' in on
    assert "--max-lora-rank 32" in args("lora", {}, "a=/x") and "--max-lora-rank 64" in args("lora", {"LORA_RANK": "64"}, "a=/x")


def test_telemetry_has_spec_columns(tmp_path):
    """R12 (plan 55): the spec-decode counters land in their own columns, and every row has the header's width."""
    from fakebox.fake_vllm import start
    d, env = box(tmp_path)
    p, port = start("serve", "Qwen/Qwen3.5-9B", "--port", "0", "--speculative-config", '{"method":"mtp"}')
    try:
        t = subprocess.Popen(["bash", str(d / "telemetry.sh")], env={**env, "VLLM_URL": f"http://127.0.0.1:{port}"},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        csv_path = tmp_path / "out" / "telemetry.csv"
        for _ in range(100):
            if csv_path.exists() and len(csv_path.read_text().splitlines()) >= 2:
                break
            time.sleep(0.1)
        t.kill()
    finally:
        p.kill()
    head, row = csv_path.read_text().splitlines()[:2]
    assert head.endswith("cpu_train,spec_drafts,spec_draft_tokens,spec_accepted")
    assert len(row.split(",")) == len(head.split(",")) and row.split(",")[-1] == "0"


def r12_runs(tmp_path, matrix, **env):
    out = sh(M7 / "bench.sh", "--dry-run", matrix, C=48, M7_OUT=tmp_path, M7_STATE=tmp_path, **env)
    keys = [l[4:] for l in out.splitlines() if l.startswith("key ")]
    lines = [l for l in out.splitlines() if "pokesage.eval run" in l]
    return keys, [json.loads(l.split("--agent '")[1].split("'")[0]) for l in lines], lines


@pytest.mark.parametrize("matrix,env,n", [
    ("r12-smoke", {}, 4), ("r12-c1", {"MODELS": "base"}, 4), ("r12-c1", {"MODELS": "ft-all325a16"}, 4),
    ("r12-conc", {"MODELS": "base"}, 1), ("r12-cap-pre", {}, 2), ("r12-cap", {"CAP": "all"}, 4),
    ("r12-cap", {"CAP": "lite"}, 2), ("r12-parity", {"MODELS": "ft-all325a16"}, 1), ("r12-gate5", {}, 1),
    ("r12-q", {"MODELS": "ft-merged"}, 3), ("r12-nodes", {"MODELS": "ft-merged"}, 3),
    ("r12-mtp", {"MODELS": "ft-merged"}, 2), ("r12-ties", {"MODELS": "ties-w03 ties-w05 ties-w10"}, 9)])
def test_r12_matrices_rows(tmp_path, matrix, env, n):
    keys, agents, lines = r12_runs(tmp_path, matrix, **env)
    assert len(lines) == n and all(k.startswith(matrix + "|") for k in keys)
    if matrix in ("r12-c1", "r12-cap-pre"):
        assert all("--ids data/eval/v3/r12_ids/c1.txt" in l for l in lines)
    if matrix == "r12-c1":
        assert sorted(k.split("|")[1].split()[:3][0] + " " + k.split("|")[1].split()[2] for k in keys) == \
            ["naive_rag off", "s0 on", "s2 on", "s2a on"]


@pytest.mark.parametrize("matrix,n", [("r13-c1", 9), ("r13-on3", 3), ("r13-rpc", 1), ("r13-rest", 5)])
def test_r13_matrices_rows(tmp_path, matrix, n):
    """R13 (plan 57): every row on the stack's served name; c1 = the 8 cells + S3-rpc on R12's one-user ids; the
    three on-cells the user's FP8-vs-BF16 decision needs come first as their own matrix."""
    keys, agents, lines = r12_runs(tmp_path, matrix, MODELS="ft-fp8mtp")
    assert len(lines) == n and all(k.startswith(matrix + "|") for k in keys) and all(a["model"] == "ft-fp8mtp" for a in agents)
    cells = sorted(" ".join(k.split("|")[1].split()[i] for i in (0, 2)) for k in keys)
    want = {"r13-c1": ["naive_rag off", "naive_rag on", "s0 off", "s0 on", "s2 off", "s2 on", "s2 on-rpc", "s2a off", "s2a on"],
            "r13-on3": ["naive_rag on", "s0 on", "s2a on"], "r13-rpc": ["s2 on-rpc"],
            "r13-rest": ["naive_rag off", "s0 off", "s2 off", "s2 on", "s2a off"]}[matrix]
    assert cells == want
    assert (matrix == "r13-c1") == all("--ids data/eval/v3/r12_ids/c1.txt" in l for l in lines)


def test_r12_cap_none_runs_nothing(tmp_path):
    r = subprocess.run(["bash", str(M7 / "bench.sh"), "--dry-run", "r12-cap"], capture_output=True, text=True,
                       env={**os.environ, "C": "48", "M7_OUT": str(tmp_path), "M7_STATE": str(tmp_path), "CAP": "skip"})
    assert r.returncode == 1 and "no rows" in r.stderr


def test_agent_json_r12_modes(tmp_path):
    _, cap, _ = r12_runs(tmp_path, "r12-cap", CAP="all")
    assert {a["thinking_budget"] for a in cap} == {1600, 1250, 330, 890} and all("model" not in a for a in cap)
    _, nodes, _ = r12_runs(tmp_path, "r12-nodes", MODELS="ft-merged")
    assert [a["node_thinking"] for a in nodes] == [{"router": False, "planner": False}, {"critic": False},
                                                   {"router": False, "planner": False, "critic": False}]
    assert all(a["model"] == "ft-merged" and a["base"] == "pokesage-agent-vllm" for a in nodes)
    _, par, _ = r12_runs(tmp_path, "r12-parity", MODELS="ft-merged")
    assert par[0]["thinking"] is False and par[0]["sampling"] == {"temperature": 0} and par[0]["model"] == "ft-merged"
    _, g5, _ = r12_runs(tmp_path, "r12-gate5")
    assert g5[0]["model"] == "ft-p2mlp16" and "thinking" not in g5[0]

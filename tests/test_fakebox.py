"""The whole M7 process rehearsed on the fake box (tests/fakebox/box.py): Phases 1 -> 4, each on a fresh "host" that
knows only what the fake Drive holds, through the real setup.sh, m7.sh, serve.sh, bench.sh, eval run and agents
(against the strict fake vLLM). Then designed failures: each breaks one thing on purpose and checks that it is caught
where it should be, with the alert or state the operator would see (docs/m7_failure_modes.md). Plan 22, task 7."""
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest
from data_deps import BUILT

from fakebox.box import REPO, Box

pytestmark = pytest.mark.fakebox
# E12 in the fake box encodes with the Mac tokenizer file and reads Dataset C, both git-ignored: Mac only
NEEDS_E12 = pytest.mark.skipif(not (REPO / "data/models/qwen3_5_tokenizer/tokenizer.json").exists()
                               or not (REPO / "data/synth/c/final/train.jsonl").exists(),
                               reason="E12 needs data/models/ tokenizer.json and Dataset C (Mac only)")


@pytest.fixture
def boxes(tmp_path):
    if any(socket.socket().connect_ex(("127.0.0.1", p)) == 0 for p in (8000, 8089)):
        pytest.skip("port 8000 or 8089 in use: the fake box serves there (configs fix the ports)")
    made = []

    def make(name="a", **knobs) -> Box:
        (tmp_path / name).mkdir()
        made.append(Box(tmp_path / name, tmp_path / "drive", **knobs))
        return made[-1]
    (tmp_path / "drive").mkdir()
    yield make
    for b in made:
        b.cleanup()


def alerts(box: Box, phase: int, **env) -> dict:
    r = box.sh("python3", "scripts/m7/ops/health.py", str(phase), **env)
    assert r.returncode == 0, r.stderr
    return dict(l[6:].split(" ", 1) for l in r.stdout.splitlines() if l.startswith("ALERT "))


def mark(box: Box, phase: int, *steps: str) -> None:
    d = box.root / "state" / str(phase)
    d.mkdir(parents=True, exist_ok=True)
    for s in steps:
        (d / s).touch()


P1_TO_SMOKE = ("01_setup", "02_box_checks", "03_preembed", "04_template_parity", "05_serving_check", "06_embedder_cosine")


def ready(box: Box, *done: str) -> None:
    """Set up, and mark phase 1's steps before the smoke done: the designed failures start where they bite."""
    r = box.setup()
    assert r.returncode == 0, r.stderr
    mark(box, 1, *(done or P1_TO_SMOKE))


def test_fake_box_is_small_and_sealed(boxes, tmp_path):
    b = boxes()   # Box() itself refuses to start when a real uv/rclone/vastai/... would run
    kb = int(subprocess.run(["du", "-sk", str(b.root)], capture_output=True, text=True).stdout.split()[0])
    assert kb < 100_000, f"a fake box takes {kb // 1024} MB (data must be symlinked, plan 22)"
    if not (Path.home() / ".local/bin/uv").exists():
        return   # no real uv in ~/.local/bin on this machine (Colab): nothing to leak
    (tmp_path / "leaky").mkdir()
    with pytest.raises(RuntimeError, match="not sealed"):   # the Mac's HOME puts its real uv first again
        Box(tmp_path / "leaky", tmp_path / "drive", HOME=os.environ["HOME"])


# ------------------------------------------------------------------ the whole process, happy path
VERDICTS: dict = {}


@pytest.mark.needs_data(*BUILT)
def test_m7_end_to_end_all_phases(boxes):
    t0 = time.time()

    def decide(step):   # what a person does at each pause; 05 runs the real serving check against the fake server
        if step == "05_serving_check":
            r = box.sh("bash", "scripts/m7/ops/serving_check.sh")
            assert "MANUAL05_RC=0" in r.stdout, r.stdout[-2000:]
        verdict = {"11_pick_c": ("sweep_report.py", "pick", "c32", "c48", "c64"),
                   "13_pick_prefix_cache": ("sweep_report.py", "prefix", "c48", "c48prefix"),
                   "15_pick_presence": ("verdicts.py", "presence"), "17_trace_and_eta": ("verdicts.py", "trace-eta")}
        if step in verdict:   # plan 23: each verdict script on the pipeline's real outputs (no traceback; PASS/FAIL)
            f, *args = verdict[step]
            r = box.sh("python3", f"scripts/m7/ops/{f}", *args)
            VERDICTS[step] = r.stdout + r.stderr
            assert "Traceback" not in r.stderr and r.returncode in (0, 1), r.stderr[-2000:]
        p2 = {"03_memory_probe": ("memory", ["memory"]), "05_resume_check": ("resume", ["resume"]),
              "06_adapter_check": ("adapter", ["check", "smoke=runs/finetune/smoke/final"]),
              "08_lora_vs_merged": ("lora-merged", ["lora-merged"]), "12_pick_lr": ("lr", []),
              "14_pick_rendering": ("render", ["render"]), "16_gate": ("gate", ["gate"])}
        if step in p2:   # plan 26: each Phase 2 step's script, then its verdict, whose SET lines go to settings.env
            name, do = p2[step]
            if do:
                r = box.sh("bash", "scripts/m7/ops/p2steps.sh", *do)
                assert r.returncode == 0, (step, r.stderr[-2000:])
            r = box.sh("python3", "scripts/m7/ops/verdicts.py", name)
            VERDICTS[step] = r.stdout + r.stderr
            assert "Traceback" not in r.stderr and r.returncode in (0, 1, 2), (step, r.stdout[-1000:], r.stderr[-2000:])
            assert ("MISSING" if r.returncode == 2 else "VERDICT") in r.stdout + r.stderr, (step, r.stdout, r.stderr)
            with open(box.root / "state/settings.env", "a") as f:
                f.writelines(l[4:] + "\n" for l in r.stdout.splitlines() if l.startswith("SET "))

    for n in (1, 2, 3, 4):
        box = boxes(f"host{n}")   # a fresh host per phase: only Drive carries the state
        r = box.setup()
        assert r.returncode == 0, r.stderr[-2000:]
        if n > 1:
            assert "restored phase state" in r.stdout
        r = box.phase(n, decide)
        assert r.returncode == 0 and f"phase {n}" not in box.state(), (box.state(), r.stderr[-3000:])
        assert any(s.endswith("end_phase") for s in box.done(n)) and any(s.endswith("_smoke") for s in box.done(n))
        assert alerts(box, n) == {}, "a false alarm on the happy path"
        assert box.calls()[-1] == "vastai destroy instance 1"
        if n == 1:   # plan 23: the runner ran the time-boxed sweeps, both presence values and the pilot snapshots
            out = box.root / "out"
            assert all((out / f"sweep_c{c}.json").exists() for c in (32, 48, 64)) and (out / "metrics_pilot.end").exists()
            keys = (out / "runs.map").read_text()
            assert "presence/p15|" in keys and "presence/p0|" in keys and "sweep-steady/c48prefix|" in keys
        box.cleanup()
    print("\n".join(f"== {k}\n{v}" for k, v in VERDICTS.items()))   # pytest -s shows what each verdict said
    drive = box.drive / "Pokesage/Files/phase"
    for p in ("runs/finetune/main/final/adapter_model.safetensors", "runs/finetune/shuf/final/adapter_model.safetensors",
              "state/1/18_base_dev", "state/4/06_end_phase", "out/runs.map", "out/costs.jsonl", "queries/embeddings.npy"):
        assert (drive / p).exists(), p
    done = (drive / "out/runs.done").read_text().split()
    assert len(done) >= 14 + 14 + 8 + 8, len(done)   # base-dev, ft-dev, test-on, test-off at least
    assert time.time() - t0 < 600


@NEEDS_E12
def test_r7_base_benchmark_end_to_end(boxes):
    """R7 (plan 46): setup, box checks, preembed, E12 against the fake vLLM's /tokenize, smoke, base-v3, end-phase."""
    box = boxes("r7", E12_TOKENIZER="mac")   # the fake box has no HF model: E12 uses the Mac tokenizer on both sides
    r = box.setup()
    assert r.returncode == 0, r.stderr[-2000:]
    r = box.phase(7)
    assert r.returncode == 0 and "MANUAL" not in r.stdout, (box.state(), r.stdout[-2000:], r.stderr[-3000:])
    assert box.done(7) == {"01_setup", "02_box_checks", "03_preembed", "04_tokenize_parity", "05_smoke", "06_base_v3",
                           "07_end_phase"}
    assert "VERDICT PASS" in (box.ws / "runner.log").read_text()          # E12 ran and passed
    assert alerts(box, 7) == {}, "a false alarm on the happy path"
    assert box.calls()[-1] == "vastai destroy instance 1"
    drive = box.drive / "Pokesage/Files/phase/out"
    keys = [l.split("\t") for l in (drive / "runs.map").read_text().splitlines() if l.startswith("base-v3|")]
    assert len(keys) == 12 and {k[1] for k in keys} <= set((drive / "runs.done").read_text().split())
    assert not any("pokesage.eval grade" in c for c in box.calls())     # graded on the Mac, never on the box


# ------------------------------------------------------------------ designed failures
@pytest.mark.needs_data(*BUILT)
def test_fresh_host_restores_and_resumes(boxes):
    a = boxes("a")
    assert a.setup().returncode == 0
    r = a.sh("bash", "scripts/m7/m7.sh", "1")   # runs 01-03, stops at the first manual step
    assert "MANUAL 1/04_template_parity" in r.stdout
    a.cleanup()   # host A gone without end-phase: only the per-step Drive syncs survive
    for f in ("out/.deadline", "out/logs/status.log", "state/current"):   # the old host's control files, on Drive
        d = a.drive / "Pokesage/Files/phase" / f
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text("old host\n")
    b = boxes("b")
    r = b.setup()
    assert "restored phase state" in r.stdout
    # R8 2026-12-03: Drive is per-file bound; the default 4 transfers took ≈ 25 min for R7's ≈ 1,800 files
    assert any(c.startswith("rclone copy --transfers=16 ") and "/phase/state" in c for c in b.calls())
    assert not any((b.root / f).exists() for f in ("out/.deadline", "out/logs/status.log", "state/current"))
    dry = b.sh("bash", "scripts/m7/m7.sh", "--dry-run", "1").stdout
    assert "done 03_preembed" in dry and "todo 04_template_parity" in dry


@pytest.mark.needs_data(*BUILT)
def test_fresh_host_restores_from_the_phase_archive(boxes):
    """Decided 2026-12-03, built 2026-12-07: end-phase writes the phase state as one archive (Drive moves ≈ 90 files/min);
    a new host extracts it, then copies file by file only what a later host synced after it (--size-only)."""
    a = boxes("a")
    ready(a)
    (a.root / "runs/finetune/main/final").mkdir(parents=True)
    (a.root / "runs/finetune/main/final/adapter_model.safetensors").write_text("adapter")
    assert a.sh("bash", "scripts/m7/m7.sh", "end-phase").returncode == 0
    ph = a.drive / "Pokesage/Files/phase"
    assert (ph / "archive/phase_state.tar.gz").is_file()
    # R13: the adapters (≈ 6 GB) stay out of the archive; Drive already has them file by file
    names = subprocess.run(["tar", "tzf", str(ph / "archive/phase_state.tar.gz")], capture_output=True, text=True).stdout
    assert "runs/finetune" not in names
    a.cleanup()
    (ph / "state/1/03_preembed").unlink()                 # only the archive still has this marker
    (ph / "state/1/99_later").write_text("")              # a later host's step, synced file by file after the archive
    b = boxes("b")
    r = b.setup()
    assert r.returncode == 0, r.stderr
    assert "restored the phase archive" in r.stdout
    assert (b.root / "state/1/03_preembed").exists() and (b.root / "state/1/99_later").exists()
    assert (b.root / "runs/finetune/main/final/adapter_model.safetensors").exists()   # the per-file pass pulls them
    assert any(c.startswith("rclone copy --transfers=16 --checkers=16 --size-only ") for c in b.calls())
    assert not (b.root / ".archive").exists()


@pytest.mark.needs_data(*BUILT)
def test_a_broken_archive_falls_back_to_file_by_file(boxes):
    a = boxes("a")
    ready(a)
    assert a.sh("bash", "scripts/m7/m7.sh", "end-phase").returncode == 0
    a.cleanup()
    (a.drive / "Pokesage/Files/phase/archive/phase_state.tar.gz").write_bytes(b"not a tarball")
    b = boxes("b")
    r = b.setup()
    assert r.returncode == 0 and "did not restore; copying file by file" in r.stdout
    assert (b.root / "state/1/03_preembed").exists()
    assert not any("--size-only" in c for c in b.calls())


def test_setup_slow_net(boxes):
    b = boxes(FAKEBOX_NET="slow")
    assert b.setup().returncode == 0                                       # setup.sh exports UV_HTTP_TIMEOUT=300
    r = boxes("old", FAKEBOX_NET="slow").setup(UV_HTTP_TIMEOUT=30)         # Phase 1's first try, reproduced
    assert r.returncode != 0 and "operation timed out" in r.stderr


def test_setup_stops_on_slow_pypi(boxes):
    # F80, R8 2026-12-03: Türkiye m:24733 fetched PyPI's big wheels at ~1 MB/s; setup sat for hours. Caught in 15 s now,
    # before the Drive restore and the 20 GB model download
    b = boxes(FAKEBOX_PYPI_BPS="1000000")
    r = b.setup()
    assert r.returncode == 1 and "PyPI download 1.0 MB/s < 5" in r.stderr
    assert not any(" hf download " in c for c in b.calls())


def test_setup_pins_the_fastest_pypi_address(boxes):
    # R13 2026-12-07: 151.101.192.223 sat at 0 MB/s while 151.101.0.223 gave 46 MB/s; uv kept the slow one
    b = boxes(FAKEBOX_PYPI_BPS="151.101.0.223=46000000,151.101.64.223=50000,151.101.128.223=4500000,151.101.192.223=0")
    (b.root.parent / "hosts").write_text("127.0.0.1 localhost\n9.9.9.9 files.pythonhosted.org\n")
    r = b.setup()
    assert r.returncode == 0, r.stderr
    assert "pinned files.pythonhosted.org to 151.101.0.223" in r.stdout
    assert (b.root.parent / "hosts").read_text() == "127.0.0.1 localhost\n151.101.0.223 files.pythonhosted.org\n"


@pytest.mark.needs_data(*BUILT)
def test_next_step_does_not_wait_for_the_drive_sync(boxes):
    # user, R8 2026-12-03: the per-step Drive sync blocked the GPU ≈ 2.3 min per step; it now runs in the background,
    # one at a time, with the step markers (state/) copied last so a lost host never has a marker without its outputs
    import threading, time
    b = boxes()
    assert b.setup().returncode == 0
    gate = b.ws / "drive_gate"
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", b.sh("bash", "scripts/m7/m7.sh", "1",
                                                                  FAKEBOX_RCLONE_GATE=str(gate))))
    t.start()
    second = False
    for _ in range(300):   # the first step is done and its sync is blocked: does the second step start anyway?
        done = sorted(p.name for p in (b.root / "state/1").glob("0*")) if (b.root / "state/1").is_dir() else []
        cur = (b.root / "state/current").read_text() if (b.root / "state/current").exists() else ""
        if len(done) >= 2 or (done and done[-1] not in cur and "idle" not in cur and cur.strip()):
            second = True
            break
        time.sleep(0.1)
    gate.touch()
    t.join(120)
    assert second, "the runner waited for the Drive sync before the next step"
    assert out["r"].returncode == 0, out["r"].stderr
    ups = [c for c in b.calls() if c.startswith("rclone copy") and " fakedrive:" in c]
    first = ups[:4]
    assert first[-1].split()[-1].endswith("/phase/state"), first   # markers last
    assert (b.drive / "Pokesage/Files/phase/state/1").is_dir()       # the runner's exit waited for the last sync


def test_setup_old_driver(boxes):
    r = boxes(FAKEBOX_GPU="driver570").setup()
    assert r.returncode == 1 and "driver 570 < 580" in r.stderr


def test_setup_old_cuda_toolkit(boxes):
    # R7 2026-12-01: a CUDA 12.1 image couldn't JIT FlashInfer's sampler; caught before the 20 GB model download now
    b = boxes(FAKEBOX_NVCC="12.1")
    r = b.setup()
    assert r.returncode == 1 and "image CUDA toolkit 12.1 < 12.8" in r.stderr
    assert not any(" hf download " in c for c in b.calls())


def test_setup_flashinfer_build_failure(boxes):
    r = boxes(FAKEBOX_FLASHINFER="fail").setup()
    assert r.returncode == 1 and "FlashInfer sampler build failed" in r.stderr


def test_setup_bad_sha(boxes):
    b = boxes(FAKEBOX_SHA="bad")
    r = b.setup()
    assert r.returncode != 0 and "sha256 mismatch" in r.stderr
    assert not (b.root / ".m7tools/Qwen3-Embedding-0.6B-f16.gguf").exists()
    # plan 50: the downloads run beside the serve venv; a failure names its part and shows the part's log
    assert "setup part 'tools' failed" in r.stderr


def test_setup_runs_its_parts_at_once(boxes):
    b = boxes("par")
    assert b.setup().returncode == 0
    t = (b.root / "out/logs/setup_times.log").read_text()
    # the tools part (llama.cpp, GGUF, Node, vastai) starts before the serve venv finishes
    assert t.index("start tools") < t.index("end serve"), t


def test_box_checks_wrong_gpu(boxes):
    b = boxes()
    ready(b, "01_setup")
    r = b.sh("bash", "scripts/m7/m7.sh", "1", FAKEBOX_GPU="wrong")
    assert r.returncode == 1 and b.state() == "p1 FAILED 02_box_checks rc=1" and "not compute capability 8.9" in r.stderr


def test_vllm_never_healthy(boxes):
    b = boxes()
    ready(b)
    (b.root / ".venv-serve/bin/vllm").write_text("#!/bin/sh\necho 'CUDA error: no kernel image' >&2\nexit 1\n")
    r = b.sh("bash", "scripts/m7/m7.sh", "1")
    assert b.state().startswith("p1 FAILED 06b_smoke") and "vllm exited" in r.stderr


def test_probe_catches_rejecting_server(boxes):
    # no run active: only the probe (scripts/m7/ops/probe.py, started by health.py: every request shape, the client's
    # own body) can see a server that rejects them
    b = boxes()
    ready(b)
    assert b.sh("bash", "scripts/m7/serve.sh", "base").returncode == 0
    assert alerts(b, 1) == {}                                    # healthy: the first poll starts a probe
    for _ in range(60):
        if (b.root / "out/logs/probe.log").exists():
            break
        time.sleep(0.5)
    assert (b.root / "out/logs/probe.log").read_text().split()[1:] == ["3", "ok"]
    b.faults(status_all=400)
    a = alerts(b, 1, PROBE_S=0)                                  # due again: probe in the background
    for _ in range(60):
        if "fail:" in (b.root / "out/logs/probe.log").read_text():
            break
        time.sleep(0.5)
    a = alerts(b, 1, PROBE_S=3600)
    assert {"probe-fail:tools", "probe-fail:tools+schema", "probe-fail:schema"} <= set(a), a


@pytest.mark.needs_data(*BUILT)
def test_s2a_400_fails_the_step(boxes):
    b = boxes()
    ready(b)
    b.faults(status_all=400)
    b.sh("bash", "scripts/m7/m7.sh", "1")
    assert b.state().startswith("p1 FAILED 06b_smoke")
    assert any(a.startswith("run-errors:") for a in alerts(b, 1))


def test_unknown_model_is_404_in_lora_mode(boxes):
    # Phase 3's smoke asks for ft-main; a LoRA server started without it must fail the smoke, not pass silently
    b = boxes()
    assert b.setup().returncode == 0
    mark(b, 3, "01_box_checks", "02_health")
    (b.root / "runs/finetune/main/final").mkdir(parents=True)
    r = b.sh("bash", "scripts/m7/m7.sh", "3", FT_MAIN="runs/finetune/main/final", SERVE_MODE="lora",
             FAKE_VLLM_DROP_LORA="1")
    assert b.state().startswith("p3 FAILED 02b_smoke"), (b.state(), r.stderr[-1500:])


@pytest.mark.needs_data(*BUILT)
def test_server_dies_mid_run_then_resumes(boxes):
    b = boxes()
    ready(b)
    b.faults(die_after=3)
    b.sh("bash", "scripts/m7/m7.sh", "1")
    assert b.state().startswith("p1 FAILED 06b_smoke")
    b.faults()
    b.sh("bash", "scripts/m7/m7.sh", "1", timeout=900)   # serve.sh sees the server gone and restarts it; resume re-runs
    assert "06b_smoke" in b.done(1)


@pytest.mark.needs_data(*BUILT)
def test_content_filter_stops_everything(boxes):
    b = boxes()
    ready(b)
    b.faults(finish="content_filter")
    r = b.sh("bash", "scripts/m7/m7.sh", "1")
    assert r.returncode != 0 and (b.root / "data/synth/POLICY_STOP.md").exists()
    assert not (REPO / "data/synth/POLICY_STOP.md").exists()   # the fake box never touches the real stop file
    assert "POLICY_STOP" in b.sh("bash", "scripts/m7/m7.sh", "1").stderr   # nothing more starts


@pytest.mark.needs_data(*BUILT)
def test_403_on_box_fails_row_not_run(boxes):
    b = boxes()
    ready(b)
    b.faults(status_all=403)
    b.sh("bash", "scripts/m7/m7.sh", "1")
    assert not (b.root / "data/synth/POLICY_STOP.md").exists()   # POLICY_403=error on the box: the row fails
    assert b.state().startswith("p1 FAILED 06b_smoke") and "policy-line" in alerts(b, 1)


@pytest.mark.needs_data(*BUILT)
def test_refusal_on_box_fails_row_not_run(boxes):
    b = boxes()
    ready(b)
    b.faults(refuse=True)
    b.sh("bash", "scripts/m7/m7.sh", "1")
    assert not (b.root / "data/synth/POLICY_STOP.md").exists()   # POLICY_REFUSAL=error on the box (user 2026-11-23)
    assert b.state().startswith("p1 FAILED 06b_smoke") and "policy-line" in alerts(b, 1)


@pytest.mark.needs_data(*BUILT)
def test_throttled_gpu_fails_smoke(boxes):
    b = boxes()
    ready(b)
    r = b.sh("bash", "scripts/m7/m7.sh", "1", FAKEBOX_GPU="throttled")
    assert b.state() == "p1 FAILED 06b_smoke rc=5" and "GPU throttled" in r.stderr
    assert "gpu-throttle" in alerts(b, 1, FAKEBOX_GPU="throttled")


def test_end_phase_stops_the_grading_lanes_grandchildren(boxes):
    """2026-11-23 Japan: grade.sh runs each `eval grade` in a background subshell, so it is a grandchild of the lane;
    kill_lanes' `pkill -P` left it writing runs/<id>/trace.jsonl and end-phase's Drive copy failed."""
    b = boxes()
    ready(b)
    lane = b.root / "scripts/m7/fake_grade_lane.sh"
    lane.write_text("#!/bin/bash\n( sleep 3001; true ) &\nwait\n")   # `; true`: bash would exec a lone command
    p = subprocess.Popen(["bash", str(lane)], cwd=b.root, env=b.env)   # started by m7.sh on the box: the box env
    (b.root / "out/pids").mkdir(parents=True, exist_ok=True)
    (b.root / "out/pids/grade.pid").write_text(str(p.pid))
    time.sleep(1)
    alive = lambda: subprocess.run(["pgrep", "-f", "sleep 3001"], capture_output=True).returncode == 0
    assert alive()
    try:
        b.sh("bash", "scripts/m7/m7.sh", "end-phase")
        time.sleep(1)
        assert not alive()
    finally:
        subprocess.run(["pkill", "-f", "sleep 3001"], capture_output=True)
        p.kill()


def test_drive_check_diff_blocks_destroy(boxes):
    b = boxes()
    ready(b)
    r = b.sh("bash", "scripts/m7/m7.sh", "end-phase", FAKEBOX_RCLONE="checkdiff")
    assert r.returncode != 0 and not any(c.startswith("vastai destroy") for c in b.calls())


@pytest.mark.needs_data(*BUILT)
def test_guard_ends_phase_when_operator_gone(boxes):
    b = boxes()
    ready(b)
    # setup.sh leaves `setup.sh train-venv` running in the background (nohup); the guard rightly counts it as a runner,
    # so wait for it: on a loaded Mac it outlived ready() and the guard kept the phase (Gate B, 2026-12-03 09:16)
    end = time.time() + 120
    while b.sh("pgrep", "-f", "m7/setup[.]sh").returncode == 0 and time.time() < end:
        time.sleep(0.5)
    seen = b.root / "out/.operator_seen"
    seen.parent.mkdir(exist_ok=True)
    seen.touch()
    old = time.time() - 3600
    os.utime(seen, (old, old))
    r = b.sh("bash", "scripts/m7/ops/guard.sh", str(int(time.time() + 3600)), DEADMAN_S=60, ONCE=1, SLEEP_S=0)
    assert "ENDING PHASE: operator away" in r.stdout and "vastai destroy instance 1" in b.calls()


def test_fuse_stops_before_step(boxes):
    b = boxes()
    ready(b)
    r = b.sh("bash", "scripts/m7/m7.sh", "1", FUSE_H="0.0001")
    assert r.returncode == 3 and b.state() == "p1 FUSE before 06b_smoke"


@pytest.mark.needs_data(*BUILT)
def test_term_stops_bench_children(boxes):
    b = boxes()
    ready(b)
    b.faults(delay_s=60)   # every request hangs: the evals would run on
    assert b.sh("bash", "scripts/m7/serve.sh", "base").returncode == 0
    p = subprocess.Popen(["bash", "scripts/m7/bench.sh", "pilot"], cwd=b.root, env=b.env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(6)
    evals = lambda: subprocess.run(["pgrep", "-f", f"{b.root}.*pokesage[.]eval run"], capture_output=True).stdout
    assert evals()
    p.terminate()
    p.wait(timeout=30)
    time.sleep(3)
    assert not evals()


@NEEDS_E12
def test_r7_e12_mismatch_stops_the_phase(boxes):
    box = boxes("e12", E12_TOKENIZER="mac")
    assert box.setup().returncode == 0
    mark(box, 7, "01_setup", "02_box_checks", "03_preembed")
    box.faults(tokenize_extra=True)
    r = box.phase(7)
    assert r.returncode != 0 and "FAILED 04_tokenize_parity" in box.state()
    assert "VERDICT FAIL" in (box.ws / "runner.log").read_text() and "06_base_v3" not in box.done(7)


def test_conv1d_kernel_with_a_wrong_sha_stops_the_train_venv(boxes):
    """Plan 46 I1: the causal-conv1d build is downloaded file by file and sha-checked; a mismatch never loads."""
    b = boxes("conv1d")
    r = b.sh("bash", "scripts/m7/setup.sh", "train-venv", FAKEBOX_SHA="bad")
    assert r.returncode != 0 and "conv1d sha mismatch" in r.stderr
    assert not (b.root / ".venv-train/READY").exists() and not (b.root / ".venv-train/conv1d/READY").exists()
    r = b.sh("bash", "scripts/m7/setup.sh", "train-venv")
    assert r.returncode == 0 and (b.root / ".venv-train/conv1d/causal_conv1d").is_dir()
    assert sum("causal-conv1d/resolve/f2651e776f66" in c for c in b.calls()) == 9   # stops at file 1, then all 8


@pytest.mark.needs_data(*BUILT)
def test_train_venv_step_waits_for_setups_background_build(boxes):
    """R13 2026-12-07: 01_setup runs `setup.sh && setup.sh train-venv`; setup leaves its own train-venv build running
    in the background, and the step's foreground call started a second uv sync on the same venv beside it."""
    b = boxes()
    assert b.setup(FAKEBOX_SYNC_S=3).returncode == 0
    r = b.sh("bash", "scripts/m7/setup.sh", "train-venv", FAKEBOX_SYNC_S=3)
    assert r.returncode == 0 and "waiting for the background train venv" in r.stdout
    assert (b.root / ".venv-train/READY").exists()
    assert sum(c.startswith("uv pip sync") and "train.txt" in c for c in b.calls()) == 1


# ------------------------------------------------------------------ R7 -> R8 -> R9 (plan 48 Task 9)
from test_m7_ops import FAKE_SSH, exe  # noqa: E402
from test_mac_grade import PY_STUB  # noqa: E402

R8_STEPS = {"01_setup", "02_prep", "05_e13", "06_arms_65",   # plan 50: 02-04 run at once; E27 not in R8; smoke in 07
            "07_tripwire", "08_arms_195", "10_efork",   # plan 51: no strip arm
            "11_winner_390", "12a_e15_scan1", "12b_e15_scan",
            "13_s2_sanity", "14_merge", "15_dev_w1", "16_futility", "17_dev_w2", "18_end_phase"}


def mac_grade(box: Box, phase: int, mac: Path, tmp: Path) -> subprocess.Popen:
    """The Mac's grading loop against this fake box (fake ssh into its folder, Drive = the fake Drive, grading stubbed)."""
    t = tmp / f"ssh{phase}"
    t.mkdir()
    env = {**box.env, "SSH": str(exe(t / "fake_ssh", FAKE_SSH)), "T": str(t), "PY": str(exe(t / "py", PY_STUB)),
           "MAC_ROOT": str(mac), "POLL": "1", "MAX_S": "900", "NOTIFY": "0", "RETRY_S": "0"}
    return subprocess.Popen(["bash", str(REPO / "scripts/m7/mac_grade.sh"), str(phase)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env)


@pytest.mark.needs_data(*BUILT)
def test_r7_r8_r9_end_to_end_with_the_mac_deciding(boxes, tmp_path):
    """The three milestones on fresh fake hosts: R7's baseline graded on the "Mac", R8 trained (fake trainer) and decided
    by the real rules.py through mac_grade.sh's handshake, R9 on the pick; no alert on the happy path."""
    mac = tmp_path / "mac"
    (mac / "data/eval/v3").mkdir(parents=True)
    r7 = boxes("r7")
    assert r7.setup().returncode == 0
    mark(r7, 7, "04_tokenize_parity")   # E12 has its own rehearsal (Mac-only tokenizer)
    assert r7.phase(7).returncode == 0
    g = mac_grade(r7, 7, mac, tmp_path)
    assert g.wait(600) == 0, g.stdout.read()
    assert "tripwire" in json.loads((mac / "data/eval/v3/baseline.json").read_text())

    r8 = boxes("r8")
    (r8.root / "data/eval/v3/baseline.json").write_text((mac / "data/eval/v3/baseline.json").read_text())   # as bundled
    assert r8.setup().returncode == 0
    g = mac_grade(r8, 8, mac, tmp_path)
    r = r8.phase(8)
    assert r.returncode == 0 and "MANUAL" not in r.stdout, (r8.state(), r.stdout[-3000:], r.stderr[-3000:])
    assert r8.done(8) == R8_STEPS
    assert set(json.loads((r8.root / "out/decisions/efork.want").read_text())["models"]) == {"all", "mlp"}   # plan 51
    assert g.wait(600) == 0, g.stdout.read()
    out = g.stdout.read()
    assert out.count("R8 DECISION") == 5 and "R8 GRADING DONE" in out, out   # efork, scan1, scan, sanity, futility
    assert alerts(r8, 8) == {}, "a false alarm on the happy path"
    st = (r8.root / "state/settings.env").read_text()
    for k in ("MAX_BATCH_TOKENS=", "CONV1D=", "SERVE_MODE=lora", "ARMS=all mlp", "WINNER=", "FINALISTS=",
              "CANDIDATES=", "SURVIVORS="):
        assert k in st, (k, st)
    opt = {p.parts[-3] for p in (r8.root / "runs/finetune").glob("*/checkpoint-*/optimizer.pt")}
    assert opt == {json.loads((r8.root / "out/decisions/efork.json").read_text())["winner"]}   # I8: only the winner's
    pick = json.loads((mac / "data/eval/v3/r8_pass.json").read_text())["pass"]
    assert pick and r8.calls()[-1] == "vastai destroy instance 1"

    r9 = boxes("r9")
    assert r9.setup().returncode == 0
    g = mac_grade(r9, 9, mac, tmp_path)
    r = r9.phase(9, PICK=next(iter(pick)))
    assert r.returncode == 0 and len(r9.done(9)) == 7, (r9.state(), r.stdout[-2000:], r.stderr[-3000:])
    assert g.wait(600) == 0 and "R9 GRADING DONE" in g.stdout.read()
    assert alerts(r9, 9) == {}


R8_ORDER = ["01_setup", "02_prep", "05_e13", "06_arms_65", "07_tripwire"]


def r8_at(boxes, name, step, **knobs) -> Box:
    """A set-up fake R8 host with every step before `step` marked done, and every step after the next one too."""
    b = boxes(name, **knobs)
    assert b.setup().returncode == 0
    mark(b, 8, *R8_ORDER[:R8_ORDER.index(step)])
    mark(b, 8, *(R8_STEPS - set(R8_ORDER[:R8_ORDER.index(step) + 1])))   # stop after `step`
    return b


def test_r8_preflight_failure_stops_before_any_training(boxes):
    b = r8_at(boxes, "pre", "02_prep", FAKEBOX_PREFLIGHT="fail")
    r = b.sh("bash", "scripts/m7/m7.sh", "8")
    assert r.returncode != 0 and b.state() == "p8 FAILED 02_prep rc=1" and "FAIL" in r.stdout
    assert "02_prep: preflight failed" in r.stderr and not (b.root / "runs/finetune/all").exists()


@pytest.mark.parametrize("knobs, why", [({"FAKEBOX_TFLOPS": "120"}, "tflops=120"),      # power-capped / slow card
                                         ({"FAKEBOX_GPU_SLOW": "2"}, "slowdown=2/8")])  # thermal or hw slowdown
def test_prep_stops_on_a_slow_gpu(boxes, knobs, why):
    """Plan 51 (F77): the 15-s GPU check runs first in 02_prep; a slow GPU stops R8 before anything else starts."""
    b = r8_at(boxes, "slow", "02_prep", **knobs)
    r = b.sh("bash", "scripts/m7/m7.sh", "8")
    assert r.returncode != 0 and b.state() == "p8 FAILED 02_prep rc=1", (b.state(), r.stderr[-1500:])
    assert why in r.stderr and "F77" in r.stderr
    assert not (b.root / "out/logs/prep_preembed.log").exists() and not (b.root / "runs/finetune/all").exists()


@pytest.mark.needs_data(*BUILT)
def test_prep_passes_a_full_speed_gpu(boxes):
    b = r8_at(boxes, "fast", "02_prep")
    r = b.sh("bash", "scripts/m7/m7.sh", "8")
    assert r.returncode == 0, r.stderr[-1500:]
    assert "GPU CHECK tflops=180" in (b.root / "out/logs/prep_gpu_check.log").read_text()


def test_e13_kernel_fallback_stops_before_training(boxes):
    """Plan 51 (F78): DeltaNet on the torch fallback stops 05_e13 before the ladder trains anything."""
    b = r8_at(boxes, "kern", "05_e13", FAKEBOX_DELTANET="transformers.models.qwen3_5.modeling_qwen3_5")
    r = b.sh("bash", "scripts/m7/m7.sh", "8")
    assert r.returncode != 0 and b.state().startswith("p8 FAILED 05_e13"), (b.state(), r.stderr[-1500:])
    assert "torch fallback" in r.stdout + r.stderr and not list((b.root / "runs/finetune").glob("e13-ladder*"))


def test_r8_nan_loss_fails_the_training_step(boxes):
    b = r8_at(boxes, "nan", "06_arms_65", FAKEBOX_NAN="10")
    r = b.sh("bash", "scripts/m7/m7.sh", "8")
    assert r.returncode != 0 and b.state().startswith("p8 FAILED 06_arms_65"), (b.state(), r.stderr[-2000:])
    assert "loss is NaN at step 10" in (b.ws / "runner.log").read_text()


def e27_box(boxes, name, **knobs) -> Box:   # plan 50: E27 left R8's steps (first in R9); the script is unchanged
    b = boxes(name, **knobs)
    assert b.setup().returncode == 0
    return b


@pytest.mark.needs_data(*BUILT)
def test_e27_keeps_a_when_b_is_rejected(boxes):
    b = e27_box(boxes, "e27b", FAKE_VLLM_REJECT="prefix-match-unit")
    r = b.sh("python3", "scripts/m7/ops/cache_ab.py")
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads((b.root / "out/decisions/e27.json").read_text())
    assert d["pick"] == "a" and d["settings"] == {"GPU_UTIL": "0.90", "PREFIX_MATCH_UNIT": ""}
    assert alerts(b, 8)["decision:e27"].startswith("E27: arm B failed")


@pytest.mark.needs_data(*BUILT)
def test_e27_alerts_when_cache_is_not_reported(boxes):
    b = e27_box(boxes, "e27n", FAKE_VLLM_NO_DETAILS="1")
    r = b.sh("python3", "scripts/m7/ops/cache_ab.py")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "is --enable-prompt-tokens-details on?" in alerts(b, 8)["decision:e27"]
    r = b.sh("python3", "scripts/m7/ops/progress.py")
    assert "CACHE NOT REPORTED" in r.stdout


# ------------------------------------------------------------------ R12 (plan 55 Task 8)
R12_STEPS = ["01_setup", "02_box_checks", "03_preembed", "04_smoke", "05_base_speed", "06_base_c1", "07_base_conc",
             "08_cap_pre", "09_cap", "10_lora_speed", "11_lora_c1", "12_lora_conc", "13_gate5_run", "14_merge",
             "15_awq_ties", "16_merged", "17_nodes", "18_mtp", "19_fp8", "20_awq", "21_gate5", "22_ties", "23_end_phase"]


def seed_r8(drive: Path, mac: Path, r8_s0: str = "incorrect") -> None:
    """Drive as R8 left it (state, runs.map with R8's S0-on run, an old-format telemetry.csv, the two adapters R12
    serves), and the Mac's graded copy of that run (gate5 compares against it)."""
    from pokesage.finetune import adapter_ops as ops
    ph = drive / "Pokesage/Files/phase"
    (ph / "state/8").mkdir(parents=True)
    for s in R8_STEPS:
        (ph / "state/8" / s).touch()
    (ph / "state/settings.env").write_text("SERVE_MODE=lora\nWINNER=all\n")
    (ph / "out").mkdir()
    (ph / "out/runs.map").write_text("v3-dev-w1|s0 dev3 on ft-all325a16\tR8S0\n")
    (ph / "out/runs.done").write_text("R8S0\n")
    (ph / "out/telemetry.csv").write_text("utc,gpu_util\n2026-12-03T00:00:00Z,99\n")
    ids = [json.loads(l)["id"] for l in (REPO / "data/eval/v3/dev.jsonl").read_text().splitlines()]
    rows = "".join(json.dumps({"id": i, "verdict": r8_s0, "grader": "judge", "error": None}) + "\n" for i in ids)
    for d in (ph / "runs/R8S0", mac / "runs/R8S0"):
        d.mkdir(parents=True)
        (d / "results.jsonl").write_text(rows)
        (d / "manifest.json").write_text("{}")
    names = ["mlp.down_proj", "self_attn.q_proj"]
    for a in ("all/adapters/step-325-a16", "main/final"):
        d = ph / "runs/finetune" / a
        d.mkdir(parents=True)
        ops.write(d / ops.WEIGHTS, {f"base_model.model.model.layers.0.{n}.lora_A.weight": {"dtype": "BF16", "shape": [1]}
                                    for n in names},
                  {f"base_model.model.model.layers.0.{n}.lora_A.weight": b"\0\0" for n in names})
        (d / ops.CONFIG).write_text(json.dumps({"r": 32, "lora_alpha": 16 if "325" in a else 32, "peft_type": "LORA",
                                                "target_modules": "(?:.*?(?:mlp|self_attn).*?)"}))
    (mac / "data/eval/v3").mkdir(parents=True, exist_ok=True)
    (mac / "data/eval/v3/baseline.json").write_text('{"runs": {}}')


def r12_box(boxes, tmp_path, name, r8_s0="incorrect", **knobs) -> Box:
    mac = tmp_path / f"mac-{name}"
    b = boxes(name, BURST_S="1", CONC_LEVELS="2", QUANT_WAIT_S="60", **knobs)
    seed_r8(b.drive, mac, r8_s0)
    r = b.setup()
    assert r.returncode == 0, r.stderr[-2000:]
    b.mac = mac
    return b


def test_r12_end_to_end_with_the_mac_deciding(boxes, tmp_path):
    """Phase 12 on a fresh fake host after R8: every step, every soft arm running (none skipped), the Mac grading the
    r12 runs and answering gate5 (TIES on), every run keeping its server flags and per-request metrics, no alert."""
    b = r12_box(boxes, tmp_path, "r12")
    g = mac_grade(b, 12, b.mac, tmp_path)
    r = b.phase(12)
    assert r.returncode == 0 and "MANUAL" not in r.stdout, (b.state(), r.stdout[-3000:], r.stderr[-3000:])
    assert b.done(12) == set(R12_STEPS)
    assert not (b.root / "out/r12_skipped.txt").exists(), (b.root / "out/r12_skipped.txt").read_text()
    st = (b.root / "state/settings.env").read_text()
    assert "CAP=all" in st and "TIES=on" in st, st
    keys = [l.split("\t")[0] for l in (b.root / "out/runs.map").read_text().splitlines()]
    for m in ("r12-c1|", "r12-conc/c2|", "r12-cap|", "r12-parity|", "r12-gate5|", "r12-q|", "r12-nodes|",
              "r12-mtp|", "r12-ties|"):
        assert any(k.startswith(m) for k in keys), m
    assert {json.loads(p.read_text())["label"] for p in (b.root / "out/speed").glob("*.json")} == \
        {"base", "base-nometrics", "lora", "merged", "base-mtp", "merged-mtp", "fp8", "awq"}
    assert json.loads((b.root / "out/parity.json").read_text())["pass"]
    assert (b.root / "out/telemetry.csv").read_text().splitlines()[0].endswith("spec_accepted")
    assert list((b.root / "out").glob("telemetry.2*.csv"))                     # R8's old-format file set aside
    import gzip
    for line in (b.root / "out/runs.map").read_text().splitlines():
        k, rid = line.split("\t")
        if k.startswith("r12-") and k.split("|")[0] != "r12-smoke":
            assert "--enable-per-request-metrics" in (b.root / "runs" / rid / "vllm.args").read_text(), k
            spans = [json.loads(x) for x in gzip.open(b.root / "runs" / rid / "trace.jsonl.gz", "rt")]
            assert all(s["attrs"].get("vllm_metrics") for s in spans if s["name"].startswith("llm ")), k
    assert g.wait(600) == 0, g.stdout.read()
    out = g.stdout.read()
    assert "R12 DECISION gate5" in out and "R12 GRADING DONE" in out, out
    assert alerts(b, 12) == {}, "a false alarm on the happy path"
    assert b.calls()[-1] == "vastai destroy instance 1"
    # Task 9: what the rental leaves is enough for every R12 table (fetch_traces.sh r12's layout on the Mac)
    import shutil
    from pokesage.eval import r12
    for line in (b.mac / "logs/mac_grade/12.runs.map").read_text().splitlines():
        rid = line.split("\t")[1]
        if (b.root / "runs" / rid / "trace.jsonl.gz").exists() and (b.mac / "runs" / rid).exists():
            (b.mac / "runs" / rid / "box").mkdir(exist_ok=True)
            shutil.copy(b.root / "runs" / rid / "trace.jsonl.gz", b.mac / "runs" / rid / "box")
    box_out = b.mac / "r12box"
    shutil.copytree(b.root / "out/speed", box_out / "speed")
    for name in ("telemetry.csv", "parity.json"):
        shutil.copy(b.root / "out" / name, box_out)
    res = r12.build(b.mac / "logs/mac_grade/12.runs.map", box_out, b.mac / "runs")
    assert res["skipped"] == [] and set(res["speed"]) >= {"base", "lora", "merged", "fp8", "awq", "merged-mtp"}
    assert {"r12-c1|s0|on|base", "r12-c1|s2|on|ft-all325a16", "r12-nodes|s2|on-rpc|ft-merged",
            "r12-q|s2a|on|ft-awq", "r12-ties|s0|on|ties-w05", "r12-cap|s2a|on-cap|base"} <= set(res["cells"])
    assert all(c["null_metrics_share"] == 0 and c["meas_service_p50"] for c in res["cells"].values())
    # MTP acceptance needs a 15-s telemetry row during the seconds-long fake MTP boot: covered by test_r12_metrics
    assert res["validation"] and res["concurrency"] and res["parity"]["pass"]
    assert "## Every arm" in r12.tables(res)


def r12_from(boxes, tmp_path, name, first: str, last: str, **knobs) -> Box:
    """A set-up R12 host whose steps before `first` and after `last` are marked done: only first..last run."""
    b = r12_box(boxes, tmp_path, name, **knobs)
    i, j = R12_STEPS.index(first), R12_STEPS.index(last)
    mark(b, 12, *R12_STEPS[:i], *R12_STEPS[j + 1:])
    return b


def test_r12_soft_skip_mtp(boxes, tmp_path):
    b = r12_from(boxes, tmp_path, "mtp", "18_mtp", "18_mtp", FAKE_VLLM_REJECT="speculative-config")
    r = b.sh("bash", "scripts/m7/m7.sh", "12")
    assert r.returncode == 0 and "18_mtp" in b.done(12) and "SOFT SKIP r12-mtp" in r.stderr
    assert "r12-mtp rc=" in (b.root / "out/r12_skipped.txt").read_text()


def test_r12_alpha_check_stops(boxes, tmp_path):
    b = r12_from(boxes, tmp_path, "alpha", "14_merge", "14_merge", FAKEBOX_ALPHA="bad")
    r = b.sh("bash", "scripts/m7/m7.sh", "12")
    assert r.returncode != 0 and b.state().startswith("p12 FAILED 14_merge") and "2.000x" in r.stdout + r.stderr


def test_r12_budget_ignored_skips_cap(boxes, tmp_path):
    b = r12_from(boxes, tmp_path, "cap", "08_cap_pre", "09_cap")
    b.faults(reasoning_tokens=5000, budget_ignored=True)
    r = b.sh("bash", "scripts/m7/m7.sh", "12")
    assert r.returncode == 0, (b.state(), r.stderr[:3000])
    assert "CAP=skip" in (b.root / "state/settings.env").read_text()
    assert "r12-cap rc=" in (b.root / "out/r12_skipped.txt").read_text()
    assert not any(l.startswith("r12-cap|") for l in (b.root / "out/runs.map").read_text().splitlines())


def test_r12_awq_failure_skips_both_awq_steps(boxes, tmp_path):
    b = r12_from(boxes, tmp_path, "awq", "15_awq_ties", "20_awq", FAKEBOX_AWQ="fail")
    mark(b, 12, "16_merged", "17_nodes", "18_mtp", "19_fp8")             # only the two AWQ steps run
    (b.root / "out/merged/ft-all325a16").mkdir(parents=True)              # 14_merge's output (marked done)
    assert b.sh("bash", "scripts/m7/setup.sh", "quant-venv").returncode == 0   # 01_setup's background venv
    r = b.sh("bash", "scripts/m7/m7.sh", "12")
    assert r.returncode == 0, (b.state(), r.stderr[-2000:])
    skipped = (b.root / "out/r12_skipped.txt").read_text()
    assert skipped.count("awq rc=") == 2 and "r12-ties" not in skipped     # TIES (CPU) still built
    assert (b.root / "runs/finetune/ties-w05/adapter_config.json").exists()


def test_r12_ties_off_runs_nothing(boxes, tmp_path):
    b = r12_from(boxes, tmp_path, "ties", "22_ties", "22_ties")
    with open(b.root / "state/settings.env", "a") as f:
        f.write("TIES=off\n")
    r = b.sh("bash", "scripts/m7/m7.sh", "12")
    assert r.returncode == 0 and "TIES=off" in r.stdout and not (b.root / "out/r12_skipped.txt").exists()


# ------------------------------------------------------------------ R13 (plan 57 Task 5)
R13_STEPS = ["01_setup", "02_box_checks", "03_preembed", "04_merge", "05_stack", "06_c1", "07_on3", "08_rpc", "09_rest",
             "10_best", "11_bf16", "12_end_phase"]


def seed_r12_refs(mac: Path) -> None:
    """The Mac's R12 FP8 / merged and R8 S0, RAG, S2a thinking-on runs, graded, with their runs maps: best13's references."""
    ids = [json.loads(l)["id"] for l in (REPO / "data/eval/v3/dev.jsonl").read_text().splitlines()]
    m12, m8 = [], []
    for s in ("s0", "naive_rag", "s2a"):
        for rid, lines, key in ((f"ref-f8-{s}", m12, f"r12-q|{s} dev3 on ft-fp8"), (f"ref-mg-{s}", m12, f"r12-q|{s} dev3 on ft-merged"),
                                (f"ref-r8-{s}", m8, f"v3-dev-w1|{s} dev3 on ft-all325a16")):
            (mac / "runs" / rid).mkdir(parents=True)
            (mac / "runs" / rid / "results.jsonl").write_text("".join(
                json.dumps({"id": i, "verdict": "correct", "grader": "judge", "error": None}) + "\n" for i in ids))
            lines.append(f"{key}\t{rid}")
    (mac / "logs/mac_grade").mkdir(parents=True, exist_ok=True)
    (mac / "logs/mac_grade/12.runs.map").write_text("\n".join(m12) + "\n")
    (mac / "logs/mac_grade/8.runs.map").write_text("\n".join(m8) + "\n")


def r13_box(boxes, tmp_path, name, **knobs) -> Box:
    b = r12_box(boxes, tmp_path, name, **knobs)
    seed_r12_refs(b.mac)
    return b


def test_r13_end_to_end_the_mac_reports_and_the_user_picks(boxes, tmp_path):
    """Phase 13 on a fresh fake host: the FP8+MTP stack passes its acceptance check, every run is tagged ft-fp8mtp,
    the Mac grades and answers best13 with a recommendation only (no BEST), the box stops at 10_best for the user,
    the user picks fp8mtp, no BF16 branch runs, and the phase ends with no alert."""
    b = r13_box(boxes, tmp_path, "r13")
    g = mac_grade(b, 13, b.mac, tmp_path)
    asked = []

    def user(step):   # the person at the MANUAL stop (docs/gpu_runbook.md R13): reads the report, writes BEST
        d = json.loads((b.root / "out/decisions/best13.json").read_text())
        assert d["wait"] and d["recommend"] in ("fp8mtp", "bf16mtp") and "settings" not in d and d["best13"]["s0"]["fp8_runs"]
        st = (b.root / "state/settings.env").read_text()
        assert "STACK_MODE=fp8mtp" in st and "BEST=" not in st, st
        asked.append(step)
        with open(b.root / "state/settings.env", "a") as f:
            f.write("BEST=fp8mtp\n")
    r = b.phase(13, decide=user)
    assert r.returncode == 0 and asked == ["10_best"], (b.state(), r.stdout[-3000:], r.stderr[-3000:])
    assert "BEST=fp8mtp: no BF16 branch" in r.stdout
    assert (b.root / "out/r12_skipped.txt").read_text() == ""   # 01_setup starts R13's own, empty list (F100)
    keys = [l.split("\t")[0] for l in (b.root / "out/runs.map").read_text().splitlines()]
    r13 = [k for k in keys if k.startswith("r13-")]
    assert len(r13) == 9 + 3 + 1 + 5 and all(k.split("|")[1].split()[3] == "ft-fp8mtp" for k in r13), r13
    assert {json.loads(p.read_text())["label"] for p in (b.root / "out/speed").glob("*.json")} == {"fp8mtp"}
    args = next(iter((b.root / "runs").glob("*/vllm.args"))).read_text()
    assert "--quantization fp8" in args and "mtp" in args and "--enable-per-request-metrics" in args
    assert b.done(13) == set(R13_STEPS)
    assert g.wait(600) == 0, g.stdout.read()
    out = g.stdout.read()
    assert "R13 DECISION NEEDED best13" in out and "R13 GRADING DONE" in out, out
    assert alerts(b, 13) == {}, "a false alarm on the happy path"
    assert b.calls()[-1] == "vastai destroy instance 1"


def r13_from(boxes, tmp_path, name, first: str, last: str, **knobs) -> Box:
    b = r13_box(boxes, tmp_path, name, **knobs)
    i, j = R13_STEPS.index(first), R13_STEPS.index(last)
    mark(b, 13, *R13_STEPS[:i], *R13_STEPS[j + 1:])
    (b.root / "out/merged/ft-all325a16").mkdir(parents=True, exist_ok=True)   # 04_merge's output (marked done)
    return b


def test_r13_user_picks_bf16mtp_before_the_box_asks(boxes, tmp_path):
    """The user's answer is in best13.json before 10_best: no stop; 11_bf16 serves BF16+MTP and runs its C=1 cells and
    the cells R12's merged runs do not cover, tagged ft-bf16mtp."""
    b = r13_from(boxes, tmp_path, "bf16", "10_best", "11_bf16")
    (b.root / "out/decisions").mkdir(parents=True, exist_ok=True)
    (b.root / "out/decisions/best13.json").write_text('{"settings": {"BEST": "bf16mtp"}}')
    with open(b.root / "state/settings.env", "a") as f:
        f.write("STACK_MODE=fp8mtp\n")   # what 05_stack (marked done) wrote
    r = b.sh("bash", "scripts/m7/m7.sh", "13")
    assert r.returncode == 0 and "MANUAL" not in r.stdout, (b.state(), r.stdout[-2000:], r.stderr[-2000:])
    keys = [l.split("\t")[0] for l in (b.root / "out/runs.map").read_text().splitlines() if l.startswith("r13-")]
    assert len(keys) == 9 + 5 and all(k.split("|")[1].split()[3] == "ft-bf16mtp" for k in keys), keys
    rid = (b.root / "out/runs.map").read_text().splitlines()[-1].split("\t")[1]
    args = (b.root / "runs" / rid / "vllm.args").read_text()
    assert "mtp" in args and "--quantization" not in args, args


@pytest.mark.parametrize("knobs,faults", [({"FAKE_VLLM_REJECT": "speculative-config"}, {}), ({}, {"spec_accept": 0.05})])
def test_r13_stack_falls_back_to_plain_fp8(boxes, tmp_path, knobs, faults):
    """F96/F97: the FP8+MTP server does not start, or its drafter accepts 5% (below R12's 10-21% break-even): plain FP8
    serves R13 under its own name (fp8only: never R12's fp8 files), the skip is recorded, the next runs are ft-fp8only."""
    b = r13_from(boxes, tmp_path, "fb" + str(len(faults)), "05_stack", "06_c1", **knobs)
    if faults:
        b.faults(**faults)
    r = b.sh("bash", "scripts/m7/m7.sh", "13")
    assert r.returncode == 0, (b.state(), r.stderr[-3000:])
    assert (b.root / "state/settings.env").read_text().rstrip().endswith("STACK_MODE=fp8only")
    assert "fp8mtp rc=" in (b.root / "out/r12_skipped.txt").read_text() and "SOFT SKIP fp8mtp" in r.stderr
    keys = [l.split("\t")[0] for l in (b.root / "out/runs.map").read_text().splitlines() if l.startswith("r13-c1|")]
    assert len(keys) == 9 and all(k.split("|")[1].split()[3] == "ft-fp8only" for k in keys)
    assert "fp8only" in {json.loads(p.read_text())["label"] for p in (b.root / "out/speed").glob("*.json")}


def test_r13_sets_aside_r12_outputs_once(boxes, tmp_path):
    """F100: Drive's out/ brings R12's speed files, telemetry, skip list, parity and vLLM log back; 01_setup moves them
    to out/r12_prev/ once (R13's tables must read R13 only) and leaves an empty skip list; a rerun moves nothing."""
    b = r13_from(boxes, tmp_path, "aside", "01_setup", "01_setup")
    out = b.root / "out"
    for f, text in (("speed/fp8.json", '{"label": "fp8"}'), ("telemetry.csv", "utc,gpu_util\n"),
                    ("r12_skipped.txt", "2026-12-07T00:00:00Z awq rc=1\n"), ("parity.json", "{}"), ("logs/vllm.log", "r12\n")):
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        (out / f).write_text(text)
    r = b.sh("bash", "scripts/m7/m7.sh", "13")
    assert r.returncode == 0, (b.state(), r.stderr[-2000:])
    assert (out / "r12_prev/speed/fp8.json").exists() and (out / "r12_prev/r12_skipped.txt").read_text().startswith("2026")
    assert (out / "r12_prev/logs/vllm.log").exists() and not (out / "speed/fp8.json").exists()
    assert (out / "r12_skipped.txt").read_text() == "" and (out / "r12_prev/.done").exists()
    (out / "telemetry.csv").write_text("utc,gpu_util\nr13\n")   # R13's own, after the set-aside
    (b.root / "state/13/01_setup").unlink()
    assert b.sh("bash", "scripts/m7/m7.sh", "13").returncode == 0
    assert (out / "telemetry.csv").read_text().endswith("r13\n")   # not moved again


def test_serve_records_the_real_server_pid_behind_a_forking_setsid(boxes):
    """R13 2026-12-07: setsid forked, so serve.sh recorded the exited wrapper's pid; a starting vLLM read as "exited"
    (a false fallback at 05) and stop() missed the real server. The fake setsid now forks the same way."""
    b = boxes()
    ready(b)
    assert b.sh("bash", "scripts/m7/serve.sh", "base").returncode == 0
    pid = int((b.root / "out/pids/vllm.pid").read_text())
    assert "fake_vllm" in subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True).stdout
    assert b.sh("bash", "scripts/m7/serve.sh", "stop").returncode == 0
    assert socket.socket().connect_ex(("127.0.0.1", 8000)) != 0   # the server itself is gone, not only a wrapper


def test_a_stray_server_on_the_port_is_not_taken_for_the_new_one(boxes):
    """R13 2026-12-07: a stray fp8only server kept :8000; the new server failed to bind and serve.sh still said "up"
    because the stray answered /health. Now the new server's own pid must live and /v1/models must name its model."""
    b = boxes()
    ready(b)
    assert b.sh("bash", "scripts/m7/serve.sh", "base").returncode == 0
    (b.root / "out/pids/vllm.pid").unlink()        # serve.sh loses track of it: the stray
    r = b.sh("bash", "scripts/m7/serve.sh", "merged", "ft-new=out/merged/new")
    assert r.returncode != 0 and "vllm up" not in r.stdout
    stray = subprocess.run(["pgrep", "-f", f"{b.root}.*fake_vllm"], capture_output=True, text=True).stdout.split()
    subprocess.run(["kill", *stray])

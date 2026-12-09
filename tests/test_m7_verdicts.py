"""Phase 2's manual-step verdicts (scripts/m7/ops/verdicts.py, plan 26): each one on a fabricated box tree must PASS
with the right settings.env line, FAIL on its rule, and exit 2 naming the file when an input is missing or partial."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

V = Path(__file__).resolve().parents[1] / "scripts" / "m7" / "ops" / "verdicts.py"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def w(root: Path, path: str, text: str) -> None:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)


def jl(rows) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def run(root: Path, step: str, **env) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(V), step], capture_output=True, text=True, timeout=60,
                          env={"PATH": "/usr/bin:/bin", "M7_ROOT": str(root), "HF_HOME": str(root / "hf"),
                               "VLLM_API_KEY": "k", **env})


@pytest.fixture
def root(tmp_path):
    return tmp_path


def checks(root, name, ok=20):   # llm.check logs and runs for adapter `name`, both modes
    for mode in ("on", "off"):
        rid = f"check-{name}-{mode}"
        w(root, f"out/logs/p2_check_{name}_{mode}.log", f"run {rid}: pokesage-agent-vllm -> vllm/{name}\n")
        w(root, f"runs/{rid}/results.jsonl", jl([{"test": t, "ok": i < ok, "reasoning_tokens": 400 * (mode == "on")}
                                                 for t in ("tool", "contract") for i in range(20)]))


# ------------------------------------------------------------------ memory
def memory_box(root, peak=30000, rc=0, line=f"loaded Qwen3_5ForConditionalGeneration from Qwen/Qwen3.5-9B (want Qwen/Qwen3.5-9B@{REV})"):
    w(root, "out/memprobe.rc", f"{rc}\n")
    w(root, "out/logs/memprobe.log", line + "\n" + ("torch.OutOfMemoryError: CUDA out of memory\n" if rc else ""))
    w(root, "out/memprobe_gpu.csv", f"1000, 46068\n{peak}, 46068\n2000, 46068\n")
    w(root, "runs/finetune/memprobe/train_metrics.jsonl", jl([{"step": 10, "loss": 1.0, "tokens_per_s": 3000.0}]))
    (root / f"hf/hub/models--Qwen--Qwen3.5-9B/snapshots/{REV}").mkdir(parents=True)


def test_memory_verdicts(root):
    memory_box(root)
    r = run(root, "memory")
    assert r.returncode == 0 and "SET GRAD_CKPT=off" in r.stdout, r.stdout + r.stderr
    w(root, "out/memprobe_gpu.csv", "42000, 46068\n")                         # >= 90% of VRAM: keep checkpointing
    assert "SET GRAD_CKPT=unsloth" in run(root, "memory").stdout
    (root / "hf/hub/models--unsloth--Qwen3.5-9B").mkdir(parents=True)        # Unsloth left the pinned model
    assert run(root, "memory").returncode == 1


def test_memory_oom_means_checkpointing_on(root):
    memory_box(root, rc=1)
    r = run(root, "memory")
    assert r.returncode == 0 and "SET GRAD_CKPT=unsloth" in r.stdout


def test_memory_missing_input(root):
    r = run(root, "memory")
    assert r.returncode == 2 and "MISSING: out/memprobe.rc" in r.stdout


# ------------------------------------------------------------------ resume
def test_resume_verdicts(root):
    w(root, "runs/finetune/smoke/train_metrics.jsonl", jl([{"step": s, "loss": 1 / s} for s in (10, 20, 30)]
                                                         + [{"step": 30, "eval_all_loss": 0.9}]))
    w(root, "runs/finetune/smoke-kill/train_metrics.jsonl", jl([{"step": s, "loss": 1 / s + 1e-4} for s in (10, 20, 30)]))
    assert run(root, "resume").returncode == 0
    w(root, "runs/finetune/smoke-kill/train_metrics.jsonl", jl([{"step": s, "loss": 1 / s + 0.01} for s in (10, 20, 30)]))
    assert run(root, "resume").returncode == 1
    w(root, "runs/finetune/smoke-kill/train_metrics.jsonl", jl([{"step": 10, "loss": 0.1}]))   # killed before step 15
    assert run(root, "resume").returncode == 2


# ------------------------------------------------------------------ adapter
class FakeVllm(BaseHTTPRequestHandler):
    """/v1/models and /v1/completions with prompt_logprobs in vLLM 0.34's documented shape (first entry None, then
    {token_id: {logprob, rank, decoded_token}}). shortcut: not a recorded response; record one in 2b."""
    nll = {"Qwen/Qwen3.5-9B": 2.0, "smoke": 1.0}
    shape_ok = True

    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "Qwen/Qwen3.5-9B", "parent": None}, {"id": "smoke", "parent": "Qwen/Qwen3.5-9B"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids, lp = body["prompt"], -self.nll[body["model"]]
        plp = [None] + [{str(t): {"logprob": lp, "rank": 1, "decoded_token": "x"}} for t in ids[1:]]
        self._send({"choices": [{"text": "x", "prompt_logprobs": plp if self.shape_ok else {"bad": 1}}]})


@pytest.fixture
def vllm():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    FakeVllm.shape_ok = True


def adapter_box(root, trainer_loss=1.02, keys=("base_model.model.layers.0.self_attn.q_proj.lora_A.weight",)):
    checks(root, "smoke")
    w(root, "out/logs/vllm.log", "INFO loaded LoRA smoke\n")
    hdr = json.dumps({k: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for k in keys}).encode()
    (root / "runs/finetune/smoke/final").mkdir(parents=True)
    (root / "runs/finetune/smoke/final/adapter_model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\0\0")
    w(root, "runs/finetune/smoke/train.prepared.jsonl",
      jl([{"id": f"r{i}", "input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]} for i in range(25)]))
    w(root, "runs/finetune/smoke/train_metrics.jsonl", jl([{"step": 30, "loss": trainer_loss}]))


def test_adapter_verdicts(root, vllm):
    adapter_box(root)
    r = run(root, "adapter", VLLM_URL=vllm)
    assert r.returncode == 0 and "base 2.0000, smoke 1.0000" in r.stdout, r.stdout + r.stderr
    w(root, "runs/finetune/smoke/train_metrics.jsonl", jl([{"step": 30, "loss": 1.5}]))      # served far from trainer
    assert run(root, "adapter", VLLM_URL=vllm).returncode == 1
    w(root, "runs/finetune/smoke/train_metrics.jsonl", jl([{"step": 30, "loss": 1.0}]))
    w(root, "out/logs/vllm.log", "WARNING x is not in the model's supported LoRA target modules\n")
    assert run(root, "adapter", VLLM_URL=vllm).returncode == 1


def test_adapter_rejects_vision_weights(root, vllm):
    adapter_box(root, keys=("base_model.model.visual.blocks.0.attn.qkv.lora_A.weight",))
    r = run(root, "adapter", VLLM_URL=vllm)
    assert r.returncode == 1 and "vision/MTP" in r.stderr


def test_adapter_unknown_logprobs_shape_is_missing_not_a_loss(root, vllm):
    adapter_box(root)
    FakeVllm.shape_ok = False
    r = run(root, "adapter", VLLM_URL=vllm)
    assert r.returncode == 2 and "unrecognised prompt_logprobs shape" in r.stdout


def test_adapter_without_server_is_missing(root):
    adapter_box(root)
    assert run(root, "adapter", VLLM_URL="http://127.0.0.1:9").returncode == 2


# ------------------------------------------------------------------ lora vs merged
def test_lora_merged_verdicts(root):
    put = lambda m, tok_s, texts: w(root, f"out/lora_vs_merged_{m}.json", json.dumps({"tok_s": tok_s, "texts": texts}))
    put("lora", 95.0, ["a"] * 20)
    put("merged", 100.0, ["a"] * 20)
    assert "SET SERVE_MODE=lora" in run(root, "lora-merged").stdout
    put("lora", 80.0, ["a"] * 20)
    assert "SET SERVE_MODE=merged" in run(root, "lora-merged").stdout
    put("merged", 100.0, ["b"] * 3 + ["a"] * 17)                                            # 17/20 agree
    assert run(root, "lora-merged").returncode == 1
    (root / "out/lora_vs_merged_lora.json").unlink()
    assert run(root, "lora-merged").returncode == 2


# ------------------------------------------------------------------ lr
def test_lr_verdicts(root):
    put = lambda vals: [w(root, f"runs/finetune/lr{k}/train_metrics.jsonl",
                          jl([{"step": 94, "eval_all_loss": v + 0.1}, {"step": 187, "loss": 1.0}, {"step": 187, "eval_all_loss": v}]))
                        for k, v in vals.items()]
    put({"5e-5": 1.20, "1e-4": 1.10, "2e-4": 1.05})
    assert "SET LR=2e-4" in run(root, "lr").stdout
    put({"5e-5": 1.20, "1e-4": 1.10, "2e-4": 1.095})                                       # within 0.01 -> 1e-4
    assert "SET LR=1e-4" in run(root, "lr").stdout
    w(root, "runs/finetune/lr5e-5/train_metrics.jsonl", jl([{"step": 187, "loss": 1.0}]))  # no val loss logged
    assert run(root, "lr").returncode == 2


# ------------------------------------------------------------------ render
def test_render_verdicts(root):
    w(root, "state/settings.env", "LR=1e-4\n")
    def put(empty_win, empty_split):
        lines = ""
        for m, empty in (("win", empty_win), ("split", empty_split)):
            lines += f"render/lr1e-4|s0 dev on {m} --ids data/eval/p2_render_ids.jsonl\t{m}\n"
            w(root, f"runs/{m}/results.jsonl", jl([{"id": i, "tier": "L3", "meta": {"reasoning_tokens": 0 if i < empty else 50}}
                                                   for i in range(20)] + [{"id": 99, "tier": "L1", "meta": {}}]))
        w(root, "out/runs.map", lines)
    put(6, 2)
    assert "SET RENDERING=split" in run(root, "render").stdout                              # 30% vs 10%
    put(6, 5)
    assert "SET RENDERING=all_on" in run(root, "render").stdout
    w(root, "runs/split/results.jsonl", jl([{"id": 1, "tier": "L3", "meta": {}}]))          # unfinished
    assert run(root, "render").returncode == 2


def test_render_counts_an_empty_think_block_as_empty(root):
    # Phase 2 box, 2026-11-24: vLLM reports 1 reasoning token for an empty <think>\n\n</think> block; every all_on row
    # had exactly 1 (p50 1, min 1) while split reasoned on every row (min 10, p50 53). `> 0` read that as 0% vs 0%.
    w(root, "state/settings.env", "LR=1e-4\n")
    lines = ""
    for m, toks in (("win", 1), ("split", 53)):
        lines += f"render/lr1e-4|s0 dev on {m} --ids data/eval/p2_render_ids.jsonl\t{m}\n"
        w(root, f"runs/{m}/results.jsonl", jl([{"id": i, "tier": "L3", "meta": {"reasoning_tokens": toks}} for i in range(20)]))
    w(root, "out/runs.map", lines)
    out = run(root, "render").stdout
    assert "all_on (winner) 100%, split 0%" in out and "SET RENDERING=split" in out


def test_gate_brevity_counts_an_empty_think_block_as_empty(root):
    gate_box(root)
    for mode in ("on", "off"):   # every answer's reasoning is the empty block: 1 token
        w(root, f"runs/check-ft-main-{mode}/results.jsonl", jl([{"test": t, "ok": True, "reasoning_tokens": 1}
                                                                for t in ("tool", "contract") for i in range(20)]))
    assert "non-empty on 0%" in run(root, "gate").stdout


# ------------------------------------------------------------------ gate
def gate_box(root, cit_ok=20, ft_calls=2, base_calls=2):
    checks(root, "ft-main")
    ids = [f"q{i}" for i in range(20)]
    w(root, "data/eval/p2_gate_ids.jsonl", jl([{"id": i} for i in ids]))
    w(root, "out/runs.map", "".join(f"gate/main|{s} dev on ft-main --ids data/eval/p2_gate_ids.jsonl\tg-{s}\n" for s in ("naive_rag", "s2a"))
      + "base-dev|s2a dev on base\tbase-s2a\nbase-dev|s2a adversarial on base\tbase-adv\n")
    for s in ("naive_rag", "s2a"):
        w(root, f"runs/g-{s}/results.jsonl", jl([{"id": i, "meta": {"citations_valid": k < cit_ok, "tool_calls": ft_calls}}
                                                 for k, i in enumerate(ids)]))
    w(root, "runs/base-s2a/results.jsonl", jl([{"id": i, "meta": {"tool_calls": base_calls}} for i in ids + ["other"]]))


def test_gate_verdicts(root):
    gate_box(root)
    r = run(root, "gate")
    assert r.returncode == 0 and "BREVITY FAIL" not in r.stdout, r.stdout + r.stderr
    gate_box(root, cit_ok=17)                                                              # (20 + 17) / 40 = 92.5%
    assert run(root, "gate").returncode == 1
    gate_box(root, ft_calls=0)
    assert "end-phase and ask" in run(root, "gate").stderr


def test_gate_tools_fail_points_to_contract_mix(root):
    gate_box(root)
    checks(root, "ft-main", ok=18)                                                         # 90% < 95%
    r = run(root, "gate")
    assert r.returncode == 1 and "contract_mix" in r.stderr


def test_gate_unfinished_run_is_missing(root):
    gate_box(root)
    w(root, "runs/g-s2a/results.jsonl", jl([{"id": "q0", "meta": {}}]))
    assert run(root, "gate").returncode == 2


# ------------------------------------------------------------------ load80.py (the 2b-lora-vs-merged load)
class FakeChat(BaseHTTPRequestHandler):
    bodies = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeChat.bodies.append(body)
        b = json.dumps({"choices": [{"message": {"content": "a " + body["messages"][0]["content"]}}],
                        "usage": {"completion_tokens": body["max_tokens"]}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def test_load80_writes_tok_s_and_the_first_20_texts(root):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeChat)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        w(root, "data/eval/dev.jsonl", jl([{"question": f"q{i}"} for i in range(100)]))
        (root / "out").mkdir()
        r = subprocess.run([sys.executable, str(V.parent / "load80.py"), "lora"], capture_output=True, text=True,
                           timeout=60, env={"PATH": "/usr/bin:/bin", "M7_ROOT": str(root), "C": "8",
                                            "VLLM_URL": f"http://127.0.0.1:{srv.server_port}"})
    finally:
        srv.shutdown()
    assert r.returncode == 0, r.stderr
    out = json.loads((root / "out/lora_vs_merged_lora.json").read_text())
    assert out["requests"] == 80 and out["tokens"] == 80 * 256 and out["tok_s"] > 0
    assert out["texts"] == [f"a q{i}" for i in range(20)]   # in question order, so lora and merged compare row by row
    assert all(b["temperature"] == 0 and b["ignore_eos"] and b["model"] == "smoke" for b in FakeChat.bodies)


# ------------------------------------------------------------------ R12 (plan 55): cap, parity
def r12_run(root, key, rid, rows_, spans_=None, override=None):
    import gzip
    with open(root / "out/runs.map", "a") as f:
        f.write(f"{key}\t{rid}\n")
    w(root, f"runs/{rid}/results.jsonl", jl(rows_))
    w(root, f"runs/{rid}/manifest.json", json.dumps({"agent_override": override or {}}))   # as runner.py writes it
    if spans_ is not None:
        with gzip.open(root / f"runs/{rid}/trace.jsonl.gz", "wt") as f:
            f.writelines(json.dumps({"name": "llm x", "attrs": {"langfuse.observation.type": "generation", **a}}) + "\n"
                         for a in spans_)


def cap_tree(root, s2a_reason, s0_reason, tool_errors=0):
    w(root, "out/runs.map", "")
    for s, r, b in (("s2a", s2a_reason, 330), ("s0", s0_reason, 1600)):
        r12_run(root, f"r12-cap-pre|{s} dev3 on-cap base --ids data/eval/v3/r12_ids/c1.txt", f"C{s}", [{"id": "q", "error": None}],
                [{"reasoning_tokens": r, "tool_call_errors": tool_errors if s == "s2a" else 0}], {"thinking_budget": b})


@pytest.mark.parametrize("s2a,s0,errs,want", [(300, 1500, 0, "all"), (360, 1600, 0, "all"), (2000, 1500, 0, "lite"),
                                              (300, 1500, 1, "lite"), (2000, 9000, 0, "skip")])
def test_cap_verdict_all_lite_skip(root, s2a, s0, errs, want):
    cap_tree(root, s2a, s0, errs)
    r = run(root, "cap")
    assert r.returncode == 0 and f"SET CAP={want}" in r.stdout, r.stdout + r.stderr


def test_cap_verdict_missing_run(root):
    w(root, "out/runs.map", "")
    assert run(root, "cap").returncode == 2


def parity_tree(root, merged_answers):
    w(root, "out/runs.map", "")
    lora = [{"id": f"q{i}", "answer": {"answer": "Dugtrio has a base Speed of 120. " * 6}} for i in range(10)]
    r12_run(root, "r12-parity|s0 dev3 off0 ft-all325a16 --ids data/eval/v3/r12_ids/parity.txt", "PL", lora)
    r12_run(root, "r12-parity|s0 dev3 off0 ft-merged --ids data/eval/v3/r12_ids/parity.txt", "PM",
            [{"id": f"q{i}", "answer": {"answer": a}} for i, a in enumerate(merged_answers)])


def test_parity_verdict_pass_and_fail(root):
    same = "Dugtrio has a base Speed of 120. " * 6
    parity_tree(root, [same] * 9 + [same[:40] + " different"])                 # 9/10 identical, one diverges early
    r = run(root, "parity")
    assert r.returncode == 0 and "VERDICT PASS parity" in r.stdout
    assert json.loads((root / "out/parity.json").read_text())["pass"] is True
    parity_tree(root, ["Diglett evolves into Dugtrio at level 26."] * 10)      # a different model: diverges at once
    r = run(root, "parity")
    assert r.returncode == 1 and "not the adapter" in r.stderr


def metrics_server(text: str):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            raw = text.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


@pytest.mark.parametrize("drafted,accepted,want", [
    (2300, 1600, "fp8mtp"),   # 70%: R12's merged acceptance
    (2300, 115, "fp8only"),   # 5%: a broken FP8 drafter (below R12's 10-21% break-even)
    (500, 400, "fp8only"),    # too few drafted tokens to judge
    (0, 0, "fp8only")])       # no spec counters: MTP never ran
def test_accept_verdict_picks_the_stack(root, drafted, accepted, want):
    """R13 (plan 57): STACK_MODE=fp8mtp only with >= 25% of >= 1,000 drafted tokens accepted; never a FAIL."""
    srv, url = metrics_server(f'vllm:spec_decode_num_draft_tokens_total{{model_name="m"}} {drafted}\n'
                              f"vllm:spec_decode_num_accepted_tokens_total {accepted}\n")
    try:
        r = run(root, "accept", VLLM_URL=url)
    finally:
        srv.shutdown()
    assert r.returncode == 0 and f"SET STACK_MODE={want}" in r.stdout, r.stdout + r.stderr


def test_accept_verdict_unreadable_server_falls_back(root):
    r = run(root, "accept", VLLM_URL="http://127.0.0.1:9")
    assert r.returncode == 0 and "SET STACK_MODE=fp8only" in r.stdout

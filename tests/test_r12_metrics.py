"""pokesage/eval/r12.py (R12, plan 55 Task 9): measured times from vLLM's per-request metrics and C=1 clocks, on a
fabricated rental (runs map, graded rows, box traces, speedbench files, soft-skip list)."""
import gzip
import json

import pytest

from pokesage.eval import r12

M = {"time_to_first_token_ms": 200.0, "generation_time_ms": 3800.0, "queue_time_ms": 9000.0, "mean_itl_ms": 25.0}


def span(name, sid, parent, start_s, dur_s=1.0, node=None, metrics=M, i=1000, o=160, r=120):
    return {"name": name, "span_id": sid, "parent_id": parent, "duration_ms": dur_s * 1000,
            "start": f"2026-12-07T00:00:{start_s:06.3f}+00:00",
            "attrs": {"question_id": "q0", "node": node, "input_tokens": i, "output_tokens": o, "reasoning_tokens": r,
                      **({"vllm_metrics": metrics} if metrics else {})}}


def test_measured_call_s_excludes_queue():
    assert r12.measured_call_s(span("llm s0", "a", "Q", 0)) == pytest.approx(4.0)   # 0.2 + 3.8, not the 9 s queue
    assert r12.measured_call_s(span("llm s0", "a", "Q", 0, metrics=None)) is None
    assert r12.measured_call_s(span("tool t", "t", "Q", 0, dur_s=0.5)) == 0.5


def test_question_meas_graph_and_ttfat():
    seq = [span("llm s2a", "c1", "Q", 0, node="s2a"), span("tool search_knowledge", "t", "Q", 2, dur_s=0.5),
           span("llm s2a", "c2", "Q", 3, node="s2a")]
    m = r12.question_meas(seq, "s2a")
    assert m["service_s"] == pytest.approx(8.5)
    assert m["ttfat_s"] == pytest.approx(8.5 - 40 * 0.025)   # the last call's 40 answer tokens stream at its ITL
    assert r12.question_meas(seq, "s2")["ttfat_s"] == m["service_s"]   # the Critic gates S2's answer
    seq[2]["attrs"].pop("vllm_metrics")
    assert r12.question_meas(seq, "s2a") is None


def test_validate_error_table():
    v = r12.validate([(10.0, 10.0), (12.0, 10.0), (20.0, 10.0)])
    assert v["n"] == 3 and v["median_rel_err"] == pytest.approx(0.2) and v["within_15pct"] == pytest.approx(1 / 3)


def test_acceptance_segments_restart(tmp_path):
    t = tmp_path / "telemetry.csv"
    t.write_text("utc,spec_drafts,spec_draft_tokens,spec_accepted\n"
                 "a,,,\nb,0,0,0\nc,100,100,60\nd,5,5,1\ne,105,105,51\n")   # a restart between c and d
    b = r12.acceptance(t)["boots"]
    assert len(b) == 2 and b[0]["rate"] == pytest.approx(0.6) and b[0]["mean_len"] == pytest.approx(1.6)
    assert b[1]["rate"] == pytest.approx(0.5)


def test_weights_gib_parse(tmp_path):
    log = tmp_path / "vllm.log"
    log.write_text("== 2026-12-07T00:00:00Z vllm serve base\nINFO Model loading took 17.66 GiB and 30 s\n"
                   "== 2026-12-07T01:00:00Z vllm serve awq\nINFO Model loading took 6.2 GiB and 9 s\n")
    assert r12.weights_gib(log) == {"vllm serve base": 17.66, "vllm serve awq": 6.2}


def test_server_memory_parse(tmp_path):
    log = tmp_path / "vllm.log"
    log.write_text("== 2026-12-07T00:00:00Z vllm serve base\nINFO Model loading took 17.66 GiB and 30 s\n"
                   "INFO Available KV cache memory: 22.5 GiB\nINFO GPU KV cache size: 698,000 tokens, Maximum x\n"
                   "== 2026-12-07T01:00:00Z vllm serve fp8\nINFO Model loading took 10.49 GiB and 9 s\n"
                   "== 2026-12-07T02:00:00Z vllm serve fp8\nINFO Model loading took 10.27 GiB and 9 s\n")
    assert r12.server_memory(log) == {"vllm serve base": {"weights": 17.66, "kv": 22.5, "tokens": 698000.0},
                                      "vllm serve fp8": {"weights": 10.27}}   # a restart keeps the last start


def test_r13_memory_picks_each_server_and_fails_loudly(tmp_path):
    mem = "INFO Model loading took {} GiB\nINFO Available KV cache memory: 20 GiB\nINFO GPU KV cache size: 9 tokens\n"
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text("== t vllm serve Qwen/Qwen3.5-9B --x\n" + mem.format(16.7) +
                 "== t vllm serve Qwen/Qwen3.5-9B --max-loras 1 --lora-modules ft-all325a16=/p\n" + mem.format(16.9) +
                 "== t vllm serve /m --served-model-name ft-merged --speculative-config {}\n" + mem.format(17.2))
    with pytest.raises(AssertionError, match="memory lines missing"):   # no FP8 + MTP server yet
        r12.r13_memory((a,))
    b.write_text("== t vllm serve /m --served-model-name ft-fp8mtp --quantization fp8\n" + mem.format(10.5))
    got = r12.r13_memory((a, b))
    assert {k: v["weights"] for k, v in got.items()} == {"base": 16.7, "lora": 16.9, "bf16mtp": 17.2, "fp8mtp": 10.5}


def rental(tmp_path, null_calls=0, skip=""):
    """Two r12 runs (one C=1 on base, one r12-q on ft-fp8), graded, with box traces and speeds."""
    runs, box = tmp_path / "runs", tmp_path / "box"
    (box / "speed").mkdir(parents=True)
    (box / "speed/base.json").write_text(json.dumps({"decode": {"1k": 40, "8k": 40, "32k": 38},
                                                      "prefill": {"2k": 9000, "10k": 10000, "30k": 9500},
                                                      "burst48_gen_tok_s": 600}))
    (box / "speed/base-nometrics.json").write_text(json.dumps({"decode": {}, "prefill": {}, "burst48_gen_tok_s": 625}))
    if skip:
        (box / "r12_skipped.txt").write_text(f"2026-12-07T00:00:00Z {skip} rc=1\n")
    m = tmp_path / "12.runs.map"
    m.write_text("smoke|s0 dev3 on base --limit 2\tS\nr12-c1|s0 dev3 on base --ids data/eval/v3/r12_ids/c1.txt\tA\n"
                 "r12-q|s0 dev3 on ft-fp8\tB\n")
    for rid in ("A", "B"):
        d = runs / rid / "box"
        d.mkdir(parents=True)
        rows = [{"id": f"q{i}", "verdict": "correct" if i % 2 else "incorrect", "grader": "code", "abstained": False,
                 "answer": {"answer": "x", "confidence": "high"}, "latency_ms": 4100.0, "error": None,
                 "meta": {"tokens_out": 160, "reasoning_tokens": 120, "tokens_in": 1000, "schema_first_try": True}}
                for i in range(10)]
        (runs / rid / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with gzip.open(d / "trace.jsonl.gz", "wt") as f:
            for i in range(10):
                s = span("llm s0", f"s{i}", None, 0, node="s0", metrics=None if i < null_calls else M)
                s["attrs"]["question_id"] = f"q{i}"
                f.write(json.dumps(s) + "\n")
    return m, box, runs


def test_build_measured_cells_validation_and_overhead(tmp_path):
    m, box, runs = rental(tmp_path)
    res = r12.build(m, box, runs)
    c = res["cells"]["r12-c1|s0|on|base"]
    assert c["meas_service_p50"] == pytest.approx(4.0) and c["wall_p50"] == pytest.approx(4.1) and not c["null_flag"]
    v = res["validation"]["r12-c1|s0|on|base"]
    assert v["n"] == 10 and v["D"] == 40 and v["P"] == 10000
    assert v["median_rel_err"] == pytest.approx(abs((1000 / 10000 + 160 / 40) - 4.1) / 4.1)   # 4.1 predicted vs 4.1 s
    assert res["metrics_overhead"] == pytest.approx(0.04)
    assert "r12-q|s0|on|ft-fp8" in res["cells"]
    assert "One user, measured" in r12.tables(res)


def test_null_metrics_flagged(tmp_path):
    m, box, runs = rental(tmp_path, null_calls=2)
    c = r12.build(m, box, runs)["cells"]["r12-q|s0|on|ft-fp8"]
    assert c["null_metrics_share"] == pytest.approx(0.2) and c["null_flag"]
    assert c["meas_service_p50"] == pytest.approx(4.0)   # questions with metrics still count; the rest are flagged


def test_cells_skip_soft_skipped_runs(tmp_path):
    m, box, runs = rental(tmp_path, skip="fp8")
    res = r12.build(m, box, runs)
    assert "r12-q|s0|on|ft-fp8" not in res["cells"] and res["skipped"] == ["fp8"]
    assert "Skipped arms" in r12.tables(res)


@pytest.mark.needs_data("data/eval/v3/dev.jsonl", "data/eval/v3/r12_ids/c1.txt")
def test_r13_best13_s3_ratio_and_accuracy_per_second(tmp_path):
    """R13 (plan 57): `eval r12 --phase 13` adds the user's FP8-vs-BF16 report, S3-rpc / S3-on at one user and
    accuracy per second, from a 13.runs.map whose references (R12 FP8 / merged, R8) sit in the same folder."""
    runs, box = tmp_path / "runs", tmp_path / "box"
    (box / "speed").mkdir(parents=True)

    def run(rid, ok, wall_s=30.0):   # every real row records latency_ms
        (runs / rid).mkdir(parents=True)
        (runs / rid / "results.jsonl").write_text("".join(json.dumps(
            {"id": f"q{i}", "verdict": "correct" if i < ok else "incorrect", "grader": "code", "abstained": False,
             "answer": {"answer": "x"}, "latency_ms": 1000 * wall_s, "error": None,
             "meta": {"tokens_out": 100, "reasoning_tokens": 50, "tokens_in": 500}}) + "\n"
            for i in range(10)))
    lines13, lines12, lines8 = [], [], []
    for s in ("s0", "naive_rag", "s2a"):
        for tag, lines, key in (("R13", lines13, f"r13-on3|{s} dev3 on ft-fp8mtp"), ("F8", lines12, f"r12-q|{s} dev3 on ft-fp8"),
                                ("MG", lines12, f"r12-q|{s} dev3 on ft-merged"), ("R8", lines8, f"v3-dev-w1|{s} dev3 on ft-all325a16")):
            run(f"{tag}-{s}", 8)
            lines.append(f"{key}\t{tag}-{s}")
    for think, wall in (("on", 20.0), ("on-rpc", 11.0)):
        run(f"C1-{think}", 8, wall)
        lines13.append(f"r13-c1|s2 dev3 {think} ft-fp8mtp --ids data/eval/v3/r12_ids/c1.txt\tC1-{think}")
    run("C1-s0", 8, 4.0)
    lines13.append("r13-c1|s0 dev3 on ft-fp8mtp --ids data/eval/v3/r12_ids/c1.txt\tC1-s0")
    for name, lines in (("13", lines13), ("12", lines12), ("8", lines8)):
        (tmp_path / f"{name}.runs.map").write_text("\n".join(lines) + "\n")
    res = r12.build(tmp_path / "13.runs.map", box, runs)
    assert res["best13"]["recommend"] == "fp8mtp" and res["best13"]["wait"] is True
    assert res["s3_rpc_over_on"] == {"ft-fp8mtp": pytest.approx(0.55)}
    assert res["acc_per_s"]["s0|on|ft-fp8mtp"]["acc_per_s"] == pytest.approx(0.8 / 4.0)
    t = r12.tables(res)
    assert "R13: FP8 vs BF16" in t and "compare within a system only" in t and "0.55×" in t
    assert "FP8 holds on every system's bar" in t
    # R13 rental: FP8 failed on s2a only, and the label said it failed on every system
    res["best13"]["fp8_holds"], res["best13"]["best13"]["s2a"]["holds"] = False, False
    assert "FP8 fails the bar on s2a)" in r12.tables(res)

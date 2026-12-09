"""pokesage/finetune without torch: rendering rows the way Qwen3.5 sees them when serving, prepare, window sort,
the stop and prune helpers, the config, and the contract-mix file. Runs on the Mac (no torch/transformers)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.finetune import contract_mix, data
from pokesage.finetune import train
from pokesage.finetune.train import finish, prune, setup, setup_diff, should_stop
from fakebox import fake_vllm

TEMPLATE = Path(__file__).parent / "fixtures" / "qwen3_5_chat_template.jinja"
SYSTEM = "You are PokéSage."


class FakeTok:
    """Strict fake of the Qwen3.5 tokenizer: the real chat template (rendered as the fake vLLM renders it), one token per
    character, except Qwen's added-vocabulary strings (tests/fixtures/qwen3_5_added_tokens.json, from the pinned
    revision), which are one token each, as in the real tokenizer."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, enable_thinking=True, tokenize=False):
        assert tokenize is False
        return fake_vllm.TEMPLATE.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                         enable_thinking=enable_thinking)

    def encode(self, text, add_special_tokens=False):
        return [ADDED[p] if p in ADDED else ord(c) for p in SPECIAL.split(text) if p for c in ([p] if p in ADDED else p)]


ADDED = json.loads((Path(__file__).parent / "fixtures/qwen3_5_added_tokens.json").read_text())["added_tokens"]
SPECIAL = __import__("re").compile("(" + "|".join(__import__("re").escape(t) for t in sorted(ADDED, key=len, reverse=True)) + ")")
BY_ID = {v: k for k, v in ADDED.items()}


def row(i=0, reasoning="", answer="Forty-five.", tier="L1_atomic", **kw) -> dict:
    content = f"<think>\n{reasoning}\n</think>\n\n{answer}" if reasoning else f"<think>\n\n</think>\n\n{answer}"
    return {"id": f"q{i}", "complexity": tier, "reasoning": reasoning, "answer": answer, "games": ["red"],
            "model": "deepseek-cc", "question": f"question {i}?", "epoch": 1, "stage": 1,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"question {i}?"},
                         {"role": "assistant", "content": content}], **kw}


def text(ids):
    return "".join(BY_ID.get(t) or chr(t) for t in ids)


def completion(ids, labels):
    return text(t for t, l in zip(ids, labels) if l != -100)


def test_labels_only_on_completion():
    ids, labels = data.render(row(reasoning="Gen 1 rate."), FakeTok(), thinking=True)
    n = labels.count(-100)
    assert labels[:n] == [-100] * n and -100 not in labels[n:]
    assert text(ids[:n]).endswith("<|im_start|>assistant\n<think>\n") and "question 0?" in text(ids[:n])
    assert completion(ids, labels) == "Gen 1 rate.\n</think>\n\nForty-five.<|im_end|>"


@pytest.mark.parametrize("thinking", [True, False])
def test_prefilled_think_not_duplicated(thinking):
    ids, labels = data.render(row(), FakeTok(), thinking=thinking)
    assert text(ids).count("<think>") == 1 and "<think>" not in completion(ids, labels)
    assert text(ids).endswith("Forty-five.<|im_end|>")
    with pytest.raises(ValueError, match="q0"):   # thinking off cannot prefill an empty think over real reasoning
        data.render(row(reasoning="why"), FakeTok(), thinking=False)


def test_split_rendering_puts_empty_think_in_prompt():
    r = row()
    assert data.thinking_for(r, "all_on") is True and data.thinking_for(r, "split") is False
    assert data.thinking_for(row(reasoning="why"), "split") is True
    ids, labels = data.render(r, FakeTok(), data.thinking_for(r, "split"))
    n = labels.count(-100)
    assert text(ids[:n]).endswith("<think>\n\n</think>\n\n") and completion(ids, labels) == "Forty-five.<|im_end|>"


def test_order_preserved(tmp_path):
    src, out = tmp_path / "train.jsonl", tmp_path / "prep.jsonl"
    rows = [row(i, reasoning="r" * (i % 3), tier="L3_temporal_or_trap" if i % 3 else "L1_atomic") for i in range(9)]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = data.prepare(src, out, FakeTok(), "split")
    got = [json.loads(l) for l in out.read_text().splitlines()]
    assert [g["id"] for g in got] == [r["id"] for r in rows]
    assert set(got[0]) >= {"id", "input_ids", "labels", "tier", "epoch"} and got[1]["tier"] == "L3_temporal_or_trap"
    lens = [len(g["input_ids"]) for g in got]
    assert {k: stats[k] for k in ("rows", "tokens", "max_tokens")} == {"rows": 9, "tokens": sum(lens), "max_tokens": max(lens)}


def test_too_long_row_raises(tmp_path):
    src = tmp_path / "train.jsonl"
    src.write_text(json.dumps(row(0)) + "\n" + json.dumps(row(7, answer="x" * 2000)) + "\n")
    with pytest.raises(ValueError, match="q7"):
        data.prepare(src, tmp_path / "prep.jsonl", FakeTok(), "all_on", max_len=1024)


def test_window_sort_deterministic_and_within_windows():
    lengths = [5, 9, 1, 9, 3, 7, 2, 8, 4, 6]
    order = data.window_sort(lengths, window=4)
    assert order == data.window_sort(lengths, window=4) and sorted(order) == list(range(10))
    for w in range(0, 10, 4):
        chunk = order[w:w + 4]
        assert set(chunk) == set(range(w, min(w + 4, 10)))   # nothing leaves its window
        assert [lengths[i] for i in chunk] == sorted((lengths[i] for i in chunk), reverse=True)
    assert order[:2] == [1, 3]   # equal lengths keep file order (stable)


def test_padded_tokens():
    assert data.padded_tokens([1, 5, 2, 2], batch=2) == 5 * 2 + 2 * 2
    assert data.padded_tokens([3, 1, 4], batch=2) == 3 * 2 + 4 * 1   # a short last batch pads only its own rows


def test_should_stop_nan_and_divergence():
    assert should_stop([], None) is None
    assert should_stop([2.0, 1.5], None) is None
    assert "nan" in should_stop([2.0, math.nan], 2.0)
    assert should_stop([1.0, 2.9], 1.0) is None
    assert "3" in should_stop([1.0, 3.1], 1.0)


def test_prune_keeps_best_and_epoch1(tmp_path):
    for name in ["checkpoint-200", "checkpoint-400", "checkpoint-800", "checkpoint-1000", "checkpoint-600",
                 "best_val", "epoch_1"]:
        (tmp_path / name).mkdir()
    removed = prune(tmp_path, keep=3)
    assert [p.name for p in removed] == ["checkpoint-200", "checkpoint-400"]   # by step number, not by name
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best_val", "checkpoint-1000", "checkpoint-600",
                                                          "checkpoint-800", "epoch_1"]


def test_config_values_loaded():
    c = settings.load("finetune")
    assert (c.lora_r, c.lora_alpha, c.lora_dropout) == (32, 32, 0.0)
    assert (c.batch_size, c.grad_accum, c.max_len, c.seed) == (32, 1, 32768, 3407)   # plan 35: one step per batch
    assert (c.warmup_steps, c.min_lr_rate, c.optim, c.weight_decay) == (20, 0.1, "adamw_8bit", 0.0)   # 390 steps (plan 46)
    assert (c.eval_save_steps, c.logging_steps, c.keep_last, c.rendering, c.window_sort) == (65, 10, 3, "all_on", False)
    assert (c.max_batch_tokens, c.w_think_floor, c.lr) == (32768, 0.10, 1.0e-4) and c.max_len <= c.max_batch_tokens
    assert c.revision == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert c.rclone_remote == "gdrive:Pokesage/Files/phase/runs/finetune"   # checkpoints reach Drive (Pause 1, plan 26)
    assert "in_proj_a" not in c.target_modules and "in_proj_b" not in c.target_modules


def _mix_src(tmp_path) -> Path:
    tiers = ["L1_atomic"] * 100 + ["L2_multi_attribute"] * 50 + ["L3_temporal_or_trap"] * 30 + ["L4_strategic_cot"] * 20
    rows = [row(i, tier=t, reasoning="why" if t.startswith(("L3", "L4")) else "",
                model="template" if i % 2 else "deepseek-cc") for i, t in enumerate(tiers)]
    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return src


def test_contract_rows_validate_against_Answer(tmp_path):
    out = tmp_path / "mix.jsonl"
    contract_mix.build(_mix_src(tmp_path), out)
    p = prompts.load("answer_closed_book")
    rows = [r for r in map(json.loads, out.read_text().splitlines()) if r.get("contract")]
    assert rows
    for r in rows:
        # the closed-book prompt is sent exactly as S0 and llm.check send it: one user turn, no system turn
        assert r["messages"][:-1] == [{"role": "user", "content": p.render(question=r["question"])}]
        content = r["messages"][-1]["content"]
        head, _, body = content.partition("</think>\n\n")
        assert content.startswith("<think>\n") and (head == "<think>\n\n" or r["reasoning"] in head)
        a = Answer.model_validate_json(body)
        assert a.answer_type == "answer" and a.answer == r["answer"] and a.confidence == "high"
        assert a.game_assumed == r["games"] and a.citations == []
        assert a.value is None   # value is for short code-gradable answers; graders read it before prose
        ids, labels = data.render(r, FakeTok(), data.thinking_for(r, "split"))   # still renders cleanly
        assert completion(ids, labels).endswith(body + "<|im_end|>")


def test_contract_mix_stratified_and_order_kept(tmp_path):
    src, out = _mix_src(tmp_path), tmp_path / "mix.jsonl"
    stats = contract_mix.build(src, out)
    got = [json.loads(l) for l in out.read_text().splitlines()]
    assert [g["id"] for g in got] == [json.loads(l)["id"] for l in src.read_text().splitlines()]
    by = {}
    for g in got:
        by[g["complexity"]] = by.get(g["complexity"], 0) + bool(g.get("contract"))
    assert by == {"L1_atomic": 10, "L2_multi_attribute": 5, "L3_temporal_or_trap": 3, "L4_strategic_cot": 2}
    assert stats["rows"] == 200 and stats["contract"] == 20
    contract_mix.build(src, tmp_path / "again.jsonl")
    assert (tmp_path / "again.jsonl").read_text() == out.read_text()   # same seed, same file


def test_stopped_run_exits_nonzero_without_final(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"step": 70, "loss": 9.9}))
    saved = []
    with pytest.raises(SystemExit) as e:
        finish(tmp_path, "loss is nan", saved.append)
    assert e.value.code not in (0, None) and "loss is nan" in str(e.value.code)
    assert saved == [] and not (tmp_path / "final").exists()
    assert json.loads((tmp_path / "status.json").read_text()) == {"step": 70, "loss": 9.9, "stop_reason": "loss is nan",
                                                                  "finished": False}
    finish(tmp_path, None, saved.append)
    assert saved == [str(tmp_path / "final")]


def test_finished_run_keeps_adapters_not_optimizer_state(tmp_path):
    # Drive gets every run each phase: a finished run keeps final/ and the best_val/epoch_1 adapters, nothing resumable
    for d in ("checkpoint-200", "checkpoint-400", "best_val", "epoch_1"):
        (tmp_path / d).mkdir()
        for f in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt",
                  "scheduler.pt", "rng_state.pth"):
            (tmp_path / d / f).write_text("x")
    finish(tmp_path, None, lambda p: Path(p).mkdir())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best_val", "epoch_1", "final"]
    for d in ("best_val", "epoch_1"):
        assert sorted(p.name for p in (tmp_path / d).iterdir()) == ["adapter_config.json", "adapter_model.safetensors",
                                                                     "trainer_state.json"]


def test_rclone_target_is_one_folder_per_run():
    assert train.remote_dir("gdrive:pokesage/m7/finetune/", Path("runs/finetune/main")) == "gdrive:pokesage/m7/finetune/main"


def test_setup_diff_names_changed_keys(tmp_path):
    cfg = settings.load("finetune")
    old = setup(Path("data/x.jsonl"), cfg)
    assert setup_diff(old, setup(Path("data/x.jsonl"), cfg.model_copy(update={"rclone_remote": "d:r"}))) == []
    new = setup(Path("data/y.jsonl"), cfg.model_copy(update={"lr": 2e-4, "lora_r": 16}))
    assert setup_diff(old, new) == ["data", "lora_r", "lr"]


def test_resume_refuses_changed_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "load_model", lambda cfg: pytest.fail("must refuse before loading the model"))
    run = ["--run", "r", "--data", "data/x.jsonl", "--out", str(tmp_path)]
    (tmp_path / "run_config.json").write_text(json.dumps({"setup": setup(Path("data/x.jsonl"),
                                                                         settings.load("finetune"))}))
    with pytest.raises(SystemExit, match="lr"):
        train.main(run + ["--resume", "--lr", "2e-4"])
    (tmp_path / "run_config.json").unlink()
    with pytest.raises(SystemExit, match="run_config.json"):
        train.main(run + ["--resume"])


def test_resume_only_from_an_existing_checkpoint(tmp_path):
    # run_config.json is written before the model loads, so a crash before step 200 leaves a run with no checkpoint
    assert train.resume_from(tmp_path, False) is None
    assert train.resume_from(tmp_path, True) is None
    (tmp_path / "best_val").mkdir()
    assert train.resume_from(tmp_path, True) is None
    (tmp_path / "checkpoint-5").mkdir()
    assert train.resume_from(tmp_path, True) is True and train.resume_from(tmp_path, False) is None


def test_save_steps_is_part_of_the_checked_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "load_model", lambda cfg: pytest.fail("must refuse before loading the model"))
    (tmp_path / "run_config.json").write_text(json.dumps({"setup": setup(Path("data/x.jsonl"), settings.load("finetune"))}))
    with pytest.raises(SystemExit, match="eval_save_steps"):
        train.main(["--run", "r", "--data", "data/x.jsonl", "--out", str(tmp_path), "--resume", "--save-steps", "5"])


def test_grad_ckpt_flag_is_part_of_the_checked_setup(tmp_path, monkeypatch):
    # the 2b memory probe's decision (GRAD_CKPT in settings.env) reaches training as a flag, not a config edit on the box
    class Loaded(Exception):
        pass

    def stop(cfg):
        raise Loaded(cfg.gradient_checkpointing)
    monkeypatch.setattr(train, "load_model", stop)
    with pytest.raises(Loaded) as e:
        train.main(["--run", "r", "--data", "data/x.jsonl", "--out", str(tmp_path), "--grad-ckpt", "off"])
    assert e.value.args[0] is False
    assert json.loads((tmp_path / "run_config.json").read_text())["setup"]["gradient_checkpointing"] is False
    with pytest.raises(Loaded) as e:
        train.main(["--run", "r2", "--data", "data/x.jsonl", "--out", str(tmp_path / "r2"), "--grad-ckpt", "unsloth"])
    assert e.value.args[0] == "unsloth"


def test_train_targets_mlp_overrides_the_lora_targets(tmp_path, monkeypatch):
    """plan 29 Task 6: `--targets mlp` trains LoRA on the MLP projections only, and the run's saved setup records it,
    so a --resume with other targets is refused."""
    from pokesage.finetune import train
    seen = {}

    def stop(cfg):
        seen["cfg"] = cfg
        raise SystemExit("stop before the model")
    monkeypatch.setattr(train, "load_model", stop)
    data_file = tmp_path / "train.jsonl"
    data_file.write_text("")
    with pytest.raises(SystemExit):
        train.main(["--run", "x", "--data", str(data_file), "--out", str(tmp_path / "run"), "--targets", "mlp"])
    assert seen["cfg"].target_modules == ["gate_proj", "up_proj", "down_proj"]
    saved = json.loads((tmp_path / "run" / "run_config.json").read_text())
    assert saved["setup"]["target_modules"] == ["gate_proj", "up_proj", "down_proj"]
    with pytest.raises(SystemExit):   # default: the yaml's full target list
        train.main(["--run", "y", "--data", str(data_file), "--out", str(tmp_path / "run2")])
    assert "q_proj" in seen["cfg"].target_modules


def _cfg_of(tmp_path, monkeypatch, *args):
    """The FinetuneCfg train.main builds for these CLI args (stopped before the model loads) and the saved setup."""
    seen = {}

    def stop(cfg):
        seen["cfg"] = cfg
        raise SystemExit("stop before the model")
    monkeypatch.setattr(train, "load_model", stop)
    data_file = tmp_path / "train.jsonl"
    data_file.write_text("")
    out = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
    with pytest.raises(SystemExit):
        train.main(["--run", "x", "--data", str(data_file), "--out", str(out), *args])
    return seen["cfg"], json.loads((out / "run_config.json").read_text())["setup"]


def test_train_rank_alpha_flags(tmp_path, monkeypatch):
    """plan 30: rank 16 at α 16 (strength 1.0, as main's 32/32); both are training settings, so resume checks them."""
    cfg, setup = _cfg_of(tmp_path, monkeypatch, "--rank", "16", "--alpha", "16")
    assert (cfg.lora_r, cfg.lora_alpha) == (16, 16) and (setup["lora_r"], setup["lora_alpha"]) == (16, 16)
    cfg, _ = _cfg_of(tmp_path, monkeypatch)
    assert (cfg.lora_r, cfg.lora_alpha) == (32, 32)   # the yaml's


def test_train_no_drive_and_keep_adapters_flags(tmp_path, monkeypatch):
    cfg, setup = _cfg_of(tmp_path, monkeypatch, "--no-drive", "--keep-adapters")
    assert cfg.rclone_remote == "" and cfg.keep_adapters is True
    assert "rclone_remote" not in setup and "keep_adapters" not in setup   # operational: a resume may change them
    cfg, _ = _cfg_of(tmp_path, monkeypatch)
    assert cfg.rclone_remote and cfg.keep_adapters is False


def test_keep_adapter_copies_only_the_adapter(tmp_path):
    """plan 30: a scan needs every snapshot, but prune() keeps 3 checkpoints and slim() deletes them all at the end:
    the adapter (not the optimizer state) is copied out of each checkpoint as it is saved."""
    ck = tmp_path / "checkpoint-150"
    ck.mkdir()
    for f in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt"):
        (ck / f).write_text(f)
    dst = train.keep_adapter(ck, tmp_path)
    assert dst == tmp_path / "adapters" / "step-150"
    assert sorted(p.name for p in dst.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    (ck / "adapter_config.json").write_text("v2")
    train.keep_adapter(ck, tmp_path)   # a repeat (resume) replaces the copy
    assert (dst / "adapter_config.json").read_text() == "v2"
    train.slim(tmp_path)
    assert not ck.exists() and (dst / "adapter_model.safetensors").exists()   # survives the end-of-run slim


# ---------------------------------------------------------------- R2 (plan 35): Dataset C rows, multi-turn render
from pokesage.agents.graph.critic import CriticVerdict  # noqa: E402
from pokesage.agents.graph.state import Plan, Route, SpecialistReport  # noqa: E402
from pokesage.finetune import qwen_format as qf  # noqa: E402
from pokesage.llm.client import get_client, strict_schema  # noqa: E402
from pokesage.tools.registry import all_tools  # noqa: E402

THINK = "Teacher think: Garchomp, Speed 102."
SPECS = [{"name": t.name, "description": t.description,
          "parameters": {k: v for k, v in t.json_schema.items() if k != "title"}}
         for n, t in all_tools().items() if n in ("get_pokemon", "search_knowledge")]
Q = {"role": "user", "content": "How fast is Garchomp?"}
SRC = {"role": "user", "content": "Sources:\n[E1] Garchomp base Speed 102.\n\nQuestion: How fast is Garchomp?"}
SYS_ = {"role": "system", "content": "You are PokéSage, a careful Pokémon assistant."}
CALL_ = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "get_pokemon", "arguments": '{"name": "Garchomp"}'}}]}
RES_ = {"role": "tool", "tool_call_id": "c1", "content": '{"evidence_id": "E1", "data": {"spe": 102}}'}
# shape -> (messages before the target turn, tools, output schema, the target is a tool call)
SHAPES_C = {"s0": ([Q], None, Answer, False), "naiverag": ([SRC], None, Answer, False),
            "s2a_t1": ([SYS_, Q], SPECS, Answer, True), "s2a_t2": ([SYS_, Q, CALL_, RES_], SPECS, Answer, False),
            "specialist": ([SYS_, Q], SPECS, SpecialistReport, True), "composer": ([SYS_, SRC], None, Answer, False),
            "critic": ([SYS_, SRC], None, CriticVerdict, False), "planner": ([Q], None, Plan, False),
            "router": ([Q], None, Route, False)}


def vllm_body(msgs, tools, output, thinking):
    """The request body the vLLM client builds (system note merged, tools, thinking switch), as agents send it."""
    c = get_client("pokesage-agent-vllm")
    return c._body(msgs, tools, strict_schema(output) if output else None, thinking, {})


def c_row(shape, thinking):
    msgs, tools, output, call = SHAPES_C[shape]
    body = vllm_body(msgs, tools, output, thinking)
    out = qf.normalize_output(json.dumps(fake_vllm.minimal_instance(strict_schema(output))), output)
    turn = qf.assistant_turn(reasoning=THINK if thinking else "", output=out,
                             tool_calls=[qf.normalize_tool_call("get_pokemon", {"name": "Garchomp"}, "c9")] if call else None)
    return qf.row_from_request(body, turn, rid=f"{shape}-{thinking}", part="C5", shape=shape), body


def starts(labels):
    """Indices where a supervised span begins."""
    return [i for i, x in enumerate(labels) if x != -100 and (i == 0 or labels[i - 1] == -100)]


@pytest.mark.parametrize("thinking", [True, False], ids=["on", "off"])
@pytest.mark.parametrize("shape", SHAPES_C)
def test_render_equals_fake_vllm_for_every_shape(shape, thinking):
    """E1: the prompt ids of every supervised turn decode to exactly what the (fake) vLLM renders for that request."""
    row, body = c_row(shape, thinking)
    assert qf.check_row(row, set(ADDED)) == []
    [it] = data.render_turns(row, FakeTok())
    s = starts(it["labels"])
    turns = [k for k, m in enumerate(row["messages"]) if m["role"] == "assistant"] if not thinking else [len(row["messages"]) - 1]
    assert len(s) == len(turns)
    for i, k in zip(s, turns):
        assert text(it["input_ids"][:i]) == fake_vllm.render({**body, "messages": row["messages"][:k]})
        end = it["input_ids"].index(ADDED["<|im_end|>"], i)   # each supervised span runs to its own <|im_end|>
        assert all(x != -100 for x in it["labels"][i:end + 1]) and (end + 1 == len(it["labels"]) or it["labels"][end + 1] == -100)
    if thinking:   # one turn: think, then </think> at full weight
        comp = text(it["input_ids"][s[0]:])
        assert comp.startswith(THINK + "\n</think>\n\n") and comp.endswith("<|im_end|>")
        assert ADDED["<think>"] not in it["input_ids"][s[0]:]


def test_tool_call_completion_is_qwen_xml():
    row, _ = c_row("s2a_t1", True)
    [it] = data.render_turns(row, FakeTok())
    comp = text(it["input_ids"][starts(it["labels"])[0]:])
    assert comp == (f"{THINK}\n</think>\n\n<tool_call>\n<function=get_pokemon>\n<parameter=name>\nGarchomp\n"
                    "</parameter>\n</function>\n</tool_call><|im_end|>")


def test_multiturn_off_every_assistant_turn_supervised_tools_masked():
    row, _ = c_row("s2a_t2", False)
    [it] = data.render_turns(row, FakeTok())
    sup = [text([t for t, l in zip(it["input_ids"], it["labels"]) if l != -100])]
    assert len(starts(it["labels"])) == 2 and sup[0].count("<|im_end|>") == 2
    assert "evidence_id" not in sup[0] and "<tool_call>" in sup[0]   # the tool result is never trained


def test_empty_think_never_supervised_in_off_rows():
    for shape in SHAPES_C:
        [it] = data.render_turns(c_row(shape, False)[0], FakeTok())
        sup = [t for t, l in zip(it["input_ids"], it["labels"]) if l != -100]
        assert ADDED["<think>"] not in sup and ADDED["</think>"] not in sup and it["think_spans"] == [], shape


def test_think_on_row_think_span_then_weight_one_from_close_tag():
    [it] = data.render_turns(c_row("naiverag", True)[0], FakeTok())
    (a, b), = it["think_spans"]
    assert text(it["input_ids"][a:b]) == THINK + "\n" and it["input_ids"][b] == ADDED["</think>"]
    w = data.token_weights(it["labels"], it["think_spans"], 0.2)
    assert set(w[a:b]) == {0.2} and set(w[b:]) == {1.0} and set(w[:a]) == {0.0}


class MergeTok(FakeTok):
    """Encodes "<|im_end|>\\n" as one token, so a turn's prompt tokenises differently inside the conversation."""

    def encode(self, text, add_special_tokens=False):
        parts = text.split("<|im_end|>\n")
        out = []
        for i, p in enumerate(parts):
            out += super().encode(p) + ([1_000_000] if i < len(parts) - 1 else [])
        return out


def test_supervised_span_unstable_falls_back_per_turn(tmp_path):
    row, body = c_row("s2a_t2", False)
    items = data.render_turns(row, MergeTok())
    assert len(items) == 2 and all(len(starts(it["labels"])) == 1 for it in items)
    src, out = tmp_path / "c.jsonl", tmp_path / "p.jsonl"
    src.write_text(json.dumps(row) + "\n")
    stats = data.prepare(src, out, MergeTok(), "all_on", max_len=100_000)
    assert stats["fallback_rows"] == 1 and [json.loads(x)["id"] for x in out.read_text().splitlines()] == \
        [f"{row['id']}#t0", f"{row['id']}#t1"]


def test_multiturn_prefix_mismatch_raises():
    class Drift(FakeTok):
        def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, enable_thinking=True, tokenize=False):
            t = super().apply_chat_template(messages, tools, add_generation_prompt, enable_thinking, tokenize)
            return t + "DRIFT" if add_generation_prompt else t
    with pytest.raises(ValueError, match="not a prefix"):
        data.render_turns(c_row("s2a_t2", False)[0], Drift())


def test_prepare_c_rows_stats_and_w_think(tmp_path):
    src, out = tmp_path / "c.jsonl", tmp_path / "p.jsonl"
    rows = [c_row("naiverag", True)[0], c_row("s2a_t2", False)[0]]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = data.prepare(src, out, FakeTok(), "all_on", max_len=100_000)
    assert st["think_tokens"] == len(THINK) + 1 and st["parts"]["C5"]["rows"] == 2
    assert st["w_think"] == data.w_think(st["think_tokens"], st["answer_tokens"])
    got = [json.loads(x) for x in out.read_text().splitlines()]
    assert got[0]["part"] == "C5" and got[0]["think_spans"] and got[1]["think_spans"] == []


def test_token_batches_respect_budget():
    lengths = [30_000, *[300 + 37 * i for i in range(31)]]
    bs = data.token_batches(lengths, 32_768)
    assert sorted(i for b in bs for i in b) == list(range(32)) and bs[0] == [0]
    assert all(len(b) * max(lengths[i] for i in b) <= 32_768 for b in bs)
    with pytest.raises(ValueError):
        data.token_batches([40_000], 32_768)


def test_w_think_floor_and_cap():
    assert data.w_think(10_200_000, 3_050_000) == pytest.approx(0.299, abs=1e-3)
    assert data.w_think(100, 1) == 0.10 and data.w_think(1, 5) == 1.0 and data.w_think(0, 5) == 1.0


FORCE_ = {"role": "user", "content": "Tool budget reached: answer now with what you have."}


@pytest.mark.parametrize("thinking", [True, False], ids=["on", "off"])
def test_mid_conversation_user_turn_falls_back_per_turn_and_matches_vllm(thinking):
    """R2 review #1: a budget FORCE (react.py, specialists.py) or a planner repair puts a user message mid-conversation;
    earlier assistant turns then render without a think block, so a thinking-off row splits per turn (served form)."""
    msgs = [SYS_, Q, CALL_, RES_, FORCE_]
    body = vllm_body(msgs, SPECS, Answer, thinking)
    out = qf.normalize_output(json.dumps(fake_vllm.minimal_instance(strict_schema(Answer))), Answer)
    row = qf.row_from_request(body, qf.assistant_turn(reasoning=THINK if thinking else "", output=out),
                              rid="force", part="C5", shape="s2a")
    items = data.render_turns(row, FakeTok())
    turns = [len(row["messages"]) - 1] if thinking else [k for k, m in enumerate(row["messages"]) if m["role"] == "assistant"]
    st = [(it, i) for it in items for i in starts(it["labels"])]
    assert len(st) == len(turns) and (thinking or len(items) == 2)
    for (it, i), k in zip(st, turns):
        assert text(it["input_ids"][:i]) == fake_vllm.render({**body, "messages": row["messages"][:k]})


def test_render_refuses_empty_think_on_row():
    """R2 review #5: an empty think under thinking on is token-identical to thinking off; never trained as "on"."""
    row, _ = c_row("naiverag", True)
    row["messages"][-1].pop("reasoning_content")
    with pytest.raises(ValueError, match="empty think"):
        data.render_turns(row, FakeTok())


def test_stop_at_keeps_the_setup_and_stops_only_from_its_step():
    from pokesage.finetune.train import stop_at_reached
    cfg = settings.load("finetune")
    full = setup(Path("data/x.jsonl"), cfg)
    assert setup_diff(full, setup(Path("data/x.jsonl"), cfg.model_copy(update={"stop_at": 65}))) == []   # resume allowed
    assert not stop_at_reached(64, 65) and stop_at_reached(65, 65) and not stop_at_reached(390, None)

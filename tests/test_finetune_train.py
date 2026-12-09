"""pokesage/finetune with torch: LoRA targets on the real Qwen3.5 architecture, the CPU merge, file-order training,
resume, metrics and the checkpoint policy. A tiny random model built from the real Qwen3.5-9B config.json (dims
shrunk) stands in for the 9B. Skipped where torch/transformers/peft are not installed (the Mac); run on Colab."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from pokesage import settings  # noqa: E402
from pokesage.finetune.merge import merge  # noqa: E402
from pokesage.finetune import train as ft  # noqa: E402
from pokesage.finetune.train import build_trainer, find_backbone, finish, target_names, weighted_loss_sum  # noqa: E402

CONFIG = Path(__file__).parent / "fixtures" / "qwen3_5_9b_config.json"   # Qwen/Qwen3.5-9B @ c2022362
TOK = SimpleNamespace(pad_token_id=0, eos_token_id=0)


def tiny_model():
    d = json.loads(CONFIG.read_text())
    cls = getattr(transformers, d["architectures"][0], None)
    if cls is None:
        pytest.skip(f"transformers {transformers.__version__} has no {d['architectures'][0]} (checked in Phase 2)")
    t = d["text_config"]
    t.pop("dtype", None)
    t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4, layer_types=t["layer_types"][:4],
             num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_key_head_dim=16,
             linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, vocab_size=512,
             eos_token_id=1, rope_parameters={**t["rope_parameters"], "mrope_section": [3, 3, 2]})  # 64*0.25/2 = 8
    d["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    d.update(image_token_id=500, video_token_id=501, vision_start_token_id=502, vision_end_token_id=503)
    torch.manual_seed(0)
    return cls(transformers.AutoConfig.for_model(d.pop("model_type"), **d)).eval()


def lora_model(cfg):
    m = tiny_model()
    torch.manual_seed(1)
    return peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=8, target_modules=cfg.target_modules,
                                                  init_lora_weights=False))


def rows(n=40):
    g = torch.Generator().manual_seed(2)
    out = []
    for i in range(n):
        ids = [i + 2] + torch.randint(2, 500, (5 + i % 5,), generator=g).tolist()   # first token = row number
        out.append({"id": f"q{i}", "input_ids": ids, "labels": [-100] * 3 + ids[3:], "tier": "L1_atomic",
                    "epoch": 1, "stage": 1 + i // 20})
    return out


def small_cfg(**kw):
    base = dict(batch_size=2, grad_accum=1, optim="adamw_torch", eval_save_steps=15, logging_steps=1,
                warmup_steps=2, lr=1e-3, max_steps=30)
    return settings.load("finetune").model_copy(update={**base, **kw})


def trainer(out, cfg, data=None):
    data = data or rows()
    return build_trainer(lora_model(cfg), TOK, data, {"all": data[:4], "l12": data[:2], "l34": data[2:4]}, cfg, out)


def test_tiny_qwen35_targets_exist():
    cfg = settings.load("finetune")
    m = tiny_model()
    names = target_names(m, cfg.target_modules)
    for t in cfg.target_modules:
        assert any(n.endswith("." + t) for n in names), f"{t} matches no language-model layer"
    assert all(isinstance(m.get_submodule(n), torch.nn.Linear) for n in names)
    assert any(n.endswith(".in_proj_a") for n, _ in m.named_modules())   # the left-out GDN group is real
    # the short names (what load_model gives Unsloth) wrap exactly those layers: nothing under visual.* or mtp.*
    pm = peft.get_peft_model(m, peft.LoraConfig(r=4, target_modules=cfg.target_modules))
    wrapped = {n.split("base_model.model.", 1)[1].rsplit(".lora_A", 1)[0] for n, _ in pm.named_modules()
               if n.endswith(".lora_A")}
    assert wrapped == set(names)


def test_merge_matches_adapter_logits(tmp_path):
    from tokenizers import Tokenizer, models

    cfg = settings.load("finetune")
    m = tiny_model()
    m.save_pretrained(tmp_path / "base")
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0, "<pad>": 1}, unk_token="<unk>")),
        unk_token="<unk>", pad_token="<pad>").save_pretrained(tmp_path / "base")
    x = torch.randint(2, 500, (2, 12))
    with torch.no_grad():
        base_logits = m(input_ids=x).logits
        torch.manual_seed(1)
        pm = peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=8, target_modules=cfg.target_modules,
                                                    init_lora_weights=False)).eval()
        want = pm(input_ids=x).logits
    pm.save_pretrained(tmp_path / "adapter")
    assert (want - base_logits).abs().max() > 1e-2   # the adapter really changes the output
    # fp32 so the check measures the merge itself, not bf16 rounding (the box merges in bf16)
    merge(str(tmp_path / "base"), tmp_path / "adapter", tmp_path / "merged", dtype="float32")
    merged = type(m).from_pretrained(tmp_path / "merged").eval()
    with torch.no_grad():
        got = merged(input_ids=x).logits
    assert (got - want).abs().max() <= 1e-3
    assert (tmp_path / "merged" / "tokenizer.json").exists()


def test_merge_refuses_an_adapter_that_changes_nothing(tmp_path):
    cfg = settings.load("finetune")
    m = tiny_model()
    m.save_pretrained(tmp_path / "base")
    # default init: lora_B = 0, so merging gives back the base weights (what a silently unloaded adapter looks like)
    peft.get_peft_model(m, peft.LoraConfig(r=4, target_modules=cfg.target_modules)).save_pretrained(tmp_path / "adapter")
    with pytest.raises(RuntimeError, match="did not apply"):
        merge(str(tmp_path / "base"), tmp_path / "adapter", tmp_path / "merged", dtype="float32")
    assert not (tmp_path / "merged").exists()


def test_sequential_sampler_keeps_order(tmp_path):
    data = rows()
    tr = trainer(tmp_path, small_cfg(), data)
    seen = [r["input_ids"][0] for b in tr.get_train_dataloader() for r in b["rows"]]   # one batch = one step (plan 35)
    assert seen == [r["input_ids"][0] for r in data]


def test_resume_skips_consumed_batches_in_order(tmp_path):
    from transformers import TrainerCallback

    class StopAt(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step == 15:
                control.should_training_stop = True

    def losses(tr):
        return {h["step"]: h["loss"] for h in tr.state.log_history if "loss" in h}

    cfg = small_cfg()
    full = trainer(tmp_path / "a", cfg)
    full.train()
    half = trainer(tmp_path / "b", cfg)
    half.add_callback(StopAt())
    half.train()
    assert (tmp_path / "b" / "checkpoint-15").is_dir() and half.state.global_step == 15
    resumed = trainer(tmp_path / "b", cfg)
    resumed.train(resume_from_checkpoint=True)
    a, b = losses(full), losses(resumed)
    assert all(abs(a[s] - b[s]) <= 1e-3 for s in range(16, 31)), [(s, a[s], b[s]) for s in range(16, 31)]


def test_metrics_line_fields(tmp_path):
    trainer(tmp_path, small_cfg(logging_steps=10, max_steps=20)).train()
    lines = [json.loads(line) for line in (tmp_path / "train_metrics.jsonl").read_text().splitlines()]
    lines = [x for x in lines if "loss" in x]   # eval lines (eval_all_loss, ...) are checked in the next test
    assert [x["step"] for x in lines] == [10, 20]
    assert set(lines[0]) == {"step", "epoch", "stage", "loss", "lr", "grad_norm", "tokens_per_s"}
    assert lines[0]["stage"] == 1 and lines[1]["stage"] == 2 and lines[0]["tokens_per_s"] > 0
    assert json.loads((tmp_path / "status.json").read_text())["step"] == 20


def test_last_step_is_evaluated_and_val_loss_is_logged(tmp_path):
    # Pause 1 (2026-11-23): 1 epoch of train_6k is 187 steps, eval every 200, so the LR check and the render probe
    # would end with no val loss at all, and eval losses lived only in checkpoints' trainer_state.json
    trainer(tmp_path, small_cfg(eval_save_steps=7, max_steps=10)).train()
    # HF logs each eval set in its own call (Colab T4, 2026-11-23: a line per set, not one line per eval)
    by_step = {}
    for x in map(json.loads, (tmp_path / "train_metrics.jsonl").read_text().splitlines()):
        if any(k.startswith("eval_") for k in x):
            by_step.setdefault(x["step"], set()).update(x)
    assert sorted(by_step) == [7, 10] and by_step[10] == {"step", "eval_all_loss", "eval_l12_loss", "eval_l34_loss"}


def test_checkpoint_policy(tmp_path):
    # 40 rows / 2 per step: epoch 1 ends at step 20, not a save step (7, 14, 21, 28): it is saved anyway
    trainer(tmp_path, small_cfg(eval_save_steps=7)).train()
    steps = sorted(int(p.name.split("-")[1]) for p in tmp_path.glob("checkpoint-*"))
    assert len(steps) == 3 and 28 in steps and 7 not in steps   # the last 3 (30 too if the trainer saves at the end)
    assert json.loads((tmp_path / "epoch_1" / "trainer_state.json").read_text())["global_step"] == 20
    assert (tmp_path / "best_val" / "trainer_state.json").exists()


def test_stop_callback_stops_and_run_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "should_stop", lambda losses, first50: "loss is nan" if len(losses) >= 3 else None)
    tr = trainer(tmp_path, small_cfg())
    tr.train()
    assert tr.state.global_step == 3 and tr.stop_callback.reason == "loss is nan"
    with pytest.raises(SystemExit):
        finish(tmp_path, tr.stop_callback.reason, tr.save_model)
    assert not (tmp_path / "final").exists()
    assert json.loads((tmp_path / "status.json").read_text())["stop_reason"] == "loss is nan"


# ---------------------------------------------------------------- R2 (plan 35): backbone-only weighted loss
def _batch(rs):
    n = max(len(r["input_ids"]) for r in rs)
    t = lambda xs, f: torch.tensor([x + [f] * (n - len(x)) for x in xs])   # noqa: E731
    return (t([r["input_ids"] for r in rs], 0), t([[1] * len(r["input_ids"]) for r in rs], 0),
            t([r["labels"] for r in rs], -100))


def test_find_backbone_exactly_one():
    import copy
    m = lora_model(small_cfg())
    bb = find_backbone(m)
    assert hasattr(bb, "embed_tokens") and "visual" not in type(bb).__name__.lower()
    with pytest.raises(RuntimeError, match="exactly one"):
        find_backbone(torch.nn.ModuleDict({"a": bb, "b": copy.deepcopy(bb)}))


def test_backbone_loss_equals_model_loss():
    """M3: with every weight 1, our loss = the model's own loss (shift and gather right), tiny fp32 model."""
    m = lora_model(small_cfg()).float()
    ids, mask, lab = _batch(rows(6))
    ls, ws = weighted_loss_sum(find_backbone(m), m.get_output_embeddings(), ids, mask, lab, (lab != -100).float())
    ref = m(input_ids=ids, attention_mask=mask, labels=lab).loss
    assert abs((ls / ws).item() - ref.item()) <= 1e-5, (ls / ws, ref)


def test_chunked_ce_equals_one_pass():
    """Plan 46 Task 7: lm_head + CE in checkpointed chunks gives the same loss and LoRA gradients as one pass."""
    m = lora_model(small_cfg()).float()
    ids, mask, lab = _batch(rows(6))
    w = (lab != -100).float() * 0.5
    grads = []
    for chunk in (3, 10 ** 9):
        m.zero_grad()
        ls, ws = weighted_loss_sum(find_backbone(m), m.get_output_embeddings(), ids, mask, lab, w, chunk=chunk)
        (ls / ws).backward()
        grads.append((ls.item(), [p.grad.clone() for n, p in m.named_parameters() if "lora_" in n and p.grad is not None]))
    (a, ga), (b, gb) = grads
    assert abs(a - b) <= 1e-5 and ga and all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ga, gb))


def test_lm_head_sees_only_supervised_rows():
    """M4: lm_head never gets a full [batch, seq, hidden] input, only the supervised positions."""
    m = lora_model(small_cfg())
    ids, mask, lab = _batch(rows(6))
    seen = []
    h = m.get_output_embeddings().register_forward_hook(lambda mod, inp, out: seen.append(tuple(inp[0].shape)))
    weighted_loss_sum(find_backbone(m), m.get_output_embeddings(), ids, mask, lab, (lab != -100).float())
    h.remove()
    assert seen == [(int((lab[:, 1:] != -100).sum()), 64)]


def test_step_loss_same_for_any_micro_split(tmp_path):
    """M5: one 32-row step gives the same loss and gradients however max_batch_tokens cuts it into micro-batches."""
    data = rows(32)
    data[0] = {**data[0], "input_ids": data[0]["input_ids"] * 6, "labels": [-100] * 3 + (data[0]["input_ids"] * 6)[3:]}
    for r in data[1:8]:
        r["think_spans"] = [[3, 5]]
    out = []
    for budget in (10_000, 120, 60):
        cfg = small_cfg(batch_size=32, max_batch_tokens=budget)
        tr = build_trainer(lora_model(cfg), TOK, data, {"all": data[:4]}, cfg, tmp_path / str(budget), w_think=0.2)
        tr.model.float()
        for prm in tr.model.parameters():
            prm.grad = None
        loss = tr._step_loss(data, backward=True)
        grads = torch.cat([prm.grad.flatten() for prm in tr.model.parameters() if prm.grad is not None])
        out.append((loss.item(), grads, len(__import__("pokesage.finetune.data", fromlist=["x"]).token_batches(
            [len(r["input_ids"]) for r in data], budget))))
    assert len({n for _, _, n in out}) == 3   # three different cuts
    for loss, g, _ in out[1:]:
        assert abs(loss - out[0][0]) <= 1e-6 and torch.allclose(g, out[0][1], atol=1e-5)


def test_stop_at_keeps_a_checkpoint_and_the_full_schedule(tmp_path):
    """Plan 46 (R8 arms stop at 65, then 195): cfg.stop_at ends the run with a checkpoint at that step (not a save
    step here), and a resume continues the same full-length LR schedule and losses as an uninterrupted run."""
    def hist(tr, key):
        return {h["step"]: h[key] for h in tr.state.log_history if key in h}
    full = trainer(tmp_path / "a", small_cfg())
    full.train()
    part = trainer(tmp_path / "b", small_cfg(stop_at=7))
    part.train()
    assert part.state.global_step == 7 and (tmp_path / "b" / "checkpoint-7").is_dir() and part.state.max_steps == 30
    resumed = trainer(tmp_path / "b", small_cfg())
    resumed.train(resume_from_checkpoint=True)
    for key, tol in (("learning_rate", 1e-12), ("loss", 1e-3)):
        a, b = hist(full, key), hist(resumed, key)
        assert all(abs(a[s] - b[s]) <= tol for s in range(8, 31)), (key, [(s, a[s], b[s]) for s in range(8, 31)])


def test_strip_attention_on_a_real_qwen35_peft_adapter(tmp_path):
    """Plan 46 Task 7: adapter_ops' pure-Python writer against the safetensors library on real PEFT key names; PEFT
    loads the stripped adapter, and its MLP tensors are byte-identical."""
    from safetensors.torch import load_file

    from pokesage.finetune import adapter_ops
    cfg = settings.load("finetune")
    lora_model(cfg).save_pretrained(tmp_path / "all")
    n = adapter_ops.strip_attention(tmp_path / "all", tmp_path / "strip")
    full, got = load_file(tmp_path / "all" / adapter_ops.WEIGHTS), load_file(tmp_path / "strip" / adapter_ops.WEIGHTS)
    assert n == len(got) > 0 and set(got) == {k for k in full if ".mlp." in k}
    assert all(torch.equal(full[k], got[k]) for k in got)
    assert any("linear_attn" in k for k in full) and not any("attn" in k for k in got)   # GDN and attention both gone
    peft.PeftModel.from_pretrained(tiny_model(), tmp_path / "strip")   # loads with MLP-only target_modules

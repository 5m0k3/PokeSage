"""LoRA training on a pre-ordered Dataset A file (curriculum or shuffled), with a crash-safe checkpoint policy.

    python -m pokesage.finetune.train --run main --data data/synth/final/train.jsonl [--lr 1e-4] [--resume]
                                                  [--save-steps 5]   # eval + checkpoint interval (2b-resume)

Rows are read strictly in file order (SequentialSampler), so the order in train.jsonl is the order trained, and
--resume skips exactly the batches already seen. Every 200 steps: val loss on all / L1+L2 / L3+L4, then a checkpoint;
the last 3 are kept plus best_val/ (lowest eval_all_loss) and epoch_1/. torch, transformers, peft and unsloth are
imported inside functions only, so this module (and its pure helpers) imports on a machine without them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from pokesage import settings
from pokesage.finetune import data
from pokesage.ingest.common import PROJECT_ROOT

L12 = {"L1_atomic", "L2_multi_attribute"}
RESUME_FREE = {"rclone_remote", "keep_last", "logging_steps", "keep_adapters", "stop_at"}   # operational; every other setting changes the training


# ---------------------------------------------------------------- pure helpers (tested on the Mac)
def remote_dir(remote: str, out: Path) -> str:
    """Each run gets its own folder under the remote, so two runs never overwrite each other's files on Drive."""
    return f"{remote.rstrip('/')}/{out.name}"


def should_stop(losses: list[float], first50_mean: float | None) -> str | None:
    """Why training must stop now, or None: the last logged loss is NaN/inf, or above 3x the first-50-step mean."""
    if not losses:
        return None
    last = losses[-1]
    if not math.isfinite(last):
        return f"loss is {last}"
    if first50_mean is not None and last > 3 * first50_mean:
        return f"loss {last:.4f} > 3 x first-50-step mean {first50_mean:.4f}"
    return None


def stop_at_reached(step: int, stop_at: int | None) -> bool:
    """--stop-at (plan 46, R8): end at this step with its checkpoint kept, so a later --resume continues the same
    full-length LR schedule (the E-fork arms stop at 65 for the tripwire, then at 195)."""
    return stop_at is not None and step >= stop_at


def prune(ckpt_dir: Path, keep: int = 3) -> list[Path]:
    """Delete all but the newest `keep` checkpoint-N dirs (by step). best_val/ and epoch_1/ are never touched."""
    ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    gone = ckpts[:-keep]
    for p in gone:
        shutil.rmtree(p)
    return gone


def setup(data_path: Path, cfg: settings.FinetuneCfg) -> dict:
    """What a run trains on and with; --resume must see the same."""
    return {"data": str(Path(data_path).resolve()),
            **{k: v for k, v in cfg.model_dump().items() if k not in RESUME_FREE}}


def resume_from(out: Path, resume: bool) -> bool | None:
    """Trainer's resume_from_checkpoint: True only if a checkpoint exists; a run that died before its first save
    starts fresh (same checked setup), since HF raises "No valid checkpoint found" on True with none."""
    return True if resume and any(out.glob("checkpoint-*")) else None


def setup_diff(old: dict, new: dict) -> list[str]:
    return sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))


def finish(out: Path, reason: str | None, save_final) -> None:
    """End of a run. A stopped run gets no final/ and exits non-zero, so nothing downstream takes it as done."""
    if reason:
        status = out / "status.json"
        _write_json(status, {**(json.loads(status.read_text()) if status.exists() else {}),
                             "stop_reason": reason, "finished": False})
        raise SystemExit(f"training stopped: {reason} (see {status})")
    save_final(str(out / "final"))
    slim(out)


def slim(out: Path) -> None:
    """A finished run never resumes, so its optimizer state only fills Drive (15 GB, synced every phase): drop the
    checkpoint-N dirs and the resume-only files in best_val/ and epoch_1/, keeping their adapters for reports."""
    for p in out.glob("checkpoint-*"):
        shutil.rmtree(p)
    for d in (out / "best_val", out / "epoch_1"):
        for pat in ("optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state*.pth"):
            for f in d.glob(pat):
                f.unlink()


def keep_adapter(ckpt: Path, out: Path) -> Path:
    """The adapter of checkpoint-N (no optimizer state) as out/adapters/step-N/, outside what prune() and slim() delete,
    so every snapshot can be served and scanned after the run (plan 30)."""
    dst = out / "adapters" / f"step-{ckpt.name.rsplit('-', 1)[1]}"
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(ckpt / f, tmp / f)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return dst


def _copy_dir(src: Path, dst: Path) -> None:
    """Replace dst with a copy of src; the old dst stays until the new copy is complete."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, default=str))
    os.replace(tmp, path)


def target_names(model, names: list[str]) -> list[str]:
    """Full names of the language model's layers whose last part is in `names` (never under visual or mtp)."""
    return [n for n, _ in model.named_modules()
            if n.rsplit(".", 1)[-1] in names and not {"visual", "mtp"} & set(n.split("."))]


# ---------------------------------------------------------------- model
def load_model(cfg: settings.FinetuneCfg):
    """Qwen3.5-9B in bf16 with LoRA on cfg.target_modules, through Unsloth. Refuses LoRA outside the language model."""
    from unsloth import FastLanguageModel   # first: Unsloth patches transformers when imported

    import torch

    # use_exact_model_name: Unsloth otherwise may swap Qwen/... for its unsloth/... mirror, whose revision isn't pinned
    model, tokenizer = FastLanguageModel.from_pretrained(cfg.base_model, revision=cfg.revision, dtype=torch.bfloat16,
                                                         max_seq_length=cfg.max_len, load_in_4bit=False,
                                                         use_exact_model_name=True)
    print(f"loaded {type(model).__name__} from {model.config._name_or_path} (want {cfg.base_model}@{cfg.revision})")
    want = set(target_names(model, cfg.target_modules))
    model = FastLanguageModel.get_peft_model(model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                             lora_dropout=cfg.lora_dropout, target_modules=cfg.target_modules,
                                             bias="none", use_gradient_checkpointing=cfg.gradient_checkpointing,
                                             random_state=cfg.seed)
    got = {n.split("base_model.model.", 1)[-1].rsplit(".lora_A", 1)[0] for n, _ in model.named_modules()
           if n.endswith(".lora_A")}
    if got != want:   # vLLM refuses an adapter with layers it can't map (visual, mtp, a partial packed group)
        raise RuntimeError(f"LoRA layers differ from the language-model targets: extra {sorted(got - want)[:5]}, "
                           f"missing {sorted(want - got)[:5]}")
    return model, getattr(tokenizer, "tokenizer", tokenizer)   # a multimodal processor wraps the text tokenizer


# ---------------------------------------------------------------- callbacks
def _callbacks(train_ds: list[dict], cfg, out: Path):
    from transformers import TrainerCallback

    rps = cfg.batch_size * cfg.grad_accum   # rows per optimizer step
    n = len(train_ds)
    cum = [0]
    for r in train_ds:
        cum.append(cum[-1] + len(r["input_ids"]))

    def tokens(step: int) -> int:   # real (unpadded) tokens consumed after `step` steps, across passes
        k = step * rps
        return (k // n) * cum[n] + cum[k % n]

    def at(step: int) -> tuple[dict, int]:   # the last row of `step` and the data epoch it belongs to
        k = max(step, 1) * rps - 1
        return train_ds[k % n], train_ds[k % n].get("epoch") or 1 + k // n   # file epoch, else the pass number

    last_e1 = max((i for i, r in enumerate(train_ds) if (r.get("epoch") or 1) == 1), default=n - 1)
    epoch1_step = math.ceil((last_e1 + 1) / rps)   # train.jsonl: first step past the last epoch-1 row

    class StopCallback(TrainerCallback):
        reason = None

        def on_log(self, args, state, control, logs=None, **kw):
            losses = [h["loss"] for h in state.log_history if "loss" in h]   # log_history survives --resume
            first = [h["loss"] for h in state.log_history if "loss" in h and h["step"] <= 50]
            reason = should_stop(losses, sum(first) / len(first) if state.global_step > 50 and first else None)
            if reason and logs is not None and "loss" in logs:
                logs["stop_reason"] = self.reason = reason   # MetricsCallback writes it to status.json
                control.should_training_stop = True

    class MetricsCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            self.t, self.step = time.time(), state.global_step

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            ev = [k for k in logs if k.startswith("eval_") and k.endswith("_loss")]
            if ev:   # the val losses the LR check (2c) compares; HF logs each eval set (all, l12, l34) in its own call
                with open(out / "train_metrics.jsonl", "a") as f:
                    f.write(json.dumps({"step": state.global_step, **{k: logs[k] for k in ev}}) + "\n")
            if "loss" in logs:
                now, (r, epoch) = time.time(), at(state.global_step)
                rate = (tokens(state.global_step) - tokens(self.step)) / max(now - self.t, 1e-9)
                line = {"step": state.global_step, "epoch": epoch, "stage": r.get("stage"), "loss": logs["loss"],
                        "lr": logs.get("learning_rate"), "grad_norm": logs.get("grad_norm"),
                        "tokens_per_s": round(rate, 1)}
                with open(out / "train_metrics.jsonl", "a") as f:
                    f.write(json.dumps(line) + "\n")
                self.t, self.step = now, state.global_step
            _write_json(out / "status.json", {"step": state.global_step, "max_steps": state.max_steps,
                                              "epoch": state.epoch, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **logs})

    class CheckpointCallback(TrainerCallback):
        best_pending = False

        def on_step_end(self, args, state, control, **kw):
            if state.global_step == epoch1_step:
                control.should_save = True
            if state.global_step == state.max_steps:   # a run shorter than eval_save_steps still ends with a val loss
                control.should_evaluate = control.should_save = True
            if stop_at_reached(state.global_step, cfg.stop_at):   # checkpoint kept for --resume; no final/ yet
                control.should_save = control.should_training_stop = True

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if metrics and "eval_all_loss" in metrics:   # log_history already holds this eval, so <= min means best
                self.best_pending = metrics["eval_all_loss"] <= min(
                    h["eval_all_loss"] for h in state.log_history if "eval_all_loss" in h)

        def on_save(self, args, state, control, **kw):
            ckpt = out / f"checkpoint-{state.global_step}"
            if self.best_pending:
                _copy_dir(ckpt, out / "best_val")
                self.best_pending = False
            if state.global_step == epoch1_step:
                _copy_dir(ckpt, out / "epoch_1")
            if cfg.keep_adapters:
                keep_adapter(ckpt, out)
            prune(out, cfg.keep_last)
            if cfg.rclone_remote:   # fire and forget: a slow upload must never stall training
                try:
                    subprocess.Popen(["rclone", "copy", str(out), remote_dir(cfg.rclone_remote, out), "--exclude", "**/optimizer.pt"])
                except OSError as e:   # no rclone binary: warn, the checkpoint is safe on local disk
                    print(f"warning: rclone copy failed to start: {e}")

    return [StopCallback(), MetricsCallback(), CheckpointCallback()]


# ---------------------------------------------------------------- loss (plan 35)
def find_backbone(model):
    """The text backbone: the one module with embed_tokens, layers and norm outside visual/mtp. Qwen3.5 is multimodal
    and loaded through Unsloth + PEFT, so its path (`…model.language_model`?) is found, never assumed (F19)."""
    hits = [m for n, m in model.named_modules() if not {"visual", "mtp"} & set(n.split("."))
            and all(hasattr(m, a) for a in ("embed_tokens", "layers", "norm"))]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one text backbone, found {len(hits)}")
    return hits[0]


CE_CHUNK = 2048   # supervised positions per lm_head call: 2,048 x 248,320 x 6 bytes ~ 3 GB of logits at a time


def weighted_loss_sum(backbone, lm_head, input_ids, attention_mask, labels, weights, chunk: int = CE_CHUNK):
    """(sum of weighted token losses, sum of weights). Logits only at supervised positions: the backbone's hidden
    states are shifted (hidden t predicts label t+1; labels are aligned with input_ids), gathered where a label is
    set, and only those rows go through lm_head; a 248k vocabulary at 32k positions would be ~16 GB in bf16.
    The supervised positions go through lm_head + CE `chunk` at a time, each chunk checkpointed (its logits are
    recomputed in the backward pass): a micro-batch of short, mostly supervised rows reached 9,061 positions = 13.5 GB
    of logits at once (measured on Dataset C, plan 46 Task 7)."""
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    h = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    lab, w = labels[:, 1:], weights[:, 1:]
    sel = lab != -100
    hs, ys, ws = h[:, :-1][sel], lab[sel], w[sel]

    def part(hc, yc, wc):
        return (F.cross_entropy(lm_head(hc).float(), yc, reduction="none") * wc).sum()
    total = sum(checkpoint(part, hs[i:i + chunk], ys[i:i + chunk], ws[i:i + chunk], use_reentrant=False)
                for i in range(0, len(ys), chunk))
    return total, ws.sum()


# ---------------------------------------------------------------- trainer
def think_weight(w_think: float | dict[str, float], row: dict) -> float:
    """One weight for every row, or one per Dataset C part (user, R5 checkpoint B: by teacher). A row whose part has
    no weight raises: a silent default would change the loss mix."""
    return w_think[row["part"]] if isinstance(w_think, dict) else w_think


def step_weights(rows: list[dict], w_think: float | dict[str, float]) -> list[list[float]]:
    """Each row's per-token loss weights (0 unsupervised, the part's think weight inside think spans, else 1)."""
    return [data.token_weights(r["labels"], r.get("think_spans") or [], think_weight(w_think, r)) for r in rows]


def micro_batches(rows: list[dict], ws: list[list[float]], max_tokens: int, pad: int, device):
    """One step's rows cut into token-budget micro-batches, each padded to its longest row: (input_ids, attention_mask,
    labels, weights) tensors, pads with label -100 and weight 0. Shared with E13's preflight (scripts/m7/ops/e13.py)."""
    import torch
    for b in data.token_batches([len(r["input_ids"]) for r in rows], max_tokens):
        n = max(len(rows[i]["input_ids"]) for i in b)
        t = lambda xs, fill, dt=torch.long: torch.tensor([x + [fill] * (n - len(x)) for x in xs], dtype=dt,  # noqa: E731
                                                          device=device)
        yield (t([rows[i]["input_ids"] for i in b], pad), t([[1] * len(rows[i]["input_ids"]) for i in b], 0),
               t([rows[i]["labels"] for i in b], -100), t([ws[i] for i in b], 0.0, torch.float32))


def build_trainer(model, tokenizer, train_ds: list[dict], eval_ds: dict, cfg: settings.FinetuneCfg, out: Path,
                  w_think: float | dict[str, float] = 1.0):
    """A transformers Trainer over prepared rows ({input_ids, labels, think_spans?}) that keeps file order. One Trainer
    batch is one optimizer step (cfg.batch_size rows); training_step cuts it into token-budget micro-batches and
    divides every weighted loss by the whole step's weight, so a row counts the same however the step is cut."""
    import torch
    from torch.utils.data import SequentialSampler
    from transformers import Trainer, TrainingArguments

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    backbone, lm_head = find_backbone(model), model.get_output_embeddings()

    class SequentialTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

        def _step_loss(self, rows: list[dict], backward: bool):
            ws = step_weights(rows, w_think)
            total = sum(sum(w[1:]) for w in ws)   # position 0 never has a target
            if not total:
                return torch.zeros((), device=self.args.device)
            done = torch.zeros((), device=self.args.device)
            for ids, mask, labels, weights in micro_batches(rows, ws, cfg.max_batch_tokens, pad, self.args.device):
                with self.compute_loss_context_manager():
                    ls, _ = weighted_loss_sum(backbone, lm_head, ids, mask, labels, weights)
                loss = ls / total
                if backward:
                    self.accelerator.backward(loss)
                done += loss.detach()
            return done

        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            return self._step_loss(inputs["rows"], backward=True)

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            with torch.no_grad():
                return self._step_loss(inputs["rows"], backward=False), None, None

    def collate(rows):   # unpadded; padding happens per micro-batch inside the step
        return {"rows": rows}

    args = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum, learning_rate=cfg.lr, warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr_rate": cfg.min_lr_rate},
        optim=cfg.optim, weight_decay=cfg.weight_decay, num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        eval_strategy="steps", eval_steps=cfg.eval_save_steps, save_strategy="steps", save_steps=cfg.eval_save_steps,
        logging_steps=cfg.logging_steps, save_total_limit=None, seed=cfg.seed, report_to="none",
        logging_nan_inf_filter=False,   # the default hides a NaN loss from the logs, so StopCallback would never see it
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(), remove_unused_columns=False)
    callbacks = _callbacks(train_ds, cfg, out)
    trainer = SequentialTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                                data_collator=collate, callbacks=callbacks)
    trainer.stop_callback = callbacks[0]
    return trainer


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def overrides(a: argparse.Namespace) -> dict:
    """The config keys the command line sets (None = the yaml's value)."""
    over = {"epochs": a.epochs, "lr": a.lr, "warmup_steps": a.warmup, "rendering": a.rendering, "max_steps": a.max_steps,
            "eval_save_steps": a.save_steps,
            "gradient_checkpointing": {"off": False}.get(a.grad_ckpt, a.grad_ckpt),
            "target_modules": ["gate_proj", "up_proj", "down_proj"] if a.targets == "mlp" else None,
            "lora_r": a.rank, "lora_alpha": a.alpha, "rclone_remote": "" if a.no_drive else None,
            "keep_adapters": True if a.keep_adapters else None, "stop_at": a.stop_at,
            "max_batch_tokens": a.max_batch_tokens, "max_len": a.max_len, "logging_steps": a.logging_steps}
    return {k: v for k, v in over.items() if v is not None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--rendering", choices=["all_on", "split"])
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--save-steps", type=int, help="eval + checkpoint every N steps (default eval_save_steps)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--grad-ckpt", choices=["off", "unsloth"], help="gradient checkpointing (2b memory probe: GRAD_CKPT)")
    ap.add_argument("--rank", type=int, help="LoRA rank (default: the yaml's lora_r)")
    ap.add_argument("--alpha", type=int, help="LoRA alpha (default: the yaml's lora_alpha)")
    ap.add_argument("--no-drive", action="store_true", help="no background checkpoint copy to Drive (plan 30)")
    ap.add_argument("--keep-adapters", action="store_true", help="keep every checkpoint's adapter in adapters/step-N/")
    ap.add_argument("--stop-at", type=int, help="end at this step, keeping its checkpoint for --resume (plan 46)")
    ap.add_argument("--targets", choices=["mlp"], help="LoRA on the MLP projections only (plan 29); default: the yaml's list")
    # E13 (plan 48): the memory ladder's micro-batch budget and the pre-approved 24,576 fallback; per-step loss lines
    ap.add_argument("--max-batch-tokens", type=int, help="padded tokens per micro-batch (E13 decides)")
    ap.add_argument("--max-len", type=int, help="longest row prepare() accepts (E13's OOM fallback: 24576)")
    ap.add_argument("--logging-steps", type=int, help="a loss line every N steps (E13's conv1d A/B: 1)")
    a = ap.parse_args(argv)
    cfg = settings.load("finetune").model_copy(update=overrides(a))
    out = a.out or PROJECT_ROOT / "runs" / "finetune" / a.run
    out.mkdir(parents=True, exist_ok=True)
    now, saved = setup(a.data, cfg), out / "run_config.json"
    if a.resume:
        if not saved.exists():
            raise SystemExit(f"--resume: {saved} is missing, so the run's setup can't be checked")
        if diff := setup_diff(json.loads(saved.read_text())["setup"], now):
            raise SystemExit(f"--resume: {out} was trained with different {', '.join(diff)}; "
                             f"use the run's own settings or a new --run")
    else:
        _write_json(saved, {"argv": vars(a), "setup": now})

    model, tokenizer = load_model(cfg)
    stats = {}
    for name, src in (("train", a.data), ("val", PROJECT_ROOT / cfg.val_data)):
        stats[name] = data.prepare(src, out / f"{name}.prepared.jsonl", tokenizer, cfg.rendering, cfg.max_len,
                                   w_floor=cfg.w_think_floor)
    print(json.dumps(stats))
    train = _rows(out / "train.prepared.jsonl")
    if cfg.window_sort:
        train = [train[i] for i in data.window_sort([len(r["input_ids"]) for r in train])]
    val = _rows(out / "val.prepared.jsonl")
    parts = sorted({r["part"] for r in val if r.get("part")})
    eval_ds = {"all": val, **({p: [r for r in val if r.get("part") == p] for p in parts} if parts else
                              {"l12": [r for r in val if r["tier"] in L12], "l34": [r for r in val if r["tier"] not in L12]})}
    w_think = cfg.w_think if cfg.w_think is not None else stats["train"]["w_think"]   # config = the user's choice
    for r in train + val:
        think_weight(w_think, r)   # every part has a weight before the box spends an hour
    trainer = build_trainer(model, tokenizer, train, eval_ds, cfg, out, w_think=w_think)
    ckpt = resume_from(out, a.resume)
    if not ckpt:   # a fresh start: the dead attempt's metric lines would read as this run's
        (out / "train_metrics.jsonl").unlink(missing_ok=True)
    trainer.train(resume_from_checkpoint=ckpt)
    st = trainer.state
    if not trainer.stop_callback.reason and stop_at_reached(st.global_step, cfg.stop_at) and st.global_step < st.max_steps:
        print(f"stopped at step {st.global_step} of {st.max_steps} (--stop-at); resume with --resume")
        return   # no final/, no slim(): the checkpoint must survive for the resume
    finish(out, trainer.stop_callback.reason, trainer.save_model)


if __name__ == "__main__":
    main()

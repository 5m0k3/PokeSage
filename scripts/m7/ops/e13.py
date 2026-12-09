"""E13 (plan 46 I1/I2 §6, plan 48 Task 7): R8's memory, speed and serving checks, run before any real training.

  "$TRAIN_PY" e13.py preflight   one collated step of real rows through the trainer's own code (torch on the CPU, no
                                  model): pad weight 0, `</think>` weight 1.0, think weights by part, the step's loss
                                  normalisation, lm_head sees exactly the supervised positions
  python3 e13.py ladder          max_batch_tokens = the largest of 65,536 / 49,152 / 32,768 that trains both the step
                                  holding the longest row and the step with the densest micro-batch. An OOM at 32,768 ->
                                  max_len 24,576 (pre-approved, F16), the longer rows left out of TRAIN_DATA (alert)
  python3 e13.py conv1d          the first 6 real steps without (run "ab", the A/B adapter) and with the causal-conv1d
                                  kernel (I1: keep it at >= 1.15x tok/s, step-1 loss within 5e-3, mean within 1e-2)
  python3 e13.py verdict         -> out/decisions/e13.json; SERVE_MODE=lora from Phase 2's measurement (plan 50: not re-run)
  python3 e13.py ids PREPARED    (Mac, once per train.jsonl) the steps above, from train.py's prepared rows

Plain python3 except preflight; every training run goes through `$TRAIN_PY -m pokesage.finetune.train`. Each part
writes out/e13/<part>.json and is skipped when that exists, so a rerun of the step goes on where it stopped."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("M7_ROOT", Path(__file__).resolve().parents[3]))
OUT = Path(os.environ.get("M7_OUT", ROOT / "out"))
E13 = OUT / "e13"
TRAIN = ROOT / "data/synth/c/final/train.jsonl"
IDS = ROOT / "data/synth/c/final/e13_ids.json"
BUDGETS = (65536, 49152, 32768)
FALLBACK_LEN = 24576
BATCH = 32   # rows per optimizer step (configs/finetune.yaml batch_size)
TRAIN_TOKENS = 71e6   # R8: 2 arms to 195 + the winner to 390 (plan 46 §4), for the re-estimated hours


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids_from_prepared(prepared: Path, batch: int = BATCH) -> dict:
    """The steps the ladder trains, from train.py's prepared rows (file order = training order: window_sort is off for
    Dataset C). Densest = most supervised positions in one micro-batch, as token_batches cuts the step."""
    sys.path.insert(0, str(ROOT))
    from pokesage.finetune.data import token_batches
    lens, sup, rid = [], [], []
    for line in open(prepared):
        r = json.loads(line)
        lens.append(len(r["input_ids"]))
        sup.append(sum(x != -100 for x in r["labels"][1:]))
        rid.append(r["id"])
    dense = {}
    for b in BUDGETS:
        best = (-1, 0)
        for s in range(0, len(lens), batch):
            L, S = lens[s:s + batch], sup[s:s + batch]
            best = max(best, *((sum(S[i] for i in mb), s // batch) for mb in token_batches(L, b)))
        dense[str(b)] = {"step": best[1], "positions": best[0]}
    longest = max(range(len(lens)), key=lens.__getitem__)
    return {"rows": len(lens), "batch": batch, "longest_step": longest // batch, "longest_tokens": lens[longest],
            "densest": dense, "over_fallback": [i for i, n in zip(rid, lens) if n > FALLBACK_LEN]}


def step_file(name: str, steps: list[int], drop: set[str] = frozenset()) -> Path:
    """out/e13/<name>.jsonl: the rows of these 32-row steps of train.jsonl, in order, without `drop`."""
    want = {s * BATCH + k for s in steps for k in range(BATCH)}
    E13.mkdir(parents=True, exist_ok=True)
    out = E13 / f"{name}.jsonl"
    with open(TRAIN) as f, open(out, "w") as w:
        for i, line in enumerate(f):
            if i in want and json.loads(line)["id"] not in drop:
                w.write(line)
    return out


def train(run: str, data: Path, *extra: str, pythonpath: str | None = None) -> tuple[int, str]:
    """One train.py run under runs/finetune/<run> (fresh: an earlier attempt's folder is replaced); (rc, log tail)."""
    d = ROOT / "runs/finetune" / run
    if d.exists():
        subprocess.run(["rm", "-rf", str(d)], check=True)
    env = {**os.environ}
    if pythonpath:
        env["PYTHONPATH"] = pythonpath + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log = OUT / "logs" / f"e13_{run}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("TRAIN_PY", str(ROOT / ".venv-train/bin/python"))
    with open(log, "w") as f:
        rc = subprocess.run([py, "-m", "pokesage.finetune.train", "--run", run, "--data", str(data), "--no-drive", *extra],
                            cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, log.read_text(errors="replace")[-3000:]


def done(part: str) -> dict | None:
    p = E13 / f"{part}.json"
    return json.loads(p.read_text()) if p.exists() else None


def save(part: str, d: dict) -> dict:
    E13.mkdir(parents=True, exist_ok=True)
    (E13 / f"{part}.json").write_text(json.dumps(d, indent=1))
    print(f"E13 {part}: {json.dumps(d)}")
    return d


def load_ids() -> dict:
    ids = json.loads(IDS.read_text())
    if ids["train_sha256"] != sha256(TRAIN):
        raise SystemExit(f"{IDS.name} was made from another train.jsonl: rerun `e13.py ids` on the Mac")
    return ids


def ladder() -> dict:
    if (r := done("ladder")):
        return r
    ids, res = load_ids(), {}
    for b in BUDGETS:
        f = step_file(f"ladder{b}", [ids["longest_step"], ids["densest"][str(b)]["step"]])
        rc, log = train(f"e13-ladder{b}", f, "--max-steps", "2", "--max-batch-tokens", str(b))
        if rc and "out of memory" not in log.lower():
            raise SystemExit(f"E13 ladder {b}: train.py failed without an OOM (rc {rc}):\n{log}")
        res[b] = "oom" if rc else "ok"
        subprocess.run(["rm", "-rf", str(ROOT / f"runs/finetune/e13-ladder{b}")])   # only pass/fail mattered
        if not rc:
            return save("ladder", {"budgets": res, "settings": {"MAX_BATCH_TOKENS": b}})
    # OOM even at 32,768: max_len 24,576 (pre-approved), the rows over it left out of training
    drop = set(ids["over_fallback"])
    f = step_file("ladder24k", [ids["longest_step"], ids["densest"]["32768"]["step"]], drop)
    rc, log = train("e13-ladder24k", f, "--max-steps", "2", "--max-batch-tokens", "32768", "--max-len", str(FALLBACK_LEN))
    res["32768/24576"] = "oom" if rc else "ok"
    subprocess.run(["rm", "-rf", str(ROOT / "runs/finetune/e13-ladder24k")])
    if rc:
        return save("ladder", {"budgets": res, "wait": True,
                               "alert": "E13: OOM at 32,768 even with max_len 24,576: needs you (roadmap F16)"})
    data = E13 / "train_24k.jsonl"
    with open(TRAIN) as src, open(data, "w") as w:
        w.writelines(line for line in src if json.loads(line)["id"] not in drop)
    # shortcut: the run keeps the 390-step schedule, so the last few rows of the shorter file train twice; upgrade
    # (a recomputed schedule) if many rows are dropped
    return save("ladder", {"budgets": res, "dropped_rows": len(drop),
                           "settings": {"MAX_BATCH_TOKENS": 32768, "MAX_LEN": FALLBACK_LEN,
                                        "TRAIN_DATA": str(data.relative_to(ROOT))},
                           "alert": f"E13: OOM at 32,768: max_len {FALLBACK_LEN} (pre-approved), {len(drop)} rows left out"})


def metrics(run: str) -> list[dict]:
    p = ROOT / "runs/finetune" / run / "train_metrics.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def i1(off: list[dict], on: list[dict]) -> dict:
    """I1: keep the kernel at >= 1.15x tok/s with step-1 loss within 5e-3 and the mean loss within 1e-2 (relative),
    no NaN/inf. tok/s = median over steps 2+ (step 1 compiles)."""
    loss = lambda ms: {m["step"]: m["loss"] for m in ms if "loss" in m}   # noqa: E731
    tps = lambda ms: statistics.median([m["tokens_per_s"] for m in ms if m.get("tokens_per_s") and m["step"] > 1] or [0])  # noqa: E731
    a, b = loss(off), loss(on)
    bad = [v for v in [*a.values(), *b.values()] if not math.isfinite(v)]
    steps = sorted(set(a) & set(b))
    if bad or 1 not in steps:
        return {"keep": False, "why": "NaN/inf loss" if bad else "no step-1 loss in both runs", "steps": steps}
    rel = lambda x, y: abs(x - y) / abs(y) if y else float("inf")   # noqa: E731
    r = {"tps_off": tps(off), "tps_on": tps(on), "step1_rel": rel(b[1], a[1]),
         "mean_rel": rel(statistics.mean(b[s] for s in steps), statistics.mean(a[s] for s in steps))}
    r["speedup"] = r["tps_on"] / r["tps_off"] if r["tps_off"] else 0
    r["keep"] = r["speedup"] >= 1.15 and r["step1_rel"] <= 5e-3 and r["mean_rel"] <= 1e-2
    return r


def conv1d() -> dict:
    if (r := done("conv1d")):
        return r
    lad = done("ladder") or ladder()
    s = lad.get("settings", {})
    f = step_file("first6", list(range(6)), set(load_ids()["over_fallback"]) if "MAX_LEN" in s else set())
    extra = ["--stop-at", "6", "--keep-adapters", "--logging-steps", "1", "--max-batch-tokens", str(s["MAX_BATCH_TOKENS"]),
             *(["--max-len", str(s["MAX_LEN"])] if "MAX_LEN" in s else [])]
    for run, pp in (("ab", None), ("ab-conv1d", str(ROOT / ".venv-train/conv1d"))):
        rc, log = train(run, f, *extra, pythonpath=pp)
        if rc:
            raise SystemExit(f"E13 conv1d A/B: {run} failed (rc {rc}):\n{log}")
    r = i1(metrics("ab"), metrics("ab-conv1d"))
    for opt in ROOT.glob("runs/finetune/ab*/checkpoint-*/optimizer.pt"):   # never resumed: the adapter is what's used
        opt.unlink()
    return save("conv1d", {**r, "settings": {"CONV1D": "on" if r["keep"] else "off"}})


def verdict() -> dict:
    lad, cv = done("ladder") or ladder(), done("conv1d") or conv1d()
    tps = cv["tps_on"] if cv.get("keep") else cv.get("tps_off", 0)
    # plan 50: LoRA vs merged is not re-measured. Phase 2 measured it on an L40S with vLLM 0.34: LoRA 1,342 vs merged
    # 1,447 tok/s = 7% overhead, inside the 15% rule (finetuning_roadmap.md 2b-lora-vs-merged) -> LoRA
    d = {"ladder": lad, "conv1d": cv, "lora_overhead": "reused: Phase 2 measured LoRA at 93% of merged (2b)",
         "est_train_hours": round(TRAIN_TOKENS / tps / 3600, 1) if tps else None,
         "settings": {**lad.get("settings", {}), **cv["settings"], "SERVE_MODE": "lora"}}
    alerts = [a for a in (lad.get("alert"),) if a]
    d["wait"] = d.get("wait") or bool(lad.get("wait"))
    if alerts:
        d["alert"] = "; ".join(alerts)
    out = OUT / "decisions/e13.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    print(f"E13 VERDICT {d['settings']} (LoRA: reused Phase 2), training ~{d['est_train_hours']} h "
          f"(estimate from {tps:.0f} tok/s){' ALERT ' + d['alert'] if alerts else ''}")
    return d


def kernel_ok(module: str | None) -> tuple[bool, str]:
    """Plan 51 (F78): 24 of Qwen3.5's 32 layers are Gated DeltaNet; without flash-linear-attention's kernel they run a
    pure-torch loop (2-6x slower). `module` is where the loaded layer's chunk_gated_delta_rule lives."""
    if module is None:
        return False, "E13 KERNEL FAIL: no layer has chunk_gated_delta_rule (transformers renamed it?): check by hand"
    if not module.startswith("fla"):
        return False, f"E13 KERNEL FAIL: DeltaNet runs the torch fallback ({module}): check fla in the train venv"
    return True, f"E13 KERNEL ok: DeltaNet runs {module}"


def chunk_impl(m) -> str | None:
    """The module of the DeltaNet chunk kernel layer `m` really calls. transformers <= 5.15 keep it as a layer attribute;
    5.16+ (the box's 5.17) call the module-level torch_chunk_gated_delta_rule from forward. Read through forward's own
    globals (Unsloth swaps in a compiled forward), then walk the wrappers' closures: on the box (R8, 2026-12-03) it is
    Unsloth's compile-disable -> dynamo -> transformers' hub fallback (`implementation`) -> Unsloth's fla patch -> fla.
    fla is in the chain only when the fallback chose it; else the outer module is returned (torch fallback = FAIL), and
    a forward that no longer calls it gives None (fail loudly)."""
    fn = getattr(m, "chunk_gated_delta_rule", None) or getattr(type(m).forward, "__globals__", {}).get(
        "torch_chunk_gated_delta_rule")
    if fn is None:
        return None
    seen, todo = set(), [fn]
    while todo and len(seen) < 64:
        f = todo.pop(0)
        if id(f) in seen:
            continue
        seen.add(id(f))
        if str(getattr(f, "__module__", "")).startswith("fla"):
            return f.__module__
        for c in getattr(f, "__closure__", None) or ():
            try:
                v = c.cell_contents
            except ValueError:   # an empty cell
                continue
            if callable(v):
                todo.append(v)
    return getattr(fn, "__module__", None)


def loaded_kernel() -> str | None:
    """Loads the model the way training does (Unsloth patches included) and returns the DeltaNet kernel's module."""
    sys.path.insert(0, str(ROOT))
    from pokesage import settings
    from pokesage.finetune.train import load_model
    model, _ = load_model(settings.load("finetune"))
    layers = (m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule") or type(m).__name__.endswith("GatedDeltaNet"))
    return next((k for m in layers if (k := chunk_impl(m))), None)


def kernel(find=loaded_kernel) -> dict:
    """Record the DeltaNet kernel in out/e13/kernel.json; exit non-zero on the torch fallback (MANUAL on the box)."""
    if (d := done("kernel")) and d["ok"]:   # a failed check runs again after the fix
        return d
    import importlib.util
    module = find()
    ok, msg = kernel_ok(module)
    print(msg)
    d = save("kernel", {"deltanet_kernel": module, "conv1d_importable": importlib.util.find_spec("causal_conv1d") is not None,
                        "ok": ok})
    if not ok:
        raise SystemExit(msg)
    return d


def preflight() -> None:
    """The trainer's step on the densest real step, on the CPU: zero hidden states and a zero lm_head make every token's
    loss ln(V), so the step's loss must come out exactly ln(V) whatever the micro-batch cut and the weights."""
    import torch
    sys.path.insert(0, str(ROOT))
    from pokesage import settings
    from pokesage.finetune import data
    from pokesage.finetune.tokenizer import QwenTokenizer, fetch
    from pokesage.finetune.train import micro_batches, step_weights, weighted_loss_sum
    cfg = settings.load("finetune")
    tok = QwenTokenizer(fetch(cfg.revision))
    src = step_file("preflight", [load_ids()["densest"][str(cfg.max_batch_tokens)]["step"]])
    data.prepare(src, E13 / "preflight.prepared.jsonl", tok, cfg.rendering, cfg.max_len, w_floor=cfg.w_think_floor)
    rows = [json.loads(x) for x in open(E13 / "preflight.prepared.jsonl")]
    ws = step_weights(rows, cfg.w_think)
    end = tok.tok.token_to_id("</think>")
    fail = []
    for r, w in zip(rows, ws):
        want = cfg.w_think[r["part"]]
        if any(w[i] != want for a, b in r["think_spans"] for i in range(a, b)):
            fail.append(f"{r['id']}: a think token's weight is not {want} ({r['part']})")
        if any(w[i] != 1.0 for i, (t, y) in enumerate(zip(r["input_ids"], r["labels"])) if t == end and y != -100):
            fail.append(f"{r['id']}: a supervised </think> has a weight other than 1.0")
    V, seen = 248_320, []
    head = torch.nn.Linear(8, V, bias=False)
    torch.nn.init.zeros_(head.weight)
    head.register_forward_hook(lambda m, i, o: seen.append(i[0].shape[0]))

    class Backbone(torch.nn.Module):
        def forward(self, input_ids, attention_mask, use_cache):
            return type("H", (), {"last_hidden_state": torch.zeros(*input_ids.shape, 8, requires_grad=True)})()
    total = sum(sum(w[1:]) for w in ws)
    loss = 0.0
    for ids, mask, lab, w in micro_batches(rows, ws, cfg.max_batch_tokens, 0, "cpu"):
        if (w[mask == 0] != 0).any() or (lab[mask == 0] != -100).any():
            fail.append("a pad position has a non-zero weight")
        ls, _ = weighted_loss_sum(Backbone(), head, ids, mask, lab, w)
        loss += float(ls) / total
    sup = sum(sum(y != -100 for y in r["labels"][1:]) for r in rows)
    if abs(loss - math.log(V)) > 1e-3:
        fail.append(f"step loss {loss:.5f} != ln(V) {math.log(V):.5f}: the normalisation is off")
    if sum(seen) != sup:
        fail.append(f"lm_head saw {sum(seen)} positions, {sup} are supervised")
    print(f"E13 preflight on {len(rows)} rows ({sup} supervised positions): " + ("PASS" if not fail else "FAIL"))
    for x in fail:
        print("  " + x)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ids":
        r = ids_from_prepared(Path(sys.argv[2])) | {"train_sha256": sha256(TRAIN)}
        IDS.write_text(json.dumps(r, indent=1))
        print({k: v for k, v in r.items() if k != "over_fallback"}, f"{len(r['over_fallback'])} rows over {FALLBACK_LEN}")
    elif cmd in ("kernel", "ladder", "conv1d", "verdict", "preflight"):
        globals()[cmd]()
    else:
        raise SystemExit(__doc__)

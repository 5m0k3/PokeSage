#!/usr/bin/env bash
# Phase 2's manual steps as one command each (plan 26, Pause 1: write them before renting, not on the clock). Each one
# leaves the files its verdict reads; then `python3 scripts/m7/ops/verdicts.py <step>` prints PASS/FAIL and the
# settings.env line. Run from the m7 tmux shell in /workspace/pokesage (needs VLLM_API_KEY).
#   p2steps.sh memory          2b-memory: 20 steps on the 16 longest rows, gradient checkpointing off, GPU memory sampled
#   p2steps.sh resume          2b-resume: smoke-kill run, killed once checkpoint-15 is saved, then --resume
#   p2steps.sh check NAME=PATH serve the adapter, llm.check thinking on and off on it (2b adapter, 2c LR 2e-4, 2e gate)
#   p2steps.sh lora-merged     2b-lora-vs-merged: the same 80 prompts on the LoRA and the merged smoke model
#   p2steps.sh render          2c-render: S0 thinking on, 40 dev rows, on the LR winner and render-split
#   p2steps.sh gate            2e-gate: llm.check on ft-main + 20 NaiveRAG and 20 S2a dev rows on ft-main
set -euo pipefail
M=$(cd "$(dirname "$0")/.." && pwd)
. "$M/env.sh"
cd "$ROOT"
mkdir -p "$LOGS"
step=${1:?usage: p2steps.sh memory|resume|check NAME=PATH|lora-merged|render|gate}

ids() {   # FILE N_EACH STRATA... : seed-0 dev ids, N_EACH per group (tier groups "l12"/"l34", or strata), written once
  [ -s "$1" ] && return 0
  python3 - "$@" <<'EOF'
import json, random, sys
f, n, groups = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
rows = [json.loads(l) for l in open("data/eval/dev.jsonl")]
key = lambda r, g: (r["tier"] in ("L1", "L2")) if g == "l12" else (r["tier"] in ("L3", "L4")) if g == "l34" else \
    r["stratum"] == g if g != "rest" else r["grader"] == "judge" and r["stratum"] not in groups
rnd, out = random.Random(0), []
for g in groups:
    out += rnd.sample(sorted(r["id"] for r in rows if key(r, g) and r["id"] not in out), n if g != "rest" else 2 * n)
open(f, "w").writelines(json.dumps({"id": i}) + "\n" for i in out)
EOF
}

check() {   # NAME=PATH: llm.check on the adapter, both modes (as 1b-serving-check); logs name the runs for verdicts.py
  local name=${1%%=*}
  "$M/serve.sh" lora "$name=$(realpath "${1#*=}")"
  "$SERVE_PY" -m pokesage.llm.check --alias pokesage-agent-vllm --model "$name" --n 20 --thinking \
    2>&1 | tee "$LOGS/p2_check_${name}_on.log"
  "$SERVE_PY" -m pokesage.llm.check --alias pokesage-agent-vllm --model "$name" --n 20 \
    --thinking-on '{"chat_template_kwargs": {"enable_thinking": false}}' --max-tokens 4096 \
    --sampling '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}' \
    2>&1 | tee "$LOGS/p2_check_${name}_off.log"
}

case $step in
  memory)
    "$M/serve.sh" stop
    python3 -c "r=sorted(open('data/synth/final/train.jsonl'), key=len); open('$OUT/longest16.jsonl','w').writelines(r[-16:])"
    rm -rf runs/finetune/memprobe "$OUT/memprobe_gpu.csv"
    # every second: telemetry's 15 s would miss the peak of a ~1 min run
    while :; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits >> "$OUT/memprobe_gpu.csv"; sleep 1; done &
    s=$!
    rc=0
    "$TRAIN_PY" -m pokesage.finetune.train --run memprobe --data "$OUT/longest16.jsonl" --max-steps 20 --warmup 6 \
      --grad-ckpt off > "$LOGS/memprobe.log" 2>&1 || rc=$?
    kill "$s" 2>/dev/null || true
    echo "$rc" > "$OUT/memprobe.rc"   # an OOM is an answer (checkpointing on), not a failed step
    tail -3 "$LOGS/memprobe.log" ;;
  resume)
    "$M/serve.sh" stop
    a=(-m pokesage.finetune.train --run smoke-kill --data data/synth/final/train_6k.jsonl --max-steps 30 --warmup 6
       --save-steps 5 ${GRAD_CKPT:+--grad-ckpt "$GRAD_CKPT"})
    rm -rf runs/finetune/smoke-kill
    "$TRAIN_PY" "${a[@]}" > "$LOGS/smoke_kill.log" 2>&1 & p=$!
    # trainer_state.json is written last: a checkpoint cut mid-write would make the resume fail for the wrong reason
    until [ -f runs/finetune/smoke-kill/checkpoint-15/trainer_state.json ] || ! kill -0 "$p" 2>/dev/null; do sleep 2; done
    kill -INT "$p" 2>/dev/null || true
    wait "$p" || true
    [ -f runs/finetune/smoke-kill/checkpoint-15/trainer_state.json ] || { echo "no checkpoint-15: see $LOGS/smoke_kill.log" >&2; exit 1; }
    "$TRAIN_PY" "${a[@]}" --resume >> "$LOGS/smoke_kill.log" 2>&1 ;;
  check) check "${2:?check NAME=PATH}" ;;
  lora-merged)
    "$M/serve.sh" lora "smoke=$(realpath runs/finetune/smoke/final)"
    python3 "$M/ops/load80.py" lora
    "$M/serve.sh" merged "smoke=$(realpath "$OUT/merged/smoke")"
    python3 "$M/ops/load80.py" merged ;;
  render)
    ids data/eval/p2_render_ids.jsonl 20 l34 l12
    "$M/serve.sh" lora "win=$(realpath "runs/finetune/lr$LR/final")" "split=$(realpath runs/finetune/render-split/final)"
    TAG=lr$LR "$M/bench.sh" render ;;
  gate)
    ids data/eval/p2_gate_ids.jsonl 5 held_out fresh_unseen_doc rest
    check "ft-main=$FT_MAIN"
    TAG=$(basename "$(dirname "$FT_MAIN")") "$M/bench.sh" gate ;;   # main or contract: a re-gate gets its own runs
  *) echo "unknown step $step" >&2; exit 1 ;;
esac

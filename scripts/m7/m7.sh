#!/usr/bin/env bash
# The phase runner (docs/gpu_runbook.md). Runs a phase's steps in order and leaves a marker ($STATE/<phase>/<step>)
# after each, so a crash, a stop/restart or a new host resumes at the first step without one. Each step's start/end
# goes to $OUT/costs.jsonl and the phase state to Drive. A manual step (a decision or a check by hand) stops the
# runner and names its runbook section; once it is done: `m7.sh mark <phase> <step>`, then `m7.sh <phase>` again.
# Fuse: no new step starts once a phase has used 1.5 x its box-time estimate (FUSE_H=<hours> overrides).
#   m7.sh [--dry-run] 1|2|3|4|7|8|9|12 | end-phase   (7-9 = R7-R9, plans 46, 48; 12 = R12, plan 55)   m7.sh mark PHASE STEP
set -euo pipefail
M=$(cd "$(dirname "$0")" && pwd)
. "$M/env.sh"
dry=; [ "${1:-}" = --dry-run ] && { dry=1; shift; }
USD_PER_H=${USD_PER_H:-0.603}
RB=docs/gpu_runbook.md

# NN_name|command. Commands run from the repo root; `manual <section>` stops for a step done by hand.
steps() {
  case $1 in
    1) cat <<'EOF'
01_setup|"$M/setup.sh"
02_box_checks|box_checks full
03_preembed|"$SERVE_PY" -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/test.jsonl data/eval/adversarial.jsonl data/eval/out_of_scope.jsonl data/eval/dev.jsonl
04_template_parity|manual 1b-template-parity
05_serving_check|manual 1b-serving-check
06_embedder_cosine|manual 1b-embedder-cosine
06b_smoke|smoke base-dev
07_sweep_c32|bash "$M/ops/sweep_steady.sh" 32
08_sweep_c48|bash "$M/ops/sweep_steady.sh" 48
09_sweep_c64|bash "$M/ops/sweep_steady.sh" 64
10_embedder_latency|manual 1b-embedder-latency
11_pick_c|manual 1b-concurrency
12_prefix_cache_on|bash "$M/ops/sweep_steady.sh" "$C" prefix
13_pick_prefix_cache|manual 1b-prefix-cache
14_presence|"$M/serve.sh" base && presence
15_pick_presence|manual 1b-presence
16_pilot|"$M/serve.sh" base && snap pilot.start && "$M/bench.sh" pilot && snap pilot.end
17_trace_and_eta|manual 1b-trace-eta
18_base_dev|bench base-dev
19_end_phase|end_phase
EOF
    ;;
    2) cat <<'EOF'
01_box_checks|box_checks
02_train_venv|[ -f .venv-train/READY ] || "$M/setup.sh" train-venv
03_memory_probe|manual 2b-memory
04_smoke_train|train smoke data/synth/final/train_6k.jsonl --max-steps 30 --warmup 6
05_resume_check|manual 2b-resume
06_adapter_check|manual 2b-adapter-applied
07_merge_smoke|"$TRAIN_PY" -m pokesage.finetune.merge runs/finetune/smoke/final out/merged/smoke
08_lora_vs_merged|manual 2b-lora-vs-merged
09_lr_5e-5|train lr5e-5 data/synth/final/train_6k.jsonl --lr 5e-5 --warmup 6
10_lr_1e-4|train lr1e-4 data/synth/final/train_6k.jsonl --lr 1e-4 --warmup 6
11_lr_2e-4|train lr2e-4 data/synth/final/train_6k.jsonl --lr 2e-4 --warmup 6
12_pick_lr|manual 2c-lr
13_render_split|train render-split data/synth/final/train_6k.jsonl --rendering split --lr "$LR" --warmup 6
14_pick_rendering|manual 2c-render
15_train_main|train main data/synth/final/train.jsonl --lr "$LR" --rendering "$RENDERING"
16_gate|manual 2e-gate
17_merge_main|merge_if_merged main "$FT_MAIN"
17b_smoke|smoke ft-dev
18_ft_dev|bench ft-dev
19_end_phase|end_phase
EOF
    ;;
    3) cat <<'EOF'
01_box_checks|box_checks
02_health|manual 3-health
02b_smoke|smoke test-on
03_test_on|bench test-on
04_end_phase|end_phase
EOF
    ;;
    4) cat <<'EOF'
01_box_checks|box_checks
01b_smoke|smoke test-off
02_test_off|bench test-off
03_train_shuf|train shuf data/synth/final/train_shuffled.jsonl --lr "$LR" --rendering "$RENDERING"
04_merge_shuf|merge_if_merged shuf "$FT_SHUF"
05_shuf_dev|bench shuf-dev
06_end_phase|end_phase
EOF
    ;;
    # R7, base benchmark (plan 46 §6): serving only. E12 needs the base model served; the base-v3 runs are graded on the
    # Mac (GRADE_LANE=mac, mac_grade.sh), so the box holds no judge key
    7) cat <<'EOF'
01_setup|"$M/setup.sh"
02_box_checks|box_checks full
03_preembed|"$SERVE_PY" -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/v3/dev.jsonl data/synth/c/final/probe.jsonl
04_tokenize_parity|"$M/serve.sh" base && "$SERVE_PY" scripts/m7/ops/tokenize_parity.py --tokenizer "${E12_TOKENIZER:-hf}"
05_smoke|smoke base-v3
06_base_v3|bench base-v3
07_end_phase|end_phase
EOF
    ;;
    # R8, fine-tune and select (plan 46 §6, plan 48). Decisions that need judge grades wait for the Mac (decide); the
    # tripwire, E13 and E27 are decided here from traces and measurements. Adapters are served as ft-<arm><step>
    8) cat <<'EOF'
01_setup|"$M/setup.sh" && "$M/setup.sh" train-venv
02_prep|prep_step
05_e13|"$TRAIN_PY" "$M/ops/e13.py" kernel && python3 "$M/ops/e13.py" ladder && python3 "$M/ops/e13.py" conv1d && python3 "$M/ops/e13.py" verdict && apply e13
06_arms_65|arm_train all 65 && arm_train mlp 65
07_tripwire|tripwire_step
08_arms_195|arms_195
10_efork|efork_step
11_winner_390|arm_train "$WINNER" 390
12a_e15_scan1|e15_scan1
12b_e15_scan|e15_scan
13_s2_sanity|rbench s2-sanity $FINALISTS && decide sanity sanity s2-sanity $(pairs $FINALISTS)
14_merge|[ "$SERVE_MODE" != merged ] || for c in $CANDIDATES; do merge_to "$c" || exit 1; done
15_dev_w1|rdev v3-dev-w1 $CANDIDATES
16_futility|decide futility futility v3-dev-w1 $(pairs $CANDIDATES)
17_dev_w2|rdev v3-dev-w2 $SURVIVORS
18_end_phase|end_phase
EOF
    ;;
    # R9, test once (your go): `PICK=ft-<arm><step> m7.sh 9` on a fresh host; the Mac grades and runs the pass rule once
    9) cat <<'EOF'
01_setup|"$M/setup.sh"
02_box_checks|box_checks full
03_preembed|"$SERVE_PY" -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/v3/test.jsonl
04_pick|pick_step
05_smoke|smoke v3-test
06_v3_test|bench v3-test
07_end_phase|end_phase
EOF
    ;;
    # R12, inference experiments (plan 55): grouped by the model loaded; `soft NAME FN` arms record a skip and go on
    12) cat <<'EOF'
01_setup|"$M/setup.sh" && "$M/setup.sh" train-venv && r12_prep
02_box_checks|box_checks full
03_preembed|"$SERVE_PY" -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/v3/dev.jsonl
04_smoke|"$M/serve.sh" base && smoke r12-smoke
05_base_speed|r12_base_speed
06_base_c1|"$M/serve.sh" base && MODELS=base c1 r12-c1
07_base_conc|"$M/serve.sh" base && MODELS=base conc
08_cap_pre|"$M/serve.sh" base && "$M/bench.sh" r12-cap-pre && verdict cap
09_cap|soft r12-cap r12_cap
10_lora_speed|r12_lora && speed lora --model ft-all325a16 --burst48 "$BURST_S"
11_lora_c1|r12_lora && MODELS=ft-all325a16 c1 r12-c1 && MODELS=ft-all325a16 "$M/bench.sh" r12-parity
12_lora_conc|r12_lora && MODELS=ft-all325a16 conc
13_gate5_run|r12_lora && "$M/bench.sh" r12-gate5 && want gate5 gate5 r12-gate5 p2mlp=ft-p2mlp16
14_merge|"$M/serve.sh" stop && merge_to ft-all325a16
15_awq_ties|r12_off
16_merged|r12_merged && MODELS=ft-merged "$M/bench.sh" r12-parity && verdict parity && speed merged --burst48 "$BURST_S" && MODELS=ft-merged "$M/bench.sh" r12-q
17_nodes|r12_merged && MODELS=ft-merged "$M/bench.sh" r12-nodes
18_mtp|soft r12-mtp r12_mtp
19_fp8|soft fp8 r12_fp8
20_awq|soft awq r12_awq_runs
21_gate5|decide gate5 gate5 r12-gate5 p2mlp=ft-p2mlp16
22_ties|soft r12-ties r12_ties_runs
23_end_phase|end_phase
EOF
    ;;
    # R13, the FP8+MTP serving stack and the full matrix for the three-way comparison (plan 57). 05 picks the stack
    # (STACK_MODE); 07 asks the Mac for the FP8-vs-BF16 report without waiting; the user picks BEST (10 applies it)
    13) cat <<'EOF'
01_setup|"$M/setup.sh" && "$M/setup.sh" train-venv && r13_prep
02_box_checks|box_checks full
03_preembed|"$SERVE_PY" -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/v3/dev.jsonl
04_merge|merge_to ft-all325a16
05_stack|r13_stack
06_c1|r13_serve && MODELS=ft-$STACK_MODE c1 r13-c1
07_on3|r13_serve && MODELS=ft-$STACK_MODE "$M/bench.sh" r13-on3 && want best13 best13 r13-on3 stack=ft-$STACK_MODE
08_rpc|r13_serve && MODELS=ft-$STACK_MODE "$M/bench.sh" r13-rpc
09_rest|r13_serve && MODELS=ft-$STACK_MODE "$M/bench.sh" r13-rest
10_best|decide best13 best13 r13-on3 stack=ft-$STACK_MODE
11_bf16|r13_bf16
12_end_phase|end_phase
EOF
    ;;
    *) echo "unknown phase $1 (1-4, 7-9, 12, 13)" >&2; return 1 ;;
  esac
}

run() { if [ -n "$dry" ]; then echo "+ $*"; else "$@"; fi; }

box_checks() {   # GPU, then (full) the serve venv's imports and the retrieval index; versions → $OUT/env.txt
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader | tee -a "$OUT/env.txt"
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader | grep -qx 8.9 || { echo "GPU is not compute capability 8.9 (L40S)" >&2; return 1; }
  [ "${1:-}" = full ] || return 0
  # Only what the box alone can answer. The test suite runs in the pre-rent gate (Mac + Colab Linux) on the same sha; on
  # the box it re-proved Python logic and, with env.sh's PID-1 import, a test destroyed the instance (R8, 2026-12-02)
  "$SERVE_PY" -c 'import torch, vllm, flashinfer; assert torch.cuda.is_available(), "no CUDA in the serve venv"'
  "$SERVE_PY" -m pokesage.retrieval.bench index --config configs/retrieval_qwen.yaml
}


snap() { curl -s -m 5 "$VLLM_URL/metrics" > "$OUT/metrics_$1" && date +%s >> "$OUT/metrics_$1"; }   # verdicts.py trace-eta

presence() {   # both values at once, half the workers each (0.56 h vs 0.76 h sequential at 800 tok/s, plan 23 task 2)
  local a b rc=0   # C only sizes bench's workers here: the server already runs at the full C
  C=$(( C / 2 )) TAG=p15 "$M/bench.sh" presence & a=$!
  C=$(( C / 2 )) PRESENCE_ON=0 PRESENCE_OFF=0 TAG=p0 "$M/bench.sh" presence & b=$!
  wait "$a" || rc=$?
  wait "$b" || { [ "$rc" -ne 0 ] || rc=$?; }
  return "$rc"
}

bench() {   # serves what matrix $1 needs, then runs matrix ${2:-$1}. Merged mode serves one model at a time (roadmap Phase 3)
  local m=$1 run=${2:-$1} name=ft-main path=$FT_MAIN
  [ "$m" = shuf-dev ] && { name=ft-shuf; path=$FT_SHUF; }
  case $m in
    pilot|base-dev|base-v3) "$M/serve.sh" base && "$M/bench.sh" "$run"; return ;;
    r8) rbench "$run" $MODELS; return ;;   # R8's smoke: every R8 matrix on MODELS' adapters
    r13-*) "$M/bench.sh" "$run"; return ;;   # R13: the caller (r13_serve) already serves the stack
    v3-test)   # R9: base and the pick; merged mode serves them one at a time
      if [ "$SERVE_MODE" = merged ]; then
        { "$M/serve.sh" base && MODELS=$PICK ONLY_MODEL=base "$M/bench.sh" "$run"; } || return 1
        rdev "$run" "$PICK"; return
      fi
      rbench "$run" "$PICK"; return ;;
  esac
  if [ "$SERVE_MODE" = merged ]; then
    # `|| return 1`: errexit ignores a failed `a && b` that isn't the last command, so the base half would be skipped
    case $m in test-*) { "$M/serve.sh" base && ONLY_MODEL=base "$M/bench.sh" "$run"; } || return 1 ;; esac
    [ -d "out/merged/${name#ft-}" ] || merge_if_merged "${name#ft-}" "$path" || return 1   # a fresh host has no merged copy
    "$M/serve.sh" merged "$name=out/merged/${name#ft-}" && ONLY_MODEL=$name "$M/bench.sh" "$run"
  else
    "$M/serve.sh" lora "$name=$(realpath "$path")" && "$M/bench.sh" "$run"
  fi
}

# MATRIX: 2 questions of each of its rows on what it will be served, while the GPU clock is sampled; fails (rc 5) on a
# throttled host (2026-11-22: Korea ran at ~48% clock under thermal slowdown, found 2 h 15 min in). New hosts redo it.
smoke() {
  local rc=0 s
  export SMOKE_OF=$1 MAX_ERR_SHARE=0.5   # 0.5: a run fails when both of its 2 rows errored (a broken request shape)
  rm -f "$OUT/smoke_gpu.csv"
  while :; do nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown \
    --format=csv,noheader,nounits >> "$OUT/smoke_gpu.csv" 2>/dev/null; sleep "${GPU_SAMPLE_S:-10}"; done &
  s=$!
  bench "$1" smoke || rc=$?
  kill "$s" 2>/dev/null || true
  [ "$rc" -eq 0 ] || return "$rc"
  if awk -F', *' '($3 ~ /^Active/ || $4 ~ /^Active/) && $1 < 0.7 * $2 { n++ } END { exit !(n >= 3) }' "$OUT/smoke_gpu.csv"; then
    echo "GPU throttled during the smoke: thermal slowdown with the SM clock < 70% of max on >= 3 samples ($OUT/smoke_gpu.csv)." \
         "Rent another host (docs/finetuning_roadmap.md §5)" >&2
    return 5
  fi
}

train() {   # RUN DATA ARGS...: frees the GPU, then trains; a rerun of the step resumes from the last checkpoint
  local run=$1 data=$2; shift 2
  if [ -d "runs/finetune/$run/final" ]; then   # the run finished but its marker was lost: don't retrain the tail
    echo "runs/finetune/$run/final exists: training $run is done"; return 0
  fi
  # --stop-at N already reached (its adapter kept): a rerun would resume and train one step past N (R8 snapshots)
  if [[ " $* " =~ " --stop-at "([0-9]+)" " ]] && [ -d "runs/finetune/$run/adapters/step-${BASH_REMATCH[1]}" ]; then
    echo "runs/finetune/$run reached step ${BASH_REMATCH[1]}"; return 0
  fi
  "$M/serve.sh" stop
  [ -f "runs/finetune/$run/run_config.json" ] && set -- "$@" --resume
  local pp=${PYTHONPATH:-}
  [ "$CONV1D" != on ] || pp=$ROOT/.venv-train/conv1d${pp:+:$pp}   # plan 46 I1: the kernel only when E13 kept it
  PYTHONPATH=$pp "$TRAIN_PY" -m pokesage.finetune.train --run "$run" --data "$data" "$@" ${GRAD_CKPT:+--grad-ckpt "$GRAD_CKPT"}   # 2b-memory's decision
}

merge_if_merged() { [ "$SERVE_MODE" = merged ] || return 0; "$TRAIN_PY" -m pokesage.finetune.merge "$2" "out/merged/$1"; }

# ---------------------------------------------------------------- R12 (plan 55): inference experiments
soft() {   # NAME FN...: an optional R12 arm. A failure is recorded in out/r12_skipped.txt (r12.py leaves that arm out)
  local n=$1 rc=0; shift   # and the phase goes on; a policy stop never counts as a skip
  "$@" || rc=$?
  [ "$rc" -eq 0 ] && return 0
  policy_stop && return 2
  echo "$(date -u +%FT%TZ) $n rc=$rc" >> "$OUT/r12_skipped.txt"
  echo "SOFT SKIP $n (rc $rc): recorded in $OUT/r12_skipped.txt; the phase goes on" >&2
}
verdict() {   # NAME: ops/verdicts.py NAME; its SET lines -> settings.env (a FAIL stops the step)
  python3 "$M/ops/verdicts.py" "$1" | tee -a "$LOGS/verdicts.log" | sed -n 's/^SET //p' >> "$STATE/settings.env" && load_settings
}
speed() { python3 "$M/ops/speedbench.py" "$@" --out "$OUT/speed"; }   # LABEL [args]: measured one-request speeds
c1() { C=1 WORKERS=1 BENCH_PAR=1 "$M/bench.sh" "$@"; }   # one question at a time: the clock is one user's wait
conc() {   # the concurrency curve: 60 S2a questions with c questions in flight (MODELS from the caller)
  local c; for c in ${CONC_LEVELS:-4 16 48}; do C=$c WORKERS=$c TAG=c$c "$M/bench.sh" r12-conc || return 1; done
}
P2MLP=runs/finetune/p2-mlp16   # Phase 2's MLP half at α 16 = Phase 2's ft-mlp16 (rebuilt from main/final)
r12_prep() {   # after setup's Drive restore: R8's adapter and Phase 2's main/final are on disk; build the MLP half
  local p2=runs/finetune/main/final
  [ -d "$(adapter ft-all325a16)" ] || { echo "$(adapter ft-all325a16) missing: Drive's phase/runs did not restore it" >&2; return 1; }
  [ -d "$p2" ] || { echo "$p2 missing: Drive's phase/runs did not restore it" >&2; return 1; }
  if [ ! -d "$P2MLP" ]; then
    "$SERVE_PY" -m pokesage.finetune.adapter_ops strip "$p2" "$P2MLP.tmp" &&
      "$SERVE_PY" -m pokesage.finetune.adapter_ops alpha "$P2MLP.tmp" "$P2MLP" 16 && rm -rf "$P2MLP.tmp" || return 1
  fi
  bg quant-venv "$M/setup.sh" quant-venv   # minutes of downloads beside the box checks (GPU never waits)
}
r12_base_speed() {   # measured speeds on base, then the per-request metrics' own cost: the same burst with the flag off
  "$M/serve.sh" base && speed base --burst48 $(( BURST_S * 3 )) || return 1
  PER_REQ_METRICS=0 "$M/serve.sh" base && speed base-nometrics --burst-only --burst48 $(( BURST_S * 3 ))
}
r12_cap() {
  [ "${CAP:-skip}" != skip ] || { echo "08_cap_pre: the thinking budget was ignored or broke calls: B is skipped" >&2; return 1; }
  "$M/serve.sh" base && "$M/bench.sh" r12-cap
}
r12_lora() { "$M/serve.sh" lora "ft-all325a16=$(cd "$(adapter ft-all325a16)" && pwd)" "ft-p2mlp16=$ROOT/$P2MLP"; }
r12_merged() { "$M/serve.sh" merged "ft-merged=$OUT/merged/ft-all325a16"; }
r12_awq() {   # AWQ W4A16 of the merged model (GPU); waits up to 30 min for the quant venv
  local t=0
  until [ -f .venv-quant/READY ]; do
    [ "$t" -lt "${QUANT_WAIT_S:-1800}" ] || { echo "the quant venv is not ready after $t s ($LOGS/quant-venv.log)" >&2; return 1; }
    sleep 10; t=$((t + 10))
  done
  [ -d "$OUT/merged/ft-awq" ] || .venv-quant/bin/python -m pokesage.finetune.quant "$OUT/merged/ft-all325a16" "$OUT/merged/ft-awq"
}
r12_ties() {   # the three TIES merges on the CPU (built whatever gate5 says: the CPU is free, the GPU is busy with AWQ)
  local kv; for kv in w03=0.3 w05=0.5 w10=1.0; do
    [ -d "runs/finetune/ties-${kv%%=*}" ] ||
      "$TRAIN_PY" -m pokesage.finetune.ties "$(adapter ft-all325a16)" "$P2MLP" "runs/finetune/ties-${kv%%=*}" --w-p2 "${kv#*=}" || return 1
  done
}
r12_off() {   # vLLM stopped: AWQ (GPU) beside the TIES merges (CPU), each an optional arm
  "$M/serve.sh" stop
  soft awq r12_awq & local a=$!
  soft r12-ties r12_ties
  wait "$a"
}
r12_mtp() {   # the model's own MTP head as a 1-token draft: base (speed, acceptance) then the merged finetune
  SPEC=mtp "$M/serve.sh" base && speed base-mtp --burst48 "$BURST_S" || return 1
  SPEC=mtp r12_merged && speed merged-mtp --burst48 "$BURST_S" && MODELS=ft-merged "$M/bench.sh" r12-mtp
}
r12_fp8() { QUANT=fp8 "$M/serve.sh" merged "ft-fp8=$OUT/merged/ft-all325a16" && speed fp8 --burst48 "$BURST_S" && MODELS=ft-fp8 "$M/bench.sh" r12-q; }
r12_awq_runs() {
  [ -d "$OUT/merged/ft-awq" ] || { echo "no AWQ model ($OUT/merged/ft-awq): 15_awq_ties skipped it" >&2; return 1; }
  "$M/serve.sh" merged "ft-awq=$OUT/merged/ft-awq" && speed awq --burst48 "$BURST_S" && MODELS=ft-awq "$M/bench.sh" r12-q
}
r12_ties_runs() {   # only if the Mac's gate5 said so (TIES=on); off is a decision, not a skip
  [ "${TIES:-off}" = on ] || { echo "gate5: TIES=${TIES:-off}, the merge arm does not run"; return 0; }
  local a=() w; for w in w03 w05 w10; do
    [ -d "runs/finetune/ties-$w" ] || { echo "runs/finetune/ties-$w missing (15_awq_ties)" >&2; return 1; }
    a+=("ties-$w=$ROOT/runs/finetune/ties-$w")
  done
  LORA_RANK=64 "$M/serve.sh" lora "${a[@]}" && MODELS="ties-w03 ties-w05 ties-w10" "$M/bench.sh" r12-ties
}

# ---------------------------------------------------------------- R13 (plan 57): the FP8+MTP stack, full matrix
R13_SET_ASIDE="speed telemetry.csv r12_skipped.txt parity.json logs/vllm.log"
r13_prep() {   # R8's adapter is back; R12's per-phase outputs came back with Drive's out/: set them aside once, so R13's
  # tables read R13 only (plan 57; a fresh host mid-R13 finds the marker and moves nothing of R13's)
  [ -d "$(adapter ft-all325a16)" ] || { echo "$(adapter ft-all325a16) missing: Drive's phase/runs did not restore it" >&2; return 1; }
  [ ! -f "$OUT/r12_prev/.done" ] || return 0
  local f; for f in $R13_SET_ASIDE; do
    [ ! -e "$OUT/$f" ] || { mkdir -p "$(dirname "$OUT/r12_prev/$f")" && mv "$OUT/$f" "$OUT/r12_prev/$f"; } || return 1
  done
  : > "$OUT/r12_skipped.txt"   # empty, so the first sync replaces R12's skip list on Drive (copy never deletes)
  touch "$OUT/r12_prev/.done"
}
r13_serve() {   # [STACK]: the merged finetune as fp8mtp / fp8 / bf16mtp, served as ft-<stack> (default: 05's STACK_MODE)
  local m=${1:-${STACK_MODE:?STACK_MODE unset: 05_stack picks it}} q= sp=
  case $m in fp8mtp) q=fp8 sp=mtp ;; fp8only) q=fp8 ;; bf16mtp) sp=mtp ;; *) echo "unknown stack $m" >&2; return 1 ;; esac
  QUANT=$q SPEC=$sp "$M/serve.sh" merged "ft-$m=$OUT/merged/ft-all325a16"
}
r13_stack() {   # FP8+MTP if its drafter pays (verdicts.py accept: >= 25% accepted), else plain FP8 (fp8only: its own name,
  # so its speed file and runs never meet R12's fp8 ones), recorded as a soft skip
  local rc=0
  { r13_serve fp8mtp && MODELS=ft-fp8mtp smoke r13-c1 && speed fp8mtp --model ft-fp8mtp --burst48 "$BURST_S" && verdict accept; } || rc=$?
  [ "$rc" -ne 5 ] || return 5   # a throttled GPU: rent another host, no fallback
  policy_stop && return 2
  [ "$rc" -eq 0 ] && [ "${STACK_MODE:-}" = fp8mtp ] && return 0
  echo "$(date -u +%FT%TZ) fp8mtp rc=$rc" >> "$OUT/r12_skipped.txt"
  echo "SOFT SKIP fp8mtp (rc $rc, STACK_MODE ${STACK_MODE:-unset}): plain FP8 serves R13" >&2
  echo "STACK_MODE=fp8only" >> "$STATE/settings.env" && load_settings
  r13_serve fp8only && MODELS=ft-fp8only smoke r13-c1 && speed fp8only --model ft-fp8only --burst48 "$BURST_S"
}
r13_bf16() {   # the user's pick (BEST, applied by 10_best): BF16+MTP runs what R12's merged runs don't cover for it
  [ "${BEST:?BEST unset: 10_best applies the answer of the user}" = bf16mtp ] || { echo "BEST=$BEST: no BF16 branch"; return 0; }
  r13_serve bf16mtp && MODELS=ft-bf16mtp c1 r13-c1 && MODELS=ft-bf16mtp "$M/bench.sh" r13-rest
}

# ---------------------------------------------------------------- R8 / R9 (plan 46 §6, plan 48)
adapter() {   # served name ft-<arm><step>[a<alpha>] -> its adapter folder (ab = E13's conv1d-off A/B run)
  [[ $1 =~ ^ft-(all|mlp|ab)([0-9]+)(a[0-9]+)?$ ]] || { echo "not an R8 adapter name: $1" >&2; return 1; }
  echo "runs/finetune/${BASH_REMATCH[1]}/adapters/step-${BASH_REMATCH[2]}${BASH_REMATCH[3]:+-${BASH_REMATCH[3]}}"
}
rbench() {   # MATRIX MODEL...: serve every model's adapter at once (LoRA), then run the matrix for them (bench.sh MODELS)
  local a=() n p
  for n in "${@:2}"; do
    p=$(adapter "$n") || return 1
    [ -d "$p" ] || { echo "adapter $p is missing (for $n)" >&2; return 1; }
    a+=("$n=$(cd "$p" && pwd)")
  done
  "$M/serve.sh" lora "${a[@]}" && MODELS="${*:2}" "$M/bench.sh" "$1"
}
merge_to() { [ -d "$OUT/merged/$1" ] || "$TRAIN_PY" -m pokesage.finetune.merge "$(adapter "$1")" "$OUT/merged/$1"; }
rdev() {   # MATRIX MODEL...: as rbench; merged mode (E13: LoRA overhead > 15%) serves one merged model at a time
  [ "$SERVE_MODE" = merged ] || { rbench "$@"; return; }
  local n
  for n in "${@:2}"; do
    { merge_to "$n" && "$M/serve.sh" merged "$n=$OUT/merged/$n" && MODELS="${*:2}" ONLY_MODEL=$n "$M/bench.sh" "$1"; } || return 1
  done
}
arm_train() {   # ARM STEP: train an E-fork arm to STEP (390 = the end), keeping every snapshot's adapter
  local a=(--keep-adapters)
  [ "$1" = mlp ] && a+=(--targets mlp)
  [ "$2" = 390 ] || a+=(--stop-at "$2")
  train "$1" "$TRAIN_DATA" "${a[@]}" ${MAX_BATCH_TOKENS:+--max-batch-tokens "$MAX_BATCH_TOKENS"} ${MAX_LEN:+--max-len "$MAX_LEN"}
}
pairs() { local n; for n in "$@"; do echo "$n=$n"; done; }
jmap() { local s= kv; for kv in "$@"; do s+="${s:+, }\"${kv%%=*}\": \"${kv#*=}\""; done; echo "{$s}"; }   # a=b... -> JSON

apply() {   # NAME: out/decisions/NAME.json's "settings" -> settings.env (a later line wins); "wait" -> rc 10 (a manual stop)
  python3 - "$OUT/decisions/$1.json" "$STATE/settings.env" <<'PY' || return
import json, os, sys
d = json.load(open(sys.argv[1]))
s = d.get("settings") or {}
if s:
    old = open(sys.argv[2]).read() if os.path.exists(sys.argv[2]) else ""
    gap = bool(old) and not old.endswith("\n")   # a hand-written last line without its newline
    with open(sys.argv[2], "a") as f:
        f.write("\n" * gap + "".join(f"{k}={v}\n" for k, v in s.items()))
print(f"decision {os.path.basename(sys.argv[1])}: {s}" + (f" ALERT {d['alert']}" if d.get("alert") else ""))
sys.exit(10 if d.get("wait") else 0)
PY
  load_settings
}
want() {   # NAME RULE MATRIX LABEL=MODEL...: ask the Mac for a decision without waiting for it (R12's gate5)
  local d=$OUT/decisions sp=
  case $3 in v3-dev*|r12-*|r13-*) sp=', "split": "dev3"' ;; v3-test) sp=', "split": "test3"' ;; esac
  mkdir -p "$d"
  [ -f "$d/$1.want" ] || printf '{"rule": "%s", "matrices": ["%s"], "models": %s%s}\n' "$2" "$3" "$(jmap "${@:4}")" "$sp" > "$d/$1.want"
}
decide() {   # NAME RULE MATRIX LABEL=MODEL...: the Mac (mac_grade.sh) grades the runs, applies RULE, answers NAME.json
  local d=$OUT/decisions
  want "$@"
  echo "waiting for the Mac's decision $1 (mac_grade.sh answers $d/$1.json once the runs are graded)"
  # "idle": nothing is meant to move while the Mac grades, so status.sh shows no STALL; health.py's decision-wait
  # alerts at 20 min instead
  local cur; cur=$(cat "$STATE/current" 2>/dev/null || true)
  [ -f "$d/$1.json" ] || echo "$cur: waiting for the Mac's decision $1, idle" > "$STATE/current"
  until [ -f "$d/$1.json" ]; do sleep "${DECIDE_POLL_S:-30}"; done
  echo "$cur" > "$STATE/current"
  apply "$1"
}

prep_step() {   # plan 50: box checks, question vectors and E13's CPU preflight are independent, so they run at once
  local names=(box_checks preembed preflight) pids=() i rc=0
  "$SERVE_PY" "$M/ops/gpu_check.py" | tee "$LOGS/prep_gpu_check.log" || return 1   # plan 51 (F77): first, GPU otherwise idle
  box_checks full > "$LOGS/prep_box_checks.log" 2>&1 & pids+=($!)
  "$SERVE_PY" -m pokesage.retrieval.embed preembed --config configs/retrieval_qwen.yaml data/eval/v3/dev.jsonl \
    data/synth/c/final/probe.jsonl > "$LOGS/prep_preembed.log" 2>&1 & pids+=($!)
  "$TRAIN_PY" "$M/ops/e13.py" preflight > "$LOGS/prep_preflight.log" 2>&1 & pids+=($!)
  for i in 0 1 2; do
    wait "${pids[$i]}" && continue
    rc=1; echo "02_prep: ${names[$i]} failed ($LOGS/prep_${names[$i]}.log):" >&2; tail -20 "$LOGS/prep_${names[$i]}.log" >&2
  done
  cat "$LOGS"/prep_*.log
  return $rc
}
tripwire_step() {   # I4 at step 65: both arms served at once, 40 S2a probe rows; decided here from the traces
  local d=$OUT/decisions
  # plan 50: the smoke (2 rows of every R8 request shape) runs here on the real step-65 adapters, on the server the
  # tripwire starts anyway, instead of on a throwaway adapter before training
  (MODELS="ft-all65 ft-mlp65" smoke r8) || return 1   # ( ): smoke exports MAX_ERR_SHARE=0.5, the tripwire keeps 0.10
  rbench tripwire ft-all65 ft-mlp65 || return 1
  mkdir -p "$d"   # a .request, not a .want: the Mac answers only .want files
  printf '{"rule": "tripwire", "matrices": ["tripwire"], "models": %s}\n' "$(jmap all=ft-all65 mlp=ft-mlp65)" > "$d/tripwire.request"
  "$SERVE_PY" -m pokesage.eval.rules decide "$d/tripwire.request" "$OUT/runs.map" runs --base data/eval/v3/baseline.json \
    --out "$d/tripwire.json" && apply tripwire
}
arms_195() {   # the arms the tripwire kept resume to 195
  local a
  [ -n "${ARMS:-}" ] || { echo "ARMS is empty (both arms tripped?): set ARMS in settings.env ($RB, R8 decisions)" >&2; return 1; }
  for a in $ARMS; do arm_train "$a" 195 || return 1; done
}
efork_step() {   # probe each surviving arm at 195 (no strip arm since plan 51), the Mac decides; the losers' optimizer state goes (I8)
  local arms=() a keep
  [ -n "${ARMS:-}" ] || { echo "ARMS is empty: set ARMS in settings.env ($RB, R8 decisions)" >&2; return 1; }
  for a in $ARMS; do arms+=("$a=ft-${a}195"); done
  rbench probe "${arms[@]#*=}" && decide efork efork probe "${arms[@]}" || return
  keep=$WINNER
  for a in $ARMS; do [ "$a" = "$keep" ] || rm -f runs/finetune/"$a"/checkpoint-*/optimizer.pt; done
}
e15_scan1() {   # E15 part 1: probe 325 and 390 of the winner; the Mac picks the better and says whether 260 is needed
  local w=$WINNER
  rbench probe "ft-${w}325" "ft-${w}390" && decide scan1 scan1 probe "195=ft-${w}195" "325=ft-${w}325" "390=ft-${w}390"
}
e15_scan() {   # E15 part 2: alpha 24 / 16 copies of the better, 260 if 195 beat 325; the pool (195 included) -> finalists
  local w=$WINNER b=$SCAN_BEST p a new pool snap
  p=$(adapter "$b") || return 1
  snap=${b#ft-$w}   # 325 or 390
  for a in 24 16; do [ -d "$p-a$a" ] || "$TRAIN_PY" -m pokesage.finetune.adapter_ops alpha "$p" "$p-a$a" "$a" || return 1; done
  new=("${b}a24" "${b}a16")
  pool=("195=ft-${w}195" "325=ft-${w}325" "390=ft-${w}390" "${snap}a24=${b}a24" "${snap}a16=${b}a16")
  if [ "${SCAN_260:-0}" = 1 ]; then
    new+=("ft-${w}260"); pool+=("260=ft-${w}260")
  fi
  rbench probe "${new[@]}" && decide scan scan probe "${pool[@]}"
}
pick_step() {   # R9: the pick (PICK=ft-<arm><step>, after R8's pass rule and your go), kept for a restart
  : "${PICK:?PICK=ft-<arm><step> from R8 (data/eval/v3/r8_pass.json), set when starting phase 9}"
  [ -d "$(adapter "$PICK")" ] || { echo "$(adapter "$PICK") is missing: Drive's phase/runs should have restored it" >&2; return 1; }
  grep -qx "PICK=$PICK" "$STATE/settings.env" 2>/dev/null || echo "PICK=$PICK" >> "$STATE/settings.env"
  [ "$SERVE_MODE" != merged ] || merge_to "$PICK"
}

bg() {   # NAME COMMAND...: start a lane unless it is already running
  local n=$1; shift
  alive "$n" "$1" && return 0
  nohup "$@" >> "$LOGS/$n.log" 2>&1 &
  echo $! > "$OUT/pids/$n.pid"
}
lanes() {   # what every step after setup expects to be running; all are gone after a stop/restart
  alive status "$M/status.sh" || rm -f "$OUT/.status"   # a fresh status lane starts its STALL clock afresh
  bg telemetry "$M/telemetry.sh"
  bg status "$M/status.sh"
  if [ "${GRADE_LANE:-box}" = box ]; then bg grade "$M/grade.sh"; fi   # box: graded while the GPU works (a throwaway judge key); mac: no key on the host
  "$M/serve.sh" "${EMBEDDER:-embedder}"
}
tree() { local c; for c in $(pgrep -P "$1"); do tree "$c"; echo "$c"; done; }   # PID's descendants, deepest first
kill_lanes() {   # each lane and its whole tree: grade.sh's `eval grade` is a grandchild (a `&` subshell), and on Japan
  local n p      # (2026-11-23) `pkill -P` left it writing a run, so end-phase's Drive copy failed
  for n in telemetry status grade; do
    if alive "$n" "$M"; then p=$(cat "$OUT/pids/$n.pid"); kill $(tree "$p") "$p" 2>/dev/null || true; fi
    rm -f "$OUT/pids/$n.pid"
  done
}

cost() {   # PHASE STEP START_EPOCH RC → one line of $OUT/costs.jsonl
  local end; end=$(date +%s)
  awk -v p="$1" -v s="$2" -v a="$3" -v b="$end" -v rc="$4" -v h="${CONTAINER_ID:-?}" -v r="$USD_PER_H" \
    -v sa="$(date -u -r "$3" +%FT%TZ 2>/dev/null || date -u -d "@$3" +%FT%TZ)" -v sb="$(date -u +%FT%TZ)" \
    'BEGIN { printf "{\"phase\": %s, \"step\": \"%s\", \"start\": \"%s\", \"end\": \"%s\", \"seconds\": %d, \"rc\": %d, \"host\": \"%s\", \"usd\": %.3f}\n", p, s, sa, sb, b - a, rc, h, (b - a) * r / 3600 }' \
    >> "$OUT/costs.jsonl"
}

fuse_check() {   # PHASE STEP
  local used fuse
  used=$(awk -v p="\"phase\": $1," 'index($0, p) { match($0, /"seconds": [0-9]+/); s += substr($0, RSTART + 11, RLENGTH - 11) }
         END { print s + 0 }' "$OUT/costs.jsonl" 2>/dev/null || echo 0)
  fuse=$(awk -v f="${FUSE_H:-0}" -v e="${EST_H[$1]}" 'BEGIN { printf "%d", (f > 0 ? f * 3600 : e * 5400) }')   # FUSE_H may be 2.5; ( ): an unparenthesized > in printf is a redirection in awk
  [ "$used" -lt "$fuse" ] && return 0
  echo "p$1 FUSE before $2" > "$STATE/current"
  echo "FUSE: phase $1 has used $((used / 60)) min of box time (fuse $((fuse / 60)) min); $2 not started." \
       "Decide per $RB (Failure handling); FUSE_H=<hours> m7.sh $1 to go on." >&2
  exit 3
}

R12_EXCL=(--exclude 'finetune/ties-*/**' --exclude 'finetune/p2-mlp16/**')
sync_drive() {   # everything a fresh host needs to go on → Drive (not merged models, rebuilt from adapters, or the bundle)
  [ -d "$LOGS" ] && run scrub_logs "$LOGS"   # no secret value leaves the box in a log
  run rclone copy "$ROOT/data/index/queries" "$DRIVE/phase/queries"   # pre-embedded questions: base and FT search alike
  run rclone copy "$OUT" "$DRIVE/phase/out" --exclude "merged/**" --exclude "bundle/**"
  # not there yet before the first run or judge call: nothing to copy, not a failed sync
  # optimizer state stays local (roadmap R8: resume 195 -> 390 on the same host); on Drive it filled the 15 GB (2026-11-24)
  # R12's TIES adapters (≈ 640 MB each) and the MLP half are rebuilt from R8's and Phase 2's adapters: not on Drive's 15 GB
  [ ! -d "$ROOT/runs" ] || run rclone copy "$ROOT/runs" "$DRIVE/phase/runs" --exclude "**/optimizer.pt" "${R12_EXCL[@]}"
  [ ! -f "$ROOT/data/cache/judge_verdicts.jsonl" ] || run rclone copyto "$ROOT/data/cache/judge_verdicts.jsonl" "$DRIVE/phase/judge_verdicts.jsonl"
  # step markers last (R8 2026-12-03): a host lost mid-sync never leaves Drive a marker without that step's outputs
  run rclone copy "$STATE" "$DRIVE/phase/state"
  [ -n "$dry" ] || rclone about "$DRIVE" --json > "$OUT/drive_about.json" 2>/dev/null || true   # health.py: drive-low
}
sync_pid=
wait_sync() { [ -z "$sync_pid" ] || wait "$sync_pid" || true; sync_pid=; }
sync_bg() {   # user, R8 2026-12-03: the GPU waited ≈ 2.3 min per step for Drive; now the next step starts at once
  wait_sync   # one sync at a time (the previous one is long done: steps take >= 15 min)
  { sync_drive || echo "warning: Drive sync failed; the next step retries it"; } >> "$LOGS/sync.log" 2>&1 &
  sync_pid=$!
}

archive() {   # the phase state as one file for the next host (decided 2026-12-03, built 2026-12-07): Drive moves ≈ 90
  # files/min, so R8's ≈ 1,800 files took ≈ 25 min to restore file by file. The same parts and excludes as sync_drive
  [ "$OUT" = "$ROOT/out" ] && [ "$STATE" = "$ROOT/state" ] || { echo "no phase archive: out/ or state/ is relocated"; return 0; }
  local parts=(state out) p
  for p in runs data/cache/judge_verdicts.jsonl data/index/queries; do [ ! -e "$ROOT/$p" ] || parts+=("$p"); done
  mkdir -p "$ROOT/.archive"
  # && chain: a failed tar must never upload a partial file
  # runs/finetune: the adapters (≈ 6 GB, R13) fill Drive twice over; the next host's per-file pass pulls them 16 at a time
  run tar czf "$ROOT/.archive/phase_state.tar.gz" -C "$ROOT" --exclude out/merged --exclude out/bundle \
      --exclude '*/optimizer.pt' --exclude runs/finetune "${parts[@]}" &&
    run rclone copy "$ROOT/.archive" "$DRIVE/phase/archive" &&
    run rclone check --one-way "$ROOT/.archive" "$DRIVE/phase/archive"
}

end_phase() {   # stop everything, gzip the traces, copy to Drive and check what arrived (sizes + hashes)
  run "$M/serve.sh" stop
  run "$M/serve.sh" stop-embedder
  run kill_lanes
  wait_sync   # a background step sync must finish before the final copy and check
  for id in $(cut -f2 "$OUT/runs.map" 2>/dev/null); do
    [ -f "$ROOT/runs/$id/trace.jsonl" ] && run gz "$ROOT/runs/$id/trace.jsonl"
  done
  sync_drive
  # drive_about.json (written by sync_drive after its copy), .deadline (the Mac watcher), logs/guard.log (the guard
  # logs each new deadline, R12 2026-12-07) and .res_net (the Mac's reslog.sh, R8 + R13) change during end-phase:
  # status, not results
  run rclone check --one-way "$OUT" "$DRIVE/phase/out" --exclude "merged/**" --exclude "bundle/**" \
    --exclude drive_about.json --exclude .deadline --exclude logs/guard.log --exclude .res_net
  [ ! -d "$ROOT/runs" ] || run rclone check --one-way "$ROOT/runs" "$DRIVE/phase/runs" --exclude "**/optimizer.pt" "${R12_EXCL[@]}"
  run rclone check --one-way "$STATE" "$DRIVE/phase/state"
  run rclone check --one-way "$ROOT/data/index/queries" "$DRIVE/phase/queries"
  # a speed-up only: the per-file copies above are checked, so a failed archive warns and never keeps the box up
  archive || echo "warning: the phase archive failed; the next host restores file by file"
  run rclone about "$DRIVE" || true   # the 15 GB Drive: watch it, not a gate
}

stop_box() {   # Drive is checked by now; destroy (default) or stop the instance
  local act=${END_ACTION:-destroy}
  case $act in destroy|stop) ;; *) echo "END_ACTION must be destroy or stop, not $act" >&2; return 1 ;; esac
  cat <<EOF
On the Mac, from the repo root (works after the box is gone):
  rclone copy $DRIVE/phase/runs runs/ --exclude 'checkpoint-*/**' -P
  rclone copy $DRIVE/phase runs/m7_box/ --exclude 'runs/**' -P
EOF
  if command -v vastai >/dev/null && [ -n "${CONTAINER_ID:-}" ] && [ -n "${VAST_API_KEY:-}" ]; then
    run vastai "$act" instance "$CONTAINER_ID"   # the CLI reads VAST_API_KEY itself (env.sh), so no key on the command line
  else
    echo "+ vastai $act instance ${CONTAINER_ID:-<id>}   (run it from the Mac: no vastai CLI, id or key here)"
  fi
}

[ -n "$dry" ] || [ -n "${CONTAINER_ID:-}" ] || [ "${M7_BOX:-}" = 1 ] ||
  { echo "m7.sh runs on the box only (CONTAINER_ID unset); use --dry-run here, or M7_BOX=1" >&2; exit 1; }
[ -n "$dry" ] || mkdir -p "$LOGS" "$OUT/pids" "$STATE"

case ${1:?usage: m7.sh [--dry-run] 1|2|3|4|7|8|9|12|13|end-phase, or m7.sh mark PHASE STEP} in
  mark)
    p=${2:?phase} s=${3:?step}
    steps "$p" | grep -q "^$s|" || { echo "phase $p has no step $s" >&2; exit 1; }
    mkdir -p "$STATE/$p"
    cost "$p" "$s" "$(cat "$STATE/$p/$s.wait" 2>/dev/null || date +%s)" 0
    touch "$STATE/$p/$s"; rm -f "$STATE/$p/$s.wait"
    echo "marked $p/$s done; next: scripts/m7/m7.sh $p"; exit 0 ;;
  end-phase) end_phase; stop_box; exit 0 ;;
  1|2|3|4|7|8|9|12|13) phase=$1 ;;
  *) echo "unknown command $1" >&2; exit 1 ;;
esac
# R7 on: the Mac grades (mac_grade.sh) and the box holds no judge key (plan 46)
[ "$phase" -lt 7 ] || export GRADE_LANE=${GRADE_LANE:-mac}
# R12 (plan 55): every server reports measured per-request times; BURST_S = the 48-in-flight speed burst (s)
case $phase in 12|13) export PER_REQ_METRICS=${PER_REQ_METRICS:-1} BURST_S=${BURST_S:-60} ;; esac   # R13 (plan 57) as R12

all=$(steps "$phase")
trap wait_sync EXIT   # a manual stop, a failure or the end: Drive has the last step before the runner exits
while IFS= read -r -u 3 line; do
  name=${line%%|*} cmd=${line#*|}
  if [ -f "$STATE/$phase/$name" ]; then echo "done $name"; continue; fi
  if [ -n "$dry" ]; then echo "todo $name  $cmd"; continue; fi
  policy_stop && { echo "POLICY STOP: data/synth/POLICY_STOP.md exists. Stop everything and report (CLAUDE.md)." >&2; exit 2; }
  : "${VLLM_API_KEY:?export VLLM_API_KEY first ($RB, Secrets)}"
  [ "${GRADE_LANE:-box}" != box ] || : "${CMD_API_KEY:?export a throwaway CommandCode key, or set GRADE_LANE=mac to grade on the Mac ($RB, Secrets)}"
  fuse_check "$phase" "$name"
  mkdir -p "$STATE/$phase"
  [ "$name" = 01_setup ] || lanes
  if [[ $cmd == manual* ]]; then
    [ -f "$STATE/$phase/$name.wait" ] || date +%s > "$STATE/$phase/$name.wait"   # box time spent on it counts
    echo "MANUAL $phase/$name: $RB section ${cmd#manual }. Then: scripts/m7/m7.sh mark $phase $name && scripts/m7/m7.sh $phase"
    exit 0
  fi
  load_settings   # a decision an earlier step wrote (plan 48)
  echo "p$phase $name" > "$STATE/current"
  # a fresh status line now: after a restart the last one still said FAILED for up to 5 min, and every re-armed watcher
  # fired on it (R7, 2026-12-01)
  "$M/status.sh" --once >> "$LOGS/status.log" 2>/dev/null || true
  # the step runs in a subshell, where `wait` cannot reach this shell's background sync: wait here (R12 2026-12-07:
  # end-phase's check read sync.log while the last step's sync still wrote it)
  [[ $name != *end_phase ]] || wait_sync
  start=$(date +%s)
  echo "== $(date -u +%FT%TZ) phase $phase step $name: $cmd"
  set +e; (set -e; cd "$ROOT"; eval "$cmd"); rc=$?; set -e
  cost "$phase" "$name" "$start" "$rc"
  if [ "$rc" -eq 10 ]; then   # a decision that needs you (apply: "wait"), e.g. no E-fork arm passed: a manual stop
    date +%s > "$STATE/$phase/$name.wait"
    echo "p$phase idle" > "$STATE/current"
    echo "MANUAL $phase/$name: decision needs you ($OUT/decisions/; $RB, R8 decisions). Then: scripts/m7/m7.sh mark $phase $name && scripts/m7/m7.sh $phase"
    exit 0
  fi
  if [ "$rc" -ne 0 ]; then   # not idle: status.sh shows FAILED instead of a quiet line
    echo "p$phase FAILED $name rc=$rc" > "$STATE/current"
    echo "step $phase/$name failed (rc $rc). Fix it, then rerun scripts/m7/m7.sh $phase ($RB, Failure handling)" >&2; exit "$rc"
  fi
  echo "p$phase idle" > "$STATE/current"
  touch "$STATE/$phase/$name"
  if [[ $name == *end_phase ]]; then sync_drive; stop_box; exit 0; fi
  if [ -n "$dry" ]; then sync_drive; else sync_bg; fi
done 3<<<"$all"
[ -n "$dry" ] || echo "phase $phase complete"

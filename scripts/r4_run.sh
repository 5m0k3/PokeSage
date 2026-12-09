#!/bin/bash
# R4 Dataset C runs (plan 38; C5 at 8 in flight: teacher-agent is Qwen since E19b, whose upstream 429s above ~8; docs/dataset_c_runbook.md says when to run each step). One step per call. It refuses while
# data/synth/POLICY_STOP.md exists, starts the job under caffeinate (the Mac must not sleep: incident 2026-11-26) with
# nohup and a log in temp_files/r4/, and prints the PID plus the exact monitor command to arm (the chat's Monitor tool
# streams it; scripts/monitor_teacher.sh ends by itself) and the follow-up command.
#   scripts/r4_run.sh STEP      STEP: c1-pilot c2-pilot-ds c2-pilot-qwen c2-repilot-flash-med c2-pilot-qwen37 nll-bundle c1-full c2-full c3
#                                     c4-pilot c4-full c5-seeds c5-pilot c5-q1-s2a c5-q1-s2 c5-q{2,3,4}-s2a c5-q{2,3,4}-s2
# C5 judging: when every run of the task is generated, ONE batch for all of them, then collect when it shows completed:
#   python -m pokesage.eval.judge_batch submit RUN_DIR [RUN_DIR ...]   (sends and exits; run no monitor or wait loop)
#   python -m pokesage.eval.judge_batch collect OUT.jsonl --not-covered-cap 0.14 --runs RUN_DIR [RUN_DIR ...]
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
STEP=${1:?step}; PY=.venv/bin/python; C=data/synth/c; LOG=temp_files/r4/$STEP.log
E21_JOBS=$C/ds_compare/c2_deepseek-cc/jobs.jsonl   # the 200 E21 jobs, so re-pilot pairs match the earlier comparison
if [ -e data/synth/POLICY_STOP.md ]; then
  echo "REFUSED: data/synth/POLICY_STOP.md exists. A policy event is unresolved: stop, report it in full, wait for the user." >&2
  exit 3
fi
mkdir -p temp_files/r4
DIR=""; TOTAL=""; NEXT=""; ENV=""; GRADE=""; EVERY=300; GRADE_ARGS="--workers 32"
# C5 quarters (plan 42): quarter N, system S. IDS=FILE runs another id list (a canary); RESUME=RUN_ID continues that run
quarter() { echo "$PY -m pokesage.eval run --system $2 --dataset $C/c5_seeds.jsonl --ids ${IDS:-temp_files/r4/c5_q$1_$2_ids.txt}${RESUME:+ --resume $RESUME} --no-grade --workers 12 --agent {\"base\":\"teacher-agent\"}"; }
case $STEP in
  c1-pilot)      CMD="$PY -m pokesage.synth.rationale pilot 7 low"; DIR=$C/c1_think_pilot_deepseek-cc ;;
  c2-pilot-ds)   CMD="$PY -m pokesage.synth.c2 pilot-from $E21_JOBS $C/c2_repilot_deepseek-cc"; DIR=$C/c2_repilot_deepseek-cc ;;
  c2-pilot-qwen) ENV="PSAGE_TEACHER=qwen-cc"; CMD="$PY -m pokesage.synth.c2 pilot-from $E21_JOBS $C/c2_repilot_qwen-cc"; DIR=$C/c2_repilot_qwen-cc ;;
  c2-repilot-flash-med) ENV="PSAGE_TEACHER=qwen-cc"; CMD="$PY -m pokesage.synth.c2 pilot 80 medium $C/c2_repilot_flash_med"; DIR=$C/c2_repilot_flash_med ;;
  c2-pilot-qwen37) ENV="PSAGE_TEACHER=qwen37-cc"; CMD="$PY -m pokesage.synth.c2 pilot-from $C/c2_repilot_flash_med/jobs.jsonl $C/c2_pilot_qwen37"; DIR=$C/c2_pilot_qwen37 ;;
  nll-bundle)    CMD="$PY temp_files/scripts/r4/nll_bundle.py $C/c2_repilot_deepseek-cc $C/c2_repilot_qwen-cc"
                 NEXT="rclone copy dist/pokesage_nll_bundle.zip gdrive:Pokesage/Files/r4/ && rclone copy dist/pokesage_nll_bundle.zip.sha256 gdrive:Pokesage/Files/r4/ && rclone copy dist/pokesage_colab_nll.ipynb gdrive:Pokesage/Files/r4/ && rclone lsf gdrive:Pokesage/Files/r4/" ;;
  c1-full)       CMD="$PY -m pokesage.synth.rationale full low"; DIR=$C/c1_think_$($PY -c "from pokesage.synth import teacher; print(teacher.teacher('c1')[0])") ;;
  c2-full)       CMD="$PY -m pokesage.synth.c2 full medium"; DIR=$C/c2_$($PY -c "from pokesage.synth import teacher; print(teacher.teacher('c2')[0])") ;;
  c3)            CMD="$PY -m pokesage.synth.composer_render build" ;;
  c4-pilot)      CMD="$PY -m pokesage.synth.trajectories pilot"; DIR=$C/c4_pilot_$($PY -c "from pokesage.synth import teacher; print(teacher.teacher('c4')[0])") ;;
  c4-full)       CMD="$PY -m pokesage.synth.trajectories full"; DIR=$C/c4_$($PY -c "from pokesage.synth import teacher; print(teacher.teacher('c4')[0])") ;;
  c5-seeds)      CMD="$PY -m pokesage.synth.seeds c5" ;;
  c5-pilot)      CMD="$PY -m pokesage.eval run --system s2a --dataset $C/c5_seeds.jsonl --limit 20 --workers 8 --agent {\"base\":\"teacher-agent\"}"; TOTAL=20 ;;
  c5-q1-s2a)     CMD="$PY -m pokesage.eval run --system s2a --dataset $C/c5_seeds.jsonl --ids temp_files/r4/c5_q1_s2a_ids.txt --no-grade --workers 12 --agent {\"base\":\"teacher-agent\"}"; TOTAL=300; GRADE=1 ;;
  c5-q1-s2)      CMD="$PY -m pokesage.eval run --system s2 --dataset $C/c5_seeds.jsonl --ids temp_files/r4/c5_q1_s2_ids.txt --no-grade --workers 12 --agent {\"base\":\"teacher-agent\"}"; TOTAL=200; GRADE=1 ;;
  c5-q[234]-s2a|c5-q[234]-s2) Q=${STEP#c5-q}; Q=${Q%%-*}; SYS=${STEP##*-}; F=${IDS:-temp_files/r4/c5_q${Q}_${SYS}_ids.txt}
                 [ -s "$F" ] || { echo "no id list $F" >&2; exit 2; }
                 CMD=$(quarter "$Q" "$SYS"); TOTAL=$(grep -c . "$F"); EVERY=180
                 NEXT="after EVERY run of this task: $PY -m pokesage.eval.judge_batch submit <all run dirs>" ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
BEFORE=$(ls -t runs 2>/dev/null | head -1)
env $ENV caffeinate -dims nohup $CMD > "$LOG" 2>&1 &
PID=$!
echo "STARTED $STEP pid $PID | log $LOG | $(date '+%H:%M')"
if [ -n "$TOTAL" ]; then   # an eval run: its dir appears under runs/ once it starts
  if [ -n "${RESUME:-}" ]; then
    DIR=runs/$RESUME
  else
    for _ in $(seq 30); do NOW=$(ls -t runs | head -1); [ "$NOW" != "$BEFORE" ] && break; sleep 1; done
    DIR=runs/$NOW
  fi
  [ -n "$GRADE" ] && NEXT="$PY -m pokesage.eval grade $DIR $GRADE_ARGS && $PY -m pokesage.eval report $DIR"
  echo "RUN DIR $DIR"
  echo "MONITOR: MONITOR_TOTAL=$TOTAL scripts/monitor_teacher.sh $STEP $DIR $PID $EVERY 1790"
elif [ -n "$DIR" ]; then
  echo "MONITOR: scripts/monitor_teacher.sh $STEP $DIR $PID 300 1790"
fi
[ -n "$NEXT" ] && echo "WHEN IT ENDS: $NEXT"
exit 0

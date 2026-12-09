#!/usr/bin/env bash
# Mac-side resource logger (no LLM): every RES_S s, one row from the box's resources.py appended to
# docs/finetuning_logs.md (Resource utilization). Runs for the phase in the background; stops after MAX_H hours or
# when the box has been unreachable for 6 tries in a row (destroyed at end-phase), printing why.
#   reslog.sh        env: RES_S=300 MAX_H=14 SSH_PORT SSH_HOST (as box.sh)
set -u
cd "$(dirname "$0")/../../.."
RES_S=${RES_S:-300}; end=$(( $(date +%s) + ${MAX_H:-14} * 3600 )); fails=0
while [ "$(date +%s)" -lt "$end" ]; do
  if row=$(scripts/m7/ops/box.sh "python3 ${M7_ROOT:-/workspace/pokesage}/scripts/m7/ops/resources.py $RES_S" 2>/dev/null) && [ -n "$row" ]; then
    fails=0; echo "$row" | python3 scripts/m7/ops/logmd.py resources
  else
    fails=$((fails + 1)); [ $fails -ge 6 ] && { echo "reslog: box unreachable 6 times, stopping"; exit 0; }
  fi
  sleep "$RES_S"
done
echo "reslog: MAX_H reached, stopping"

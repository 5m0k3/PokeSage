#!/usr/bin/env bash
# The CPU grading lane: `eval grade runs/<id>` on every run bench.sh finished ($OUT/runs.done), off the GPU's path.
# A judge failure (429, the $16/5 h guard) leaves rows `ungraded`; a failed pass is retried a minute later, and rows
# still ungraded after a pass are graded on the Mac after the box (docs/gpu_runbook.md). Needs CMD_API_KEY.
# GRADE_PAR runs (default 4) at once, GRADE_WORKERS judge calls each (default 8): 32 in flight. The shared worker pool ends
# every run together, so grading is a tail after the last run, not overlapped (Phase 2, 2026-11-24).
#   grade.sh [--once]
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$ROOT"
mkdir -p "$LOGS"
touch "$OUT/runs.done" "$OUT/runs.graded"
grade_one() {   # one run; each run has its own results.jsonl, so parallel runs never share a file but the judge cache
  local id=$1
  if "$SERVE_PY" -m pokesage.eval grade "runs/$id" --workers "${GRADE_WORKERS:-8}" >> "$LOGS/grade.log" 2>&1; then
    [ -f "runs/$id/trace.jsonl" ] && gz "runs/$id/trace.jsonl"   # the judge's spans
    echo "$(date -u +%FT%TZ) $id graded, $(grep -c '"verdict": "ungraded"' "runs/$id/results.jsonl" || true) rows left for the Mac" >> "$LOGS/grade.log"
    echo "$id" >> "$OUT/runs.graded"
  else
    echo "$(date -u +%FT%TZ) $id: eval grade failed, retried next pass" >> "$LOGS/grade.log"
  fi
}
while :; do
  policy_stop && { echo "POLICY STOP: data/synth/POLICY_STOP.md exists; grading stopped. Report it (CLAUDE.md)." >&2; exit 2; }
  for id in $(comm -23 <(sort -u "$OUT/runs.done") <(sort -u "$OUT/runs.graded")); do
    # sweep runs (C and prefix cache) decide on throughput only, smoke runs check request shapes: no judge spend on them
    awk -F'\t' -v i="$id" '$2 == i && $1 ~ /^(sweep|smoke)/ { f = 1 } END { exit !f }' "$OUT/runs.map" 2>/dev/null && continue
    while [ "$(jobs -rp | wc -l)" -ge "${GRADE_PAR:-4}" ]; do sleep 2; done
    grade_one "$id" &
  done
  wait
  [ "${1:-}" = --once ] && break
  sleep 60
done

#!/usr/bin/env bash
# Copy the box's model traces (reasoning, tool calls, evidence, R12's per-request times) from Drive into runs/<id>/box/.
# The local runs/<id>/trace.jsonl holds only the Mac judge's spans, so it is never touched. Fails on any missing run.
# Usage:
#   scripts/r10/fetch_traces.sh          R10 (plan 53): the v3 dev runs of R7/R8 + the box telemetry -> data/eval/v3/r10/
#   scripts/r10/fetch_traces.sh r12      R12 (plan 55): every r12 run of logs/mac_grade/12.runs.map + the box's out/ files
#                                        eval r12 reads (speed/, telemetry, parity, soft skips, vLLM log) -> data/eval/v3/r12/box/
#   scripts/r10/fetch_traces.sh r13      R13 (plan 57): the same for logs/mac_grade/13.runs.map -> data/eval/v3/r13/box/; only
#                                        R13's own speed files (Drive's out/speed still holds R12's: copy never deletes)
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=gdrive:Pokesage/Files/phase
p=${1:-r10}
if [ "$p" = r12 ] || [ "$p" = r13 ]; then
  ids=$(grep -hE "^$p-" "logs/mac_grade/${p#r}.runs.map" | grep -v "^$p-smoke" | cut -f2 | sort -u)
else
  ids=$(grep -hE '^(base-v3|v3-dev-w1|v3-dev-w2)\|[^	]* dev3 ' logs/mac_grade/7.runs.map logs/mac_grade/8.runs.map | cut -f2 | sort -u)
fi
n=0
for id in $ids; do
  mkdir -p "runs/$id/box"
  rclone copy "$REMOTE/runs/$id/trace.jsonl.gz" "runs/$id/box/"
  rclone check "$REMOTE/runs/$id/" "runs/$id/box/" --include trace.jsonl.gz --one-way
  gzip -t "runs/$id/box/trace.jsonl.gz"   # a truncated download must fail here, not later
  [ "$p" = r10 ] || rclone copy "$REMOTE/runs/$id/vllm.args" "runs/$id/box/"
  n=$((n + 1))
done
if [ "$p" = r13 ]; then
  b=data/eval/v3/r13/box
  mkdir -p "$b"
  rclone copy "$REMOTE/out" "$b" --include speed/fp8mtp.json --include speed/fp8only.json --include telemetry.csv \
    --include r12_skipped.txt --include logs/vllm.log --include costs.jsonl --include env.txt --include 'decisions/best13.*'
  echo "fetched $n traces + R13's speed, telemetry, skips, vLLM log and best13 -> $b"
elif [ "$p" = r12 ]; then
  b=data/eval/v3/r12/box
  mkdir -p "$b"
  rclone copy "$REMOTE/out" "$b" --include 'speed/**' --include telemetry.csv --include parity.json \
    --include r12_skipped.txt --include logs/vllm.log --include costs.jsonl --include env.txt
  echo "fetched $n traces + the box's speed, telemetry, parity, skips and vLLM log -> $b"
else
  # box telemetry (all phases) for the GPU-time cost fit in `eval r10`
  mkdir -p data/eval/v3/r10
  rclone copy "$REMOTE/out/telemetry.csv" data/eval/v3/r10/
  echo "fetched $n traces + telemetry"
fi

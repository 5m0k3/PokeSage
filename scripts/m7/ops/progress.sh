#!/usr/bin/env bash
# The 30-min check-in from the Mac (plan 48): the box's progress snapshot (ops/progress.py: rows, errors, measured cache
# per system, tok/s, GPU, ETA) plus the vast.ai credit and how many of this phase's runs the Mac has graded. Read-only.
#   SSH_PORT=... SSH_HOST=root@sshN.vast.ai scripts/m7/ops/progress.sh PHASE      env: PRICE (USD/h, for the runway), VASTAI (the CLI; tests: a fake)
set -u
phase=${1:?usage: progress.sh PHASE}
cd "$(dirname "$0")/../../.."
bash scripts/m7/ops/box.sh "cd ${M7_ROOT:-/workspace/pokesage} && python3 scripts/m7/ops/progress.py" || echo "!! box unreachable"
# plan 49: training + efficiency block, computed on the Mac (the box bundle is unchanged). Telemetry: header + last 200 rows (50 min)
mkdir -p logs
bash scripts/m7/ops/box.sh "cd ${M7_ROOT:-/workspace/pokesage} && t=\$(mktemp -d) && mkdir -p \$t/out &&
  { head -1 out/telemetry.csv; tail -n 200 out/telemetry.csv | grep -v '^utc,'; } > \$t/out/telemetry.csv 2>/dev/null;
  tar -czf - -C \$t out/telemetry.csv -C \$PWD \$(ls -d runs/finetune/*/status.json runs/finetune/*/run_config.json \
  runs/finetune/*/train_metrics.jsonl state/$phase/* state/settings.env out/costs.jsonl 2>/dev/null); rm -rf \$t" 2>/dev/null |
  python3 scripts/m7/ops/progress_train.py --state "logs/progress_train_$phase.json" --phase "$phase" ${PRICE:+--price "$PRICE"} ||
  echo "!! training block unavailable (box or tar)"
credit=$(${VASTAI:-.venv/bin/vastai} show user --raw 2>/dev/null | python3 -c 'import json,sys; print(round(json.load(sys.stdin)["credit"], 2))' 2>/dev/null)
graded=$(wc -l < "logs/mac_grade/$phase.graded" 2>/dev/null | tr -d ' ')
runway=
if [ -n "${PRICE:-}" ] && [ -n "$credit" ]; then
  runway=" (runway $(python3 -c "print(round(($credit - 1) / $PRICE, 1))") h to the \$1 reserve)"
fi
echo "graded on the Mac: ${graded:-0} runs (phase $phase); credit \$${credit:-?}$runway"

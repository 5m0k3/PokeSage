#!/usr/bin/env bash
# One progress line every 5 min: phase/step, rows written per active run, training step, tokens generated since the
# last line, free disk, vast.ai credit, and STALL once none of rows, step or tokens has moved for 30 min (roadmap §5:
# kill + resume the step; a second stall → end-phase). The Mac monitor reads the last line over SSH:
#   ssh -p PORT root@HOST tail -1 /workspace/pokesage/out/logs/status.log
#   status.sh [--once]
set -euo pipefail
. "$(dirname "$0")/env.sh"
prev=$OUT/.status   # last line's movement signature, when it last changed, and the token counter

line() {
  local now cur runs="" id train gen sig psig psince pgen d disk credit="?" flags=""
  now=$(date +%s)
  cur=$(cat "$STATE/current" 2>/dev/null || echo idle)
  for id in $(cut -f2 "$OUT/runs.map" 2>/dev/null); do
    grep -qx "$id" "$OUT/runs.done" 2>/dev/null && continue
    [ -f "$ROOT/runs/$id/results.jsonl" ] && runs+=" ${id#*Z-}:$(wc -l < "$ROOT/runs/$id/results.jsonl" | tr -d ' ')"
  done
  train=$(f=$(ls -t "$ROOT"/runs/finetune/*/status.json 2>/dev/null | head -1) && [ -n "$f" ] &&
          python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print("%s %s/%s" % (sys.argv[1].split("/")[-2], s.get("step"), s.get("max_steps")))' "$f" || true)
  gen=$(curl -s -m 5 "$VLLM_URL/metrics" 2>/dev/null | metric vllm:generation_tokens_total || true); gen=${gen:-0}
  { [ -f "$prev" ] && read -r psig psince pgen < "$prev"; } || { psig=; psince=$now; pgen=$gen; }
  sig=$(printf '%s|%s|%s|%s' "$cur" "$runs" "$train" "$gen" | cksum | cut -d' ' -f1)
  [ "$sig" = "$psig" ] || psince=$now
  echo "$sig $psince $gen" > "$prev"
  d=$((gen - pgen)); [ "$d" -ge 0 ] || d=$gen   # the counter restarts with the server
  # between steps (a manual step, a decision) nothing is meant to move: no STALL then. A failed step or the fuse
  # stopped the runner: say so loudly instead (docs/gpu_runbook.md, Failure handling)
  case $cur in
    *" FAILED "*|*" FUSE "*) flags+=" !! RUNNER STOPPED: ${cur#p* }" ;;
    *idle) ;;
    *) [ $((now - psince)) -lt 1800 ] || flags+=" STALL $(( (now - psince) / 60 )) min" ;;
  esac
  policy_stop && flags+=" POLICY_STOP"
  disk=$(df -Pk "$ROOT" | awk 'NR == 2 {printf "%.0fG", $4 / 1048576}')
  if command -v vastai >/dev/null && [ -n "${VAST_API_KEY:-}" ]; then   # the CLI reads the key from the env
    credit=$(vastai show user --raw 2>/dev/null |
             python3 -c 'import json,sys; print("$%.2f" % json.load(sys.stdin)["credit"])' 2>/dev/null || echo "?")
  fi
  echo "$(date -u +%H:%MZ) $cur | runs:${runs:- none} | train ${train:--} | gen +$d tok | disk $disk free | credit $credit$flags"
}

mkdir -p "$OUT"
while :; do
  line
  [ "${1:-}" = --once ] && break
  sleep 300
done

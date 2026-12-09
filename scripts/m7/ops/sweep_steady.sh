#!/usr/bin/env bash
# Phase 1 time-boxed sweep, run by m7.sh as steps 07-09 and 12 (user, 2026-11-22: the old 40-row sweep measured S2's
# ~20 min per question tail, not the mixed load). Serves base at C (prefix caching on with a 2nd arg), runs matrix sweep-steady (S2, S2a, NaiveRAG,
# S0; full dev; thinking on) for WARM_S, measures WIN_S of steady state, then stops the runs (throughput only, never
# graded). Run from /workspace/pokesage in the m7 tmux shell (needs VLLM_API_KEY).
#   bash scripts/m7/ops/sweep_steady.sh C [prefix]     env: WARM_S=180 WIN_S=720 WORKERS (default bench.sh's)
# SWEEP_TAG (settings.env) gives a rerun its own runs, e.g. after the switch to the GPU embedder (1b-embedder-latency).
# Exit: non-zero when serving or the report fails (the runner then marks the step FAILED).
set -uo pipefail
cd "${M7_ROOT:-/workspace/pokesage}"
. scripts/m7/env.sh
c=$1; p=${2:-}; WARM_S=${WARM_S:-180}; WIN_S=${WIN_S:-720}; tag=c$c${p:+prefix}${SWEEP_TAG:-}
snap() { curl -s -m 5 "$VLLM_URL/metrics" > "out/sweep_$tag.$1"; date +%s >> "out/sweep_$tag.$1"; }
PREFIX_CACHE=$([ -n "$p" ] && echo 1 || echo 0) C=$c scripts/m7/serve.sh base || exit 1
C=$c TAG=$tag scripts/m7/bench.sh sweep-steady & b=$!
sleep "$WARM_S"; snap start
sleep "$WIN_S"; snap end
kill -TERM "$b"; wait "$b" 2>/dev/null
python3 scripts/m7/ops/sweep_report.py "$tag" | tee -a out/logs/manual_sweep_steady.log

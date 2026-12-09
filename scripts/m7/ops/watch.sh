#!/usr/bin/env bash
# Mac-side watcher for a box phase (run babysitting, not part of the pipeline). Every POLL s it runs the box's
# health.py (one SSH round trip) and prints ONE line, then exits, when something needs a look:
#   a step finished · a manual step is waiting (also one already waiting at arm time) · the box idles at a manual step (GPU <= 5%, no job) for IDLE_S ·
#   the runner failed/fused/stalled or is gone · a policy stop · a NEW health alert (health.py: vLLM/embedder down,
#   run errors, judge failures, policy-like log lines, dead lanes, no tokens, disk, GPU temp, Drive sync, fuse 80%,
#   tmux gone) · credit < CREDIT_RESERVE + 1 · box unreachable 5 polls · MAX_S elapsed (heartbeat, re-reports
#   standing alerts). At each credit read it also writes the guard's deadline to the box (out/.deadline):
#   now + (credit - CREDIT_RESERVE) / price, so a top-up moves it without re-arming the guard (plan 23).
# Alerts already present when it is armed don't wake again (no wake loops); the heartbeat repeats them.
# Every exit line is also appended to docs/finetuning_logs.md (Tracker events). Costs no tokens while it loops.
#   watch.sh PHASE        env: NOTIFY=1 (0: no phone push) NOTIFY_PY POLL=60 MAX_S=1800 IDLE_S=300 SSH_PORT=22 SSH_HOST=root@box.example SSH=ssh M7_ROOT VASTAI (the Mac CLI)
set -u
phase=${1:?phase}; POLL=${POLL:-60}; MAX_S=${MAX_S:-1800}; IDLE_S=${IDLE_S:-300}
cd "$(dirname "$0")/../../.."   # repo root
B=("${SSH:-ssh}" -o BatchMode=yes -o ConnectTimeout=20 -p "${SSH_PORT:-22}" "${SSH_HOST:-root@box.example}")
H=${M7_ROOT:-/workspace/pokesage}/scripts/m7/ops/health.py
RES=$(sed -n 's/^CREDIT_RESERVE=\${CREDIT_RESERVE:-\(.*\)}$/\1/p' scripts/m7/env.sh)   # one source: env.sh
RES=${CREDIT_RESERVE:-${RES:-1.0}}

emit() {
  echo "$1"
  case $1 in "MANUAL STEP WAITING"*|*decision-wait*)   # plan 51 (F79): the box needs you; it stops itself at 90 min
    [ "${NOTIFY:-1}" = 0 ] || "${NOTIFY_PY:-.venv/bin/python}" -c 'import sys; sys.path.insert(0, "scripts/m7")
import deal_watch as d; d.notify("M7 needs you", sys.argv[1])' "$1" >/dev/null 2>&1 ;;
  esac
  printf '%s | %s\n' "$(TZ=Asia/Kolkata date '+%F %H:%M')" "$1" | python3 scripts/m7/ops/logmd.py events 2>/dev/null
  exit 0
}
get() { sed -n "s/^$1 //p" <<<"$snap" | head -1; }

start=$(date +%s); fails=0; dead=0; n=0; done0=; wait0=; idle_since=; alerts0=; c=
while :; do
  n=$((n + 1))
  snap=$("${B[@]}" "if [ -f $H ]; then python3 $H $phase; else echo 'CUR no-health-script'; fi" 2>/dev/null)
  if [ -z "$snap" ]; then
    fails=$((fails + 1)); [ $fails -ge 5 ] && emit "BOX UNREACHABLE for $fails polls"
    sleep "$POLL"; continue
  fi
  fails=0
  cur=$(get CUR); d=$(get DONE); w=$(get WAIT); st=$(get STATUS); alerts=$(sed -n 's/^ALERT //p' <<<"$snap")
  [ "$cur" = no-health-script ] && emit "health.py missing on the box: the bundle is older than scripts/m7/ops (rebuild it)"
  # wait0 stays empty: a step already waiting when the watcher is armed wakes at once (2026-11-24: step 03 idled 14 min)
  [ $n -eq 1 ] && { done0=$d; alerts0=$alerts; }
  [ -n "$(get POLICY)" ] && emit "POLICY_STOP on the box | $st"
  case "$cur $st" in *FAILED*|*FUSE*|*STALL*) emit "RUNNER PROBLEM: $cur | $st" ;; esac
  new=$(awk 'NR == FNR { seen[$1]; next } NF && !($1 in seen)' <(printf '%s\n' "$alerts0") <(printf '%s\n' "$alerts") | paste -sd ';' -)
  [ -n "$new" ] && emit "HEALTH ALERT: $new | $st"
  [ "$w" != "$wait0" ] && [ -n "$w" ] && emit "MANUAL STEP WAITING: $w | $st"
  [ "$d" != "$done0" ] && emit "STEP DONE: $(get LAST) ($d done) | $st"
  # idle at a manual step: the runner has exited, so its STALL check can't see it (Phase 1 step 05 idled ≈ 10 min)
  g=$(get GPU); if [ -n "$w" ] && [ "${g:-0}" -le 5 ] 2>/dev/null && [ "$(get JOB)" = 0 ]; then
    idle_since=${idle_since:-$(date +%s)}
    [ $(( $(date +%s) - idle_since )) -ge "$IDLE_S" ] && emit "BOX IDLE at manual step $w for $(( ($(date +%s) - idle_since) / 60 )) min (GPU ${g}%, no job) | $st"
  else idle_since=; fi
  if [ "$(get ALIVE)" = no ] && [ -z "$w" ] && [ "$(get JOB)" = 0 ]; then   # a manual job (e.g. a time-boxed sweep) counts as alive
    dead=$((dead + 1)); [ $dead -ge 2 ] && emit "RUNNER NOT RUNNING (no manual step waiting): $cur | $st"
  else dead=0; fi
  if [ $((n % 5)) -eq 1 ]; then   # credit from the Mac every 5 polls (the account key never goes to the box)
    c=$(${VASTAI:-.venv/bin/vastai} show user --raw 2>/dev/null | python3 -c 'import json,sys; print("%.2f" % json.load(sys.stdin)["credit"])' 2>/dev/null)
    if [ -n "$c" ]; then
      dl=$(${VASTAI:-.venv/bin/vastai} show instances --raw 2>/dev/null | python3 -c 'import json, sys, time
i = json.load(sys.stdin); print(int(time.time() + (float(sys.argv[1]) - float(sys.argv[2])) / i[0]["dph_total"] * 3600))' "$c" "$RES" 2>/dev/null)
      [ -n "$dl" ] && "${B[@]}" "echo $dl > ${M7_ROOT:-/workspace/pokesage}/out/.deadline" >/dev/null 2>&1
      awk -v c="$c" -v r="$RES" 'BEGIN { exit !(c < r + 1) }' && emit "CREDIT LOW: \$$c | $st"
    fi
  fi
  [ $(( $(date +%s) - start )) -ge "$MAX_S" ] && emit "HEARTBEAT: $cur, $d steps done, $(get USED_H) h used | $st | credit \$${c:-?}${alerts:+ | standing alerts: $(paste -sd ';' - <<<"$alerts")}"
  sleep "$POLL"
done

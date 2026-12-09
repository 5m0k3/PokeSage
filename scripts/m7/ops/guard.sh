#!/usr/bin/env bash
# Box-side dead-man switch (user, 2026-11-22: if the laptop closes, the phase must end smoothly within a time limit and
# lose nothing valuable). Start it from the m7 tmux shell, which holds the Drive secrets end-phase needs:
#   nohup bash scripts/m7/ops/guard.sh DEADLINE_EPOCH >> out/logs/guard.log 2>&1 &
# Every 60 s. The operator counts as present while the Mac watcher polls (health.py touches out/.operator_seen).
#   - operator away >= DEADMAN_S (45 min) and nothing running (no runner, no step job)  -> end-phase
#   - operator away >= DEADMAN_S and the status line says STALL                          -> end-phase
#   - the deadline passed (credit - CREDIT_RESERVE at the box's price)                 -> end-phase, whatever runs
#   - a decision unanswered, or a manual stop unresolved, for WAIT_FUSE_S (90 min), even with the operator present
#     -> end-phase with END_ACTION=stop: GPU billing ends, the disk and its state stay (plan 51, F79)
# The deadline is out/.deadline, rewritten by the Mac watcher at each credit read, so a top-up moves it (plan 23);
# DEADLINE_EPOCH (argv) holds until that file has an epoch, and the last good value holds if it turns garbage.
# A step that is still working is left to finish (base-dev runs straight into its own end_phase step). end-phase =
# stop servers and lanes, gzip traces, copy to Drive, check every copy, then destroy (END_ACTION); a failed copy
# leaves the box up, so nothing on it is lost. Benchmark runs and training resume from Drive on the next host.
# Env: M7_ROOT (/workspace/pokesage), M7_WS (/workspace), DEADMAN_S (2700), WAIT_FUSE_S (5400), SLEEP_S (60), RETRY_S (300),
#      ONCE=1 (one check, for tests)
set -u
cd "${M7_ROOT:-/workspace/pokesage}"
WS=${M7_WS:-/workspace}
deadline=${1:?deadline epoch}; DEADMAN_S=${DEADMAN_S:-2700}; WAIT_FUSE_S=${WAIT_FUSE_S:-5400}
waited() {   # seconds the box has waited for a human or the Mac (0 if not waiting): an unanswered decision, or the
  # current phase's manual stop when it is the newest file in that phase's state (mark deletes .wait and adds a marker)
  local w best=0 p f
  for w in out/decisions/*.want; do
    [ -f "$w" ] && [ ! -f "${w%.want}.json" ] && best=$(( now - $(stat -c %Y "$w") > best ? now - $(stat -c %Y "$w") : best ))
  done
  p=$(sed -n 's/^p\([0-9]*\) idle$/\1/p' state/current 2>/dev/null)
  if [ -n "$p" ] && [ "$runner" = 0 ]; then
    f=$(ls -t "state/$p" 2>/dev/null | head -1)
    [[ $f == *.wait ]] && best=$(( now - $(stat -c %Y "state/$p/$f") > best ? now - $(stat -c %Y "state/$p/$f") : best ))
  fi
  echo "$best"
}
echo "$(date -u +%FT%TZ) guard armed: deadline $(date -u -d "@$deadline" +%FT%TZ), dead-man ${DEADMAN_S}s"
while :; do
  now=$(date +%s)
  f=$(cat out/.deadline 2>/dev/null)
  if [[ $f =~ ^[0-9]{9,11}$ ]] && [ "$f" != "$deadline" ]; then
    deadline=$f; echo "$(date -u +%FT%TZ) deadline now $(date -u -d "@$deadline" +%FT%TZ) (out/.deadline, from the credit)"
  fi
  seen=$(stat -c %Y out/.operator_seen 2>/dev/null || echo "$now")
  away=$((now - seen))
  runner=$(pgrep -f 'm7/(setup|m7)[.]sh' >/dev/null && echo 1 || echo 0)
  job=$(pgrep -f 'm7/op[s]/[^gwh]|pokesage[.](llm[.]check|eval|finetune)|m7/(serve|bench)[.]sh' >/dev/null && echo 1 || echo 0)
  why=; act=   # empty: end-phase keeps its own END_ACTION (destroy by default)
  [ "$now" -ge "$deadline" ] && why="deadline reached (credit margin)"
  if [ -z "$why" ] && [ "$(waited)" -ge "$WAIT_FUSE_S" ]; then
    why="waiting for a decision $(( $(waited) / 60 )) min (the phone was told at 30 min)"; act=stop
  fi
  if [ -z "$why" ] && [ "$away" -ge "$DEADMAN_S" ] && [ "$(waited)" = 0 ]; then   # a pending wait is the fuse's (stop, not destroy): R8 2026-12-03
    [ "$runner$job" = 00 ] && why="operator away $((away / 60)) min and nothing running"
    tail -1 out/logs/status.log 2>/dev/null | grep -q STALL && why="operator away $((away / 60)) min and the step is stalled"
  fi
  if [ -n "$why" ]; then
    echo "$(date -u +%FT%TZ) ENDING PHASE: $why"
    cp -f "$WS/setup.log" "$WS/runner.log" out/logs/ 2>/dev/null   # efficiency logs travel with out/
    pkill -f 'm7/(m7|bench)[.]sh'; pkill -f 'pokesage[.](eval run|llm[.]check)'; sleep 5   # runs resume later
    for try in 1 2 3; do
      env ${act:+END_ACTION=$act} scripts/m7/m7.sh end-phase && { echo "$(date -u +%FT%TZ) end-phase done (try $try)"; exit 0; }
      echo "$(date -u +%FT%TZ) end-phase failed (try $try); box kept up so nothing is lost"; sleep "${RETRY_S:-300}"
    done
    exit 1
  fi
  [ -n "${ONCE:-}" ] && exit 0
  sleep "${SLEEP_S:-60}"
done

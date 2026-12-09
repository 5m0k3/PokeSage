#!/usr/bin/env bash
# Mac-side grading loop for a box phase (plan 46 §6, plan 48; GRADE_LANE=mac: the judge key never goes to the box). Every
# POLL s it reads the box's out/runs.done and runs.map, copies every newly finished run of this phase's matrices
# (results.jsonl + manifest.json, all in one tar) into the Mac's runs/<id>/, grades each with `eval grade` (the pinned
# pokesage-judge), and lists it in logs/mac_grade/<phase>.graded once no row is left ungraded (a failed pass is retried
# next poll). Smoke and sweep runs are skipped, as grade.sh does. A box that can't be reached (gone after end-phase, or
# the proxy down) is read from Drive's copy instead ($M7_DRIVE/phase: runs.done/runs.map, runs/<id>/).
# R8 decisions: each poll, every out/decisions/NAME.want without its NAME.json is answered by `rules decide` once its runs
#   are graded (exit 4 = not yet), and the answer is copied back to the box, which is waiting on it (m7.sh decide).
# End: phase 7 once the 12 base-v3 runs are graded (`rules baseline` -> data/eval/v3/baseline.json); phases 8 and 9 once
#   the box has run end-phase and every finished run is graded: the pass rule (roadmap §4) -> data/eval/v3/r<phase>_pass.json
#   (R8: each candidate on dev vs R7's base; R9: the pick vs base on test, once).
# First a judge preflight (one short call): an endpoint that is gone (F34, Morph 2026-11-30) alerts at start, not at hour 10.
# Quiet (memory quiet-monitors): progress goes to logs/mac_grade.log; only alerts, decisions and the end line are printed,
# and pushed by ntfy (deal_watch.notify) unless NOTIFY=0. caffeinate keeps the Mac awake while it runs (it slept in Phase 2).
#   mac_grade.sh 7|8|9|12|13   env: POLL=120 MAX_S (12 h; 48 h for 8 and 9) GRADE_WORKERS=16 PY M7_ROOT M7_DRIVE SSH_PORT SSH_HOST
#                        SSH, MAC_ROOT (tests: where runs/, data/ and logs/ are; default the repo)
set -u -o pipefail
phase=${1:?phase}
case $phase in
  7) keys='^base-v3[|]' ;;   # [|]: awk -v would read \| as an alternation
  8) keys='^(tripwire|probe|s2-sanity|v3-dev-w1|v3-dev-w2|cache-ab)(/[^|]*)?[|]' ;;
  9) keys='^v3-test[|]' ;;
  12) keys='^r12-[^|]*[|]' ;;   # R12 (plan 55): every r12-* matrix (any TAG); smoke runs are not graded
  13) keys='^r13-[^|]*[|]' ;;   # R13 (plan 57)
  *) echo "mac_grade.sh: phase 7, 8, 9, 12 or 13" >&2; exit 1 ;;
esac
S=$(cd "$(dirname "$0")" && pwd)
cd "${MAC_ROOT:-$S/../..}"
POLL=${POLL:-120}; PY=${PY:-$S/../../.venv/bin/python}; R=${M7_ROOT:-/workspace/pokesage}; DRIVE=${M7_DRIVE:-gdrive:Pokesage/Files}
L=logs/mac_grade; mkdir -p "$L"; graded=$L/$phase.graded; touch "$graded"
log() { echo "$(date -u +%FT%TZ) $*" >> logs/mac_grade.log; }
say() {   # one line to the chat (stdout), the log and the phone
  echo "$1"; log "$1"
  [ "${NOTIFY:-1}" = 0 ] || "$PY" -c 'import sys; sys.path.insert(0, sys.argv[2]); import deal_watch as d; d.notify("M7 grading", sys.argv[1])' "$1" "$S" >/dev/null 2>&1
}
command -v caffeinate >/dev/null && { caffeinate -ims -w $$ & }

# 1. judge preflight
if ! "$PY" -c 'from pokesage.llm.client import get_client
r = get_client("pokesage-judge").chat([{"role": "user", "content": "Reply with the single word: ok"}], node="preflight")
assert r.text.strip(), "empty reply"' >> logs/mac_grade.log 2>&1; then
  say "MAC GRADE ALERT: judge preflight failed (pokesage-judge; see logs/mac_grade.log). Nothing graded."
  exit 1
fi
log "phase $phase: judge preflight ok"

ungraded() { "$PY" -c 'import sys; from pathlib import Path; from pokesage.eval import rules
rules.correct(rules.load(Path(sys.argv[1])))' "$1" 2>/dev/null; }   # exit 0 = every row graded (or errored)
section() { awk -v h="$1" '$0 == h { s = 1; next } /^---/ { s = 0 } s' <<<"$snap"; }

snapshot() {   # sets snap and src: the box's view, or Drive's once the box can't be reached
  src=box
  snap=$(bash "$S/ops/box.sh" "cd $R || exit 1; echo ---DONE---; cat out/runs.done 2>/dev/null; echo ---MAP---; cat out/runs.map 2>/dev/null
for w in out/decisions/*.want; do [ -f \"\$w\" ] && [ ! -f \"\${w%.want}.json\" ] && echo \"---WANT \$(basename \"\$w\" .want)\" && cat \"\$w\"; done
ls state/$phase 2>/dev/null | grep -q end_phase && echo ---ENDED---; true") && return 0
  src=drive
  snap=$(echo ---DONE---; rclone cat "$DRIVE/phase/out/runs.done" 2>/dev/null; echo ---MAP---
         rclone cat "$DRIVE/phase/out/runs.map" 2>/dev/null || exit 1
         rclone lsf "$DRIVE/phase/state/$phase" 2>/dev/null | grep -q end_phase && echo ---ENDED---; true)
}

fetch() {   # ID...: results + manifest of each run; one tar from the box, Drive for what the box couldn't give
  local id f=()
  for id in "$@"; do f+=("runs/$id/results.jsonl" "runs/$id/manifest.json"); done
  [ "$src" = box ] && bash "$S/ops/box.sh" "tar -C $R -cf - ${f[*]}" | tar -xf - -C . 2>/dev/null && return 0
  for id in "$@"; do
    rclone copy "$DRIVE/phase/runs/$id" "runs/$id" --include results.jsonl --include manifest.json >> logs/mac_grade.log 2>&1 ||
      log "$id: copy failed (box and Drive), retried next poll"
  done
}

answer() {   # NAME: apply the rule the box asked for and send the answer back
  local n=$1 rc
  section "---WANT $n" > "$L/$n.want"
  "$PY" -m pokesage.eval.rules decide "$L/$n.want" "$L/$phase.runs.map" runs --base data/eval/v3/baseline.json \
    --out "$L/$n.json" >> logs/mac_grade.log 2>&1; rc=$?
  if [ $rc -eq 4 ]; then log "decision $n: runs not graded yet"; return 0; fi
  if [ $rc -ne 0 ]; then
    [ -f "$L/$n.failed" ] || say "MAC GRADE ALERT: rules decide $n failed (rc $rc; logs/mac_grade.log). The box is waiting on it."
    touch "$L/$n.failed"; return 0
  fi
  if bash "$S/ops/box.sh" -i "cat > $R/out/decisions/$n.json.tmp && mv $R/out/decisions/$n.json.tmp $R/out/decisions/$n.json" < "$L/$n.json"; then
    # R13's best13 is the user's pick (plan 57): the Mac's answer is a report that holds the box at 10_best until then
    if [ "$n" = best13 ]; then say "R13 DECISION NEEDED best13: the user picks fp8mtp or bf16mtp; report $L/$n.json"
    else say "R$phase DECISION $n: $(tail -1 logs/mac_grade.log)"; fi
  else
    log "decision $n: copy to the box failed, retried next poll"
  fi
}

final() {   # phases 8/9: the pass rule over the phase's dev or test runs -> data/eval/v3/r<phase>_pass.json
  local m models
  if [ "$phase" = 8 ]; then m='["v3-dev-w1", "v3-dev-w2"], "split": "dev3"'; else m='["v3-test"], "split": "test3", "base": "matrix"'; fi
  models=$(awk -F'\t' -v p="^(v3-dev-w1|v3-test)[|]" '$1 ~ p { split($1, k, "|"); split(k[2], f, " "); if (f[4] != "base") print f[4] }' \
           "$L/$phase.runs.map" | awk '!s[$0]++ { printf "%s\"%s\": \"%s\"", (n++ ? ", " : ""), $0, $0 }')
  printf '{"rule": "pass", "matrices": %s, "models": {%s}}\n' "$m" "$models" > "$L/pass.want"
  "$PY" -m pokesage.eval.rules decide "$L/pass.want" "$L/$phase.runs.map" runs --base data/eval/v3/baseline.json \
    --out "data/eval/v3/r${phase}_pass.json" >> logs/mac_grade.log 2>&1 || return 1
  "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1]))["pass"]
print("; ".join(m + (": PASS" if r["pass"] else ": no pass") for m, r in d.items()))' "data/eval/v3/r${phase}_pass.json"
}

maxs=${MAX_S:-$([ "$phase" = 7 ] && echo 43200 || echo 172800)}   # R8 is 19-29 h of box time
end=$(( $(date +%s) + maxs )) fails=0
while [ "$(date +%s)" -lt "$end" ]; do
  if ! snapshot; then
    fails=$((fails + 1)); [ $fails -ge 5 ] && { say "MAC GRADE ALERT: neither the box nor Drive answered for $fails polls"; fails=0; }
    sleep "$POLL"; continue
  fi
  fails=0
  map=$(section ---MAP---)
  printf '%s\n' "$map" > "$L/$phase.runs.map"
  # only this phase's matrices: a fresh host restores earlier phases' runs from Drive, and copying those would
  # overwrite the Mac's own copies (R7 2026-12-01: 107 Phase 1-2 runs)
  new=()
  for id in $(section ---DONE---); do
    grep -qx "$id" "$graded" && continue
    awk -F'\t' -v i="$id" -v k="$keys" '$2 == i && $1 ~ k { f = 1 } END { exit !f }' <<<"$map" && new+=("$id")
  done
  if [ ${#new[@]} -gt 0 ]; then
    mkdir -p "${new[@]/#/runs/}"
    fetch "${new[@]}"
    for id in "${new[@]}"; do
      [ -s "runs/$id/results.jsonl" ] || continue
      if "$PY" -m pokesage.eval grade "runs/$id" --workers "${GRADE_WORKERS:-16}" >> logs/mac_grade.log 2>&1 && ungraded "runs/$id"; then
        echo "$id" >> "$graded"; log "$id graded"
      else
        log "$id: rows still ungraded, retried next poll"
      fi
    done
  fi
  if [ "$src" = box ]; then
    for n in $(sed -n 's/^---WANT //p' <<<"$snap"); do answer "$n"; done
  fi
  if [ "$phase" = 7 ]; then
    want=$(awk -F'\t' '$1 ~ /^base-v3\|/ { print $2 }' <<<"$map")
    if [ "$(grep -c . <<<"$want")" -eq 12 ] && ! grep -vxFf "$graded" <<<"$want" | grep -q .; then
      if "$PY" -m pokesage.eval.rules baseline "$L/7.runs.map" runs --out data/eval/v3/baseline.json >> logs/mac_grade.log 2>&1; then
        say "R7 GRADING DONE: data/eval/v3/baseline.json written ($(grep '^F27' logs/mac_grade.log | tail -1))"
        exit 0
      fi
      say "MAC GRADE ALERT: rules baseline failed (logs/mac_grade.log)"; exit 1
    fi
  elif grep -qx -- ---ENDED--- <<<"$snap"; then
    left=$(for id in $(section ---DONE---); do awk -F'\t' -v i="$id" -v k="$keys" '$2 == i && $1 ~ k && $1 !~ /^(smoke|sweep)/ { print i }' <<<"$map"; done | grep -vxFf "$graded")
    if [ -z "$left" ]; then
      case $phase in 12|13) say "R$phase GRADING DONE: every r$phase run graded (no pass rule; python -m pokesage.eval r12)"; exit 0 ;; esac
      if res=$(final); then say "R$phase GRADING DONE: data/eval/v3/r${phase}_pass.json: $res"; exit 0; fi
      say "MAC GRADE ALERT: the pass rule failed (logs/mac_grade.log)"; exit 1
    fi
  fi
  sleep "$POLL"
done
say "MAC GRADE ALERT: MAX_S reached with runs still ungraded (logs/mac_grade.log)"
exit 1

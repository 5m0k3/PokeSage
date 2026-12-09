#!/usr/bin/env bash
# Runs a named matrix of `eval run --no-grade` concurrently against the local vLLM server (docs/gpu_runbook.md).
# Resumable: each row's run id is kept in $OUT/runs.map and every run is started with `--resume <id>`, so a rerun
# continues each run where it stopped; finished runs ($OUT/runs.done) are skipped. The grading lane (grade.sh) judges
# finished runs later, off the GPU's path.
#   bench.sh [--dry-run|--need] base-v3|pilot|presence|sweep|sweep-steady|base-dev|ft-dev|test-on|test-off|shuf-dev|e1-check|alpha-check|salvage|mlpo-check|final-check|smoke|render|gate|r12-*|r13-*
#          |cache-ab|tripwire|probe|s2-sanity|v3-dev-w1|v3-dev-w2|v3-test|r8   (R8/R9, plan 48: MODELS = the served adapters)
# Env: SMOKE_OF (smoke: the matrix whose rows it runs, 2 questions each); FT_DEV_MODEL (ft-dev's model, default ft-main)
#      and FT_DEV_AGENT_MODEL (its s2/s2a rows, default FT_DEV_MODEL; hyb:<adapter> = the hybrid, plan 29)
# Workers: one shared pool per matrix (user 2026-11-23, plan 26): at most 1.25 C questions in flight across all its runs
# (EVAL_SLOTS, pokesage/eval/runner.py slot()), each run with threads = its questions (capped at the pool), so a run that
# finishes hands its share to the rest; Phase 1's per-run split starved the thinking-off runs for ~1 h.
# Env: C (the server's --max-num-seqs), WORKERS (threads per run instead), TAG (separates repeats of one
# matrix, e.g. the C sweep), ONLY_MODEL (merged mode: the rows of the one model being served), ONLY_SYS (one system's rows), PRESENCE_ON/OFF,
# BENCH_PAR (at most this many runs at once; default all: a low-RAM machine, e.g. the fake-box rehearsal, ~1 GB per
# run measured), M7_LIMIT (every run stops after this many questions: a quick rehearsal of the whole process),
# BENCH_STAGGER_S (2: seconds between launches).
set -euo pipefail
. "$(dirname "$0")/env.sh"
dry=; [ "${1:-}" = --dry-run ] && { dry=1; shift; }
need=; [ "${1:-}" = --need ] && { need=1; shift; }   # --need: print the matrix's output tokens (verdicts.py ETA)
matrix=${1:?usage: bench.sh [--dry-run] MATRIX}

# One row per run: system split thinking(on|off) model(base|ft-main|ft-shuf) [more eval-run args]. S2 rows come first:
# S2 makes ~6 calls per question, so it decides when the matrix ends.
rows() {
  local four="s2 s2a naive_rag s0" s t m a p=data/synth/c/final/probe.jsonl i=data/synth/c/final/probe_ids r=data/eval/v3/r12_ids
  case $1 in
    pilot)    for s in $four; do echo "$s dev on base --pilot"; done ;;
    presence) for s in s2 s2a; do for t in on off; do echo "$s dev $t base --pilot"; done; done ;;
    sweep)    for s in $four; do echo "$s dev on base --limit 40"; done ;;
    # time-boxed sweep (Phase 1, 2026-11-22): full dev, stopped by its caller after a measurement window
    sweep-steady) for s in $four; do echo "$s dev on base"; done ;;
    base-dev|ft-dev)
      m=base; [ "$1" = ft-dev ] && m=${FT_DEV_MODEL:-ft-main}
      a=$m; [ "$1" = ft-dev ] && a=${FT_DEV_AGENT_MODEL:-$m}   # the tool-using systems may run the hybrid (plan 29)
      printf '%s\n' "s2 dev on $a" "s2 dev off $a" "s2 out_of_scope on $a" "s2 adversarial on $a" \
        "s2a dev on $a" "s2a dev off $a" "s2a adversarial on $a" \
        "naive_rag dev on $m" "naive_rag dev off $m" "naive_rag adversarial on $m" \
        "naive_rag_slice dev on $m --ids data/eval/abstention_slice.jsonl" \
        "s0 dev on $m" "s0 dev off $m" "s0 adversarial on $m" ;;
    # R7 (plan 46): base on eval v3 dev, 4 systems x on/off, plus the probe runs R8's rules compare adapters against
    base-v3)
      printf '%s\n' "s2 dev3 on base" "s2 dev3 off base" "s2 $p on base --ids $i/s2.txt" \
        "s2a dev3 on base" "s2a dev3 off base" "s2a $p on base" \
        "naive_rag dev3 on base" "naive_rag dev3 off base" "naive_rag $p on base --ids $i/naive_rag.txt" \
        "s0 dev3 on base" "s0 dev3 off base" "s0 $p on base --ids $i/s0.txt" ;;
    # R8 / R9 (plan 46 §6, plan 48): MODELS = the served adapter names (m7.sh rbench); S2 rows first, no base rows but
    # cache-ab's (E27: R7's cache config vs the levers, on base, before training) and v3-test's
    cache-ab) printf '%s\n' "s2 $p on base --ids $i/s2.txt" "s2a $p on base --ids $i/tripwire.txt" ;;
    tripwire) for m in $MODELS; do echo "s2a $p on $m --ids $i/tripwire.txt"; done ;;
    probe)    for s in "s2a $p" "naive_rag $p" "s0 $p"; do for m in $MODELS; do
                case $s in s2a*) echo "$s on $m" ;; *) echo "$s on $m --ids $i/${s%% *}.txt" ;; esac; done; done ;;
    s2-sanity) for m in $MODELS; do echo "s2 $p on $m --ids $i/s2.txt"; done ;;
    v3-dev-w1) for s in "s2 off" "s2a on" "s2a off" "naive_rag on" "naive_rag off" "s0 on" "s0 off"; do
                 for m in $MODELS; do echo "${s% *} dev3 ${s#* } $m"; done; done ;;   # all but S2 on (futility first)
    v3-dev-w2) for m in $MODELS; do echo "s2 dev3 on $m"; done ;;
    v3-test)  for s in $four; do for t in on off; do for m in base $MODELS; do echo "$s test3 $t $m"; done; done; done ;;
    r8)       for s in tripwire probe s2-sanity v3-dev-w1 v3-dev-w2; do rows $s; done | awk '!seen[$0]++' ;;   # R8's smoke
    test-on|test-off) for s in $four; do for m in base ft-main; do echo "$s test ${1#test-} $m"; done; done ;;
    shuf-dev) for s in s0 naive_rag; do echo "$s dev on ft-shuf"; done ;;
    e1-check) for t in on off; do echo "s0 dev $t ft-e1"; done ;;   # Phase 2 experiment B: epoch_1 vs final (user 2026-11-24)
    alpha-check) for t in "s2a dev on" "s0 dev on" "s0 dev off"; do for m in ft-a32 ft-a24 ft-a16; do echo "$t $m"; done; done ;;   # Phase 2 α check (plan 28)
    salvage) printf '%s\n' "s2a dev on hyb:ft-a32" "s2a dev on ft-a12" "s2a dev on ft-a8" "s2a dev on ft-mlp" "naive_rag dev on ft-a32"
      for t in on off; do for m in ft-a12 ft-a8 ft-mlp; do echo "s0 dev $t $m"; done; done ;;   # Phase 2 salvage (plan 29)
    mlpo-check) for t in "s2a dev on" "s0 dev on"; do for m in ft-mlpo ft-mlpo16; do echo "$t $m"; done; done ;;   # MLP-only retrain (plan 29 Task 6)
    final-check) for t in "s2a dev on" "s0 dev on" "s0 dev off"; do for m in ft-r16a8 ft-r16b8 ft-mlp16 ft-r16b450; do echo "$t $m"; done; done ;;   # user 2026-11-25
    # Phase 2 manual steps (ops/p2steps.sh writes the ids files; served LoRA names win/split and ft-main)
    render) for m in win split; do echo "s0 dev on $m --ids data/eval/p2_render_ids.jsonl"; done ;;
    gate) for s in naive_rag s2a; do echo "$s dev on ft-main --ids data/eval/p2_gate_ids.jsonl"; done ;;
    # 2 rows of every row matrix SMOKE_OF will run, on what it will be served (plan 22): every request shape meets the
    # real server in minutes, before hours of runs (2026-11-22: S2a's 400s surfaced 2 h into the rental)
    # R12 (plan 55): MODELS = the boot's served name(s); ids fixed before renting (temp_files/scripts/r12/pick_ids.py).
    # think values: on-cap (thinking_token_budget, R12_CAPS), on-rp / on-c / on-rpc (S2 nodes thinking off), off0 (greedy)
    r12-smoke) printf '%s\n' "s0 dev3 on base" "s2a dev3 on-cap base" "s2 dev3 on-rpc base" "s0 dev3 off0 base" ;;
    r12-c1)   for m in $MODELS; do for s in "s2 on" "s2a on" "s0 on" "naive_rag off"; do
                echo "${s% *} dev3 ${s#* } $m --ids $r/c1.txt"; done; done ;;   # one user: run with c1() (m7.sh)
    r12-conc) for m in $MODELS; do echo "s2a dev3 on $m --ids $r/conc.txt"; done ;;   # once per C (TAG c<C>)
    r12-cap-pre) printf '%s\n' "s2a dev3 on-cap base --ids $r/c1.txt" "s0 dev3 on-cap base --ids $r/c1.txt" ;;
    r12-cap)  case ${CAP:?CAP=all|lite|skip: 08_cap_pre decides} in all) t="s2 s2a naive_rag s0" ;; lite) t="naive_rag s0" ;; *) t= ;; esac
              for s in $t; do echo "$s dev3 on-cap base"; done ;;
    r12-parity) for m in $MODELS; do echo "s0 dev3 off0 $m --ids $r/parity.txt"; done ;;
    r12-gate5) echo "s0 dev3 on ft-p2mlp16" ;;   # Phase 2's MLP half, α 16 (ft-mlp16 then; not an R8 adapter name)
    r12-q|r12-ties) for m in $MODELS; do for s in s2a naive_rag s0; do echo "$s dev3 on $m"; done; done ;;
    r12-nodes) for m in $MODELS; do for t in on-rp on-c on-rpc; do echo "s2 dev3 $t $m"; done; done ;;
    r12-mtp)  for m in $MODELS; do for s in s2a s0; do echo "$s dev3 on $m --limit 100"; done; done ;;
    # R13 (plan 57): MODELS = the stack's served name (ft-fp8mtp, ft-fp8 or ft-bf16mtp). c1: every cell + S3-rpc, one
    # user; on3 first (the user's FP8-vs-BF16 decision needs them), then rpc, then rest = S2-on and the off cells
    r13-c1)   for m in $MODELS; do for s in "s2 on" "s2 on-rpc" "s2a on" "s0 on" "naive_rag on" "s2 off" "s2a off" "s0 off" \
                "naive_rag off"; do echo "${s% *} dev3 ${s#* } $m --ids $r/c1.txt"; done; done ;;
    r13-on3)  for m in $MODELS; do for s in s2a naive_rag s0; do echo "$s dev3 on $m"; done; done ;;
    r13-rpc)  for m in $MODELS; do echo "s2 dev3 on-rpc $m"; done ;;
    r13-rest) for m in $MODELS; do echo "s2 dev3 on $m"; for s in s2 s2a naive_rag s0; do echo "$s dev3 off $m"; done; done ;;
    smoke) rows "${SMOKE_OF:?SMOKE_OF=<matrix> for bench.sh smoke}" | awk '{ print $0 " --limit 2" }' ;;
    *) echo "unknown matrix $1" >&2; return 1 ;;
  esac
}

# B's caps (R12, plan 55): the finetune's p90 reasoning tokens per call, thinking on, R8 traces (temp_files/scripts/r12/caps.py)
R12_CAPS="s0=1600 naive_rag=1250 s2a=330 s2=890"
agent() {   # the --agent JSON for thinking $1, model $2, system $3
  local j kv
  case $1 in
    on|on-*)   # the alias already holds the thinking-on sampling; only a presence decision changes it
      j='{"base":"pokesage-agent-vllm"'
      [ -n "${PRESENCE_ON:-}" ] && j+=",\"sampling\":{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"presence_penalty\":$PRESENCE_ON}"
      case $1 in
        on-cap) for kv in $R12_CAPS; do [ "${kv%%=*}" = "$3" ] && j+=",\"thinking_budget\":${kv#*=}"; done ;;
        on-rp)  j+=',"node_thinking":{"router":false,"planner":false}' ;;
        on-c)   j+=',"node_thinking":{"critic":false}' ;;
        on-rpc) j+=',"node_thinking":{"router":false,"planner":false,"critic":false}' ;;
      esac ;;
    off0) j='{"base":"pokesage-agent-vllm","thinking":false,"max_tokens":4096,"sampling":{"temperature":0}' ;;   # greedy (parity)
    *) j="{\"base\":\"pokesage-agent-vllm\",\"thinking\":false,\"max_tokens\":4096,\"sampling\":{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"presence_penalty\":${PRESENCE_OFF:-1.5}}" ;;
  esac
  case $2 in
    base) ;;
    hyb:*) j+=",\"compose_model\":\"${2#hyb:}\"" ;;   # hybrid: the base model searches, the adapter writes the answer
    *) j+=",\"model\":\"$2\"" ;;
  esac
  echo "$j}"
}

all=$(rows "$matrix")
[ -z "${ONLY_MODEL:-}" ] || all=$(awk -v m="$ONLY_MODEL" '$4 == m' <<<"$all")
[ -z "${ONLY_SYS:-}" ] || all=$(awk -v s="$ONLY_SYS" '$1 == s' <<<"$all")   # a subset keeps its matrix keys, so a later full run reuses it
n=$(grep -c . <<<"$all" || true)
[ "$n" -gt 0 ] || { echo "matrix $matrix has no rows${ONLY_MODEL:+ for $ONLY_MODEL}" >&2; exit 1; }
questions() {   # a run's questions: split $1 with extra args $2 (--pilot 20, --ids file, --limit, M7_LIMIT)
  local f="$ROOT/data/eval/$1.jsonl" q
  case $1 in */*) f=$ROOT/$1 ;; dev3|test3) f=$ROOT/data/eval/v3/${1%3}.jsonl ;; esac   # a file path runs as --dataset
  [[ " $2 " =~ " --ids "([^ ]+) ]] && f=$ROOT/${BASH_REMATCH[1]}
  q=$(wc -l < "$f" 2>/dev/null) || q=1
  [[ " $2 " == *" --pilot "* ]] && q=20   # data.pilot_ids: the 20-row pilot
  [[ " $2 " =~ " --limit "([0-9]+) ]] && [ "${BASH_REMATCH[1]}" -lt "$q" ] && q=${BASH_REMATCH[1]}
  [ -n "${M7_LIMIT:-}" ] && [ "$M7_LIMIT" -lt "$q" ] && q=$M7_LIMIT
  echo $(( q ))
}
need() {   # a run's output tokens: TOKENS_PER_Q[sys:think] x its questions (verdicts.py's ETA)
  local kv t= tk=${3%%-*}   # R12's on-cap / on-rp… count as on, off0 as off
  [ "$tk" = off0 ] && tk=off
  for kv in $TOKENS_PER_Q; do [ "${kv%%=*}" = "$1:$tk" ] && t=${kv#*=}; done
  [ -n "$t" ] || { echo "TOKENS_PER_Q has no $1:$3 (env.sh)" >&2; return 1; }
  echo $(( t * $(questions "$2" "$4") ))
}
total=0
while read -r sys split think model extra; do
  w=$(need "$sys" "$split" "$think" "$extra") || exit 1
  total=$(( total + w ))
done <<<"$all"
slots=$(( (125 * C + 99) / 100 ))
pool="$OUT/slots/$matrix${TAG:+-$TAG}:$slots"
[ -z "$need" ] || { echo "$total"; exit 0; }
[ -n "$dry" ] || mkdir -p "$LOGS"
cd "$ROOT"

pids=() ids=() fail=0
# Background jobs ignore Ctrl-C, so on INT/TERM stop the evals this bench.sh started (and only those): a leftover
# eval plus a rerun would be two writers on one results.jsonl.
trap 'for i in ${ids[@]+"${ids[@]}"}; do pkill -f -- "--resume $i " || true; done; exit 130' INT TERM
while read -r sys split think model extra; do
  q=$(questions "$split" "$extra")
  workers=${WORKERS:-$(( q < slots ? q : slots ))}
  key="$matrix${TAG:+/$TAG}|$sys $split $think $model${extra:+ $extra}"
  id=$(awk -F'\t' -v k="$key" '$1 == k { id = $2 } END { print id }' "$OUT/runs.map" 2>/dev/null || true)
  if [ -z "$id" ]; then
    id=$(date -u +%Y%m%dT%H%M%SZ)-$sys-$(od -An -N3 -tx1 /dev/urandom | tr -d ' \n')
    [ -n "$dry" ] || printf '%s\t%s\n' "$key" "$id" >> "$OUT/runs.map"
  fi
  grep -qx "$id" "$OUT/runs.done" 2>/dev/null && { echo "done $key ($id)"; continue; }
  # the JSON holds no single quote, so the line can be eval'd as printed
  src="--split $split"; [[ $split == */* ]] && src="--dataset $split"   # the probe is a non-eval file (eval data.dataset)
  line="EVAL_SLOTS=$pool $SERVE_PY -m pokesage.eval run --system $sys $src${extra:+ $extra}${M7_LIMIT:+ --limit $M7_LIMIT} --no-grade --max-error-share $MAX_ERR_SHARE --retrieval-config configs/retrieval_qwen.yaml --workers $workers --resume $id --agent '$(agent "$think" "$model" "$sys")'"
  if [ -n "$dry" ]; then echo "key $key"; echo "$line"; continue; fi
  if pgrep -f -- "--resume $id " >/dev/null; then
    echo "run $id is already running; stop it first (pkill -f -- '--resume $id '), then rerun" >&2
    fail=1; continue
  fi
  while [ "$(jobs -rp | wc -l)" -ge "${BENCH_PAR:-999}" ]; do sleep 1; done
  echo "start $key ($id)"
  (
    if eval "$line" < /dev/null >> "$LOGS/$id.log" 2>&1; then
      # the server flags this run met (R12, plan 55): bench.sh holds the server for its whole matrix
      [ -f "$OUT/vllm.args" ] && cp "$OUT/vllm.args" "runs/$id/vllm.args"
      [ -f "runs/$id/trace.jsonl" ] && gz "runs/$id/trace.jsonl"
      echo "$id" >> "$OUT/runs.done"
    else
      echo "run $id failed, see $LOGS/$id.log; rerun bench.sh $matrix to resume it" >&2
      exit 1
    fi
  ) &
  pids+=($!) ids+=("$id")
  sleep "${BENCH_STAGGER_S:-2}"   # keeps the launch order (S2 first) and staggers the imports
done <<<"$all"

for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || fail=1; done
policy_stop && { echo "POLICY STOP: data/synth/POLICY_STOP.md exists. Stop everything and report (CLAUDE.md)." >&2; exit 2; }
exit $fail

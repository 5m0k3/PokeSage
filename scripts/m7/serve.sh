#!/usr/bin/env bash
# Starts a server in the background and waits until it answers; a server already running with the same command is
# kept, so callers can ask for the server they need before every step (docs/gpu_runbook.md, roadmap §3).
#   serve.sh base | lora NAME=PATH... | merged NAME=PATH     the model on :8000 (one at a time)
#   serve.sh embedder | embedder-gpu                          Qwen3-Embedding on :8089 (CPU llama.cpp, or the GPU fallback)
#   serve.sh stop | stop-embedder
# Env (R12, plan 55): PER_REQ_METRICS=1, SPEC=mtp, QUANT=fp8, LORA_RANK (32).
# Env: C (--max-num-seqs), GPU_UTIL (0.90; 0.86 with the GPU embedder; auto = vLLM sizes the KV pool), PREFIX_CACHE
# (default 1 = on: Phase 1b's decision, +9.1% tok/s at C 48; 0 = off), PREFIX_MATCH_UNIT (unset = the block; E27 decides).
# VLLM_API_KEY is read by vLLM from the environment, so the key never appears in `ps` or in the logs.
set -euo pipefail
. "$(dirname "$0")/env.sh"
mkdir -p "$LOGS" "$OUT/pids"
mode=${1:?usage: serve.sh base|lora NAME=PATH...|merged NAME=PATH|embedder|embedder-gpu|stop|stop-embedder}
shift

stop() {
  local p port=8000; [ "$1" = embedder ] && port=8089
  # after a stop/restart of the instance the pid file is stale and its pid may belong to something else
  alive "$1" "--port $port" || { rm -f "$OUT/pids/$1.pid" "$OUT/$1.args"; return 0; }
  p=$(cat "$OUT/pids/$1.pid")
  # the whole process group (start() made the server its leader): a killed vLLM can leave VLLM::EngineCore holding the GPU
  kill -- -"$p" 2>/dev/null || kill "$p" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
  kill -9 -- -"$p" 2>/dev/null || kill -9 "$p" 2>/dev/null || true
  rm -f "$OUT/pids/$1.pid" "$OUT/$1.args"
}

models_ok() {   # PORT: vLLM on :8000 lists $WANT (the served model name); other servers pass
  [ "$1" != 8000 ] || [ -z "${WANT:-}" ] ||
    curl -sf -m 5 -H "Authorization: Bearer ${VLLM_API_KEY:-}" "http://127.0.0.1:$1/v1/models" | grep -q "\"id\": *\"$WANT\""   # real vLLM: compact JSON; the fake: spaced
}

start() {   # NAME PORT COMMAND...
  local name=$1 port=$2 url=http://127.0.0.1:$2/health pid; shift 2
  if [ "$(cat "$OUT/$name.args" 2>/dev/null)" = "$*" ] && alive "$name" "--port $port" && curl -sf -m 5 "$url" >/dev/null \
     && models_ok "$port"; then
    return 0
  fi
  stop "$name"
  echo "$*" > "$OUT/$name.args"
  echo "== $(date -u +%FT%TZ) $*" >> "$LOGS/$name.log"
  rm -f "$OUT/pids/$name.pid"
  # setsid: its own process group, so stop() reaches its children. The server writes its own pid: setsid forks when its
  # caller leads a process group, so $! was the exited wrapper (R13 2026-12-07: a false "vllm exited" at 05, and stop()
  # then missed the real server)
  setsid nohup bash -c 'echo $$ > "$0"; exec "$@"' "$OUT/pids/$name.pid" "$@" >> "$LOGS/$name.log" 2>&1 &
  local launcher=$! launched=
  for i in $(seq 1200); do   # 20 min: a cold start compiles CUDA graphs
    pid=$(cat "$OUT/pids/$name.pid" 2>/dev/null) || {   # the launch itself failed (e.g. no setsid): no pid ever comes
      # a forking setsid exits 0 at once; a failed launch exits non-zero (127: no setsid), so stop now, not after 30 s
      [ -n "$launched" ] || kill -0 "$launcher" 2>/dev/null || { wait "$launcher" && launched=1; } ||
        { echo "$name never started (launch failed); see $LOGS/$name.log" >&2; exit 1; }
      [ "$i" -lt 30 ] || { echo "$name never started (no pid after 30 s); see $LOGS/$name.log" >&2; exit 1; }
      sleep 1; continue; }
    kill -0 "$pid" 2>/dev/null || { echo "$name exited; see $LOGS/$name.log" >&2; exit 1; }
    # /health alone also answers from a stray server left on the port; the model list says it is the one asked for
    if curl -sf -m 5 "$url" >/dev/null; then
      models_ok "$port" && { echo "$name up: $*"; return 0; }
      echo "$name answers but does not serve ${WANT:-?} (a stray server, or a model/adapter that failed to load); see $LOGS/$name.log" >&2
      exit 1
    fi
    sleep 1
  done
  echo "$name not healthy after 20 min; see $LOGS/$name.log" >&2; exit 1
}

# vLLM >= 0.11 turns prefix caching on by default, so "off" must be said explicitly for the 1b comparison to mean anything
# default on: Phase 1b decided it (2026-11-22) and R7 ran with it from Drive's settings.env; with Drive emptied, a fresh
# R8/R9 host would have served without it (found in the R8 rehearsal, plan 48)
prefix=--no-enable-prefix-caching; [ "${PREFIX_CACHE:-1}" = 1 ] && prefix=--enable-prefix-caching
# --enable-prompt-tokens-details: every response says how many prompt tokens came from the prefix cache (plan 48).
# E27 (plan 48 §3) decides two cache levers: GPU_UTIL=auto leaves the KV pool to vLLM's own sizing (R7: 0.90 -> 692,713
# tokens), PREFIX_MATCH_UNIT lets a hit land inside the hybrid model's 576-token block
common=(--language-model-only --max-model-len "$MAX_MODEL_LEN" --reasoning-parser qwen3 --enable-auto-tool-choice
        --tool-call-parser qwen3_coder "$prefix" --max-num-seqs "$C" --enable-prompt-tokens-details --host 127.0.0.1 --port 8000)
[ "${GPU_UTIL:-0.90}" = auto ] || common+=(--gpu-memory-utilization "${GPU_UTIL:-0.90}")
[ -z "${PREFIX_MATCH_UNIT:-}" ] || common+=(--prefix-match-unit "$PREFIX_MATCH_UNIT")
# R12 (plan 55): measured per-request times in every response (vLLM refuses it with --disable-log-stats, never passed
# here), the model's own MTP head as a 1-token draft, FP8 weights quantized at load. Off unless asked for.
[ "${PER_REQ_METRICS:-0}" = 1 ] && common+=(--enable-per-request-metrics)
[ "${SPEC:-}" = mtp ] && common+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}')
[ -z "${QUANT:-}" ] || common+=(--quantization "$QUANT")
vllm=$ROOT/.venv-serve/bin/vllm
key() { : "${VLLM_API_KEY:?export VLLM_API_KEY first (docs/gpu_runbook.md, Secrets)}"; }

case $mode in
  base)   key; WANT=$BASE_MODEL; start vllm 8000 "$vllm" serve "$BASE_MODEL" --revision "$REVISION" "${common[@]}" ;;
  lora)   key; [ $# -ge 1 ] || { echo "lora needs NAME=PATH (e.g. ft-main=runs/finetune/main/final)" >&2; exit 1; }
          WANT=${1%%=*}
          start vllm 8000 "$vllm" serve "$BASE_MODEL" --revision "$REVISION" "${common[@]}" \
            --enable-lora --max-lora-rank "${LORA_RANK:-32}" --max-loras $# --lora-modules "$@" ;;
  merged) key; [ $# -eq 1 ] && [[ $1 == *=* ]] || { echo "merged needs NAME=PATH (e.g. ft-main=out/merged/main)" >&2; exit 1; }
          WANT=${1%%=*}
          start vllm 8000 "$vllm" serve "${1#*=}" --served-model-name "${1%%=*}" "${common[@]}" ;;
  embedder)
          start embedder 8089 env LD_LIBRARY_PATH="$TOOLS/llama" "$TOOLS/llama/llama-server" \
            -m "$TOOLS/$GGUF" --embedding --pooling last --threads 8 --host 127.0.0.1 --port 8089 ;;
  embedder-gpu)   # fallback (rule B3-15): the retriever sends no key, so this server runs without one
          start embedder 8089 env -u VLLM_API_KEY "$vllm" serve Qwen/Qwen3-Embedding-0.6B --runner pooling \
            --gpu-memory-utilization 0.06 --max-model-len 8192 --host 127.0.0.1 --port 8089 ;;
  stop)   stop vllm ;;
  stop-embedder) stop embedder ;;
  *) echo "unknown mode $mode" >&2; exit 1 ;;
esac

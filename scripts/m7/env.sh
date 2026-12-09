# Shared settings for scripts/m7/*.sh (sourced, not run). Model pins are read from configs/finetune.yaml so they
# live in one place; box decisions (C, prefix cache, LR, ...) live in $STATE/settings.env, written at the pause points.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${M7_OUT:-$ROOT/out}
STATE=${M7_STATE:-$ROOT/state}
LOGS=$OUT/logs
DRIVE=${M7_DRIVE:-gdrive:Pokesage/Files}   # rclone remote; the remote's token stays in rclone's own config

yaml_key() { awk -v k="$1" -F': *' '$1 == k { sub(/ *#.*/, "", $2); gsub(/"/, "", $2); print $2; exit }' \
  "$ROOT/configs/finetune.yaml"; }
BASE_MODEL=$(yaml_key base_model)
REVISION=$(yaml_key revision)
VLLM_VERSION=$(yaml_key vllm_version)

# S2a's largest prompt in the saved Qwen traces (49,891) + 16,384 thinking-on max_tokens, rounded up to a multiple of
# 8,192 (temp_files/scripts/m7/max_input_tokens.py, 2026-11-22).
MAX_MODEL_LEN=73728
# box hours per phase, estimates (Pause 1, 2026-11-23): Phase 1 took > 9 h over two hosts; Phase 2 = setup 0.5 + checks
# 0.3 + 2b 1.5 + 2c 1.5 + main 1-2 + gate 0.5 + smoke 0.2 + ft-dev 2-4.8 (shared pool) = 7.5-11.3 h; Phase 3 waits for
# FT's measured speed at Pause 2 (step 17 said 37 h decode-only at base speed). m7.sh's fuse and ops/health.py read this line
EST_H=(0 10 11 9 5 0 0 8 26 28 0 0 10 4)   # index = phase; 7 = R7 base benchmark (plan 46 §4: 5-7.5 h), 8 = R8 (17-26 h, plan 51), 9 = R9 (20-28 h), 12 = R12 (8.5-9.7 h, plan 55), 13 = R13 (2.2-3.4 h, plan 57)

LLAMA_TAG=b12110
LLAMA_TAR=llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz
LLAMA_URL=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/$LLAMA_TAR
LLAMA_SHA=368227edcc229be5f9bed16a2223d79b5e41d0ac2e19bcf5825e82291c060e55
GGUF=Qwen3-Embedding-0.6B-f16.gguf   # the file the chunk vectors were made with (temp_files/embed_bundle/embed.py)
GGUF_URL=https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/370f27d7550e0def9b39c1f16d3fbaa13aa67728/$GGUF
GGUF_SHA=421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340
NODE_VER=v20.20.2
NODE_SHA=df770b2a6f130ed8627c9782c988fda9669fa23898329a61a871e32f965e007d   # node-$NODE_VER-linux-x64.tar.xz
HF_HUB=huggingface_hub==2.4.0   # the serve lock's version, run through uvx before any venv exists
VASTAI=vastai==1.11.0
NET_PROBE_URL=https://files.pythonhosted.org/packages/8d/be/c0c8a845bf00552960d2f1f6a00b6ac9750fd312f55429c3e8c6c0e3aac4/torch-2.14.0-cp311-cp311-manylinux_2_28_x86_64.whl   # setup.sh F80 probe: the serve lock's torch, the biggest wheel
PYPI_IPS=${PYPI_IPS:-"151.101.0.223 151.101.64.223 151.101.128.223 151.101.192.223"}   # files.pythonhosted.org's Fastly addresses (R8, R13)
HOSTS_FILE=${HOSTS_FILE:-/etc/hosts}   # setup pins the fastest PyPI address here; the fake box points it at its own file
CONV1D_URL=https://huggingface.co/kernels-community/causal-conv1d/resolve/f2651e776f66069cdcf842840db637583def1223/build/torch211-cxx11-cu128-x86_64-linux   # locks/conv1d.txt
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # hours of mixed 1k-32k rows fragment the allocator
# FlashInfer's top-k/top-p sampler (vLLM's default). R7 ran vLLM's native sampler (=0) because its CUDA 12.1 image couldn't
# JIT FlashInfer's; R8/R9 use FlashInfer again, R7 not re-run (user, 2026-12-01; roadmap F35). setup.sh checks the image's
# nvcc and builds the kernel once, so a wrong image fails in seconds.
export VLLM_USE_FLASHINFER_SAMPLER=1

TOOLS=$ROOT/.m7tools            # llama.cpp, the GGUF, Node: box-only, never in the bundle
SERVE_PY=$ROOT/.venv-serve/bin/python
TRAIN_PY=$ROOT/.venv-train/bin/python
VLLM_URL=${VLLM_URL:-http://127.0.0.1:8000}   # a test may point it at a fake server
EMBED_URL=http://127.0.0.1:8089
PATH=$TOOLS/node/bin:$HOME/.local/bin:$PATH
# A 403 on the box fails its row instead of writing POLICY_STOP.md (user, 2026-11-22: nothing may interrupt a box run);
# health.py alerts the operator. The Mac never sources this file.
export POLICY_403=${POLICY_403:-error}
# A refusal by our own model fails its row too (user, 2026-11-23, Pause 1); a provider's content_filter still stops.
export POLICY_REFUSAL=${POLICY_REFUSAL:-error}

# Decisions made on the box (Phase 1b, 2b-2e, R8's decision files), as KEY=VALUE lines; a later line wins. Read, not
# sourced. A value the caller set wins (`C=32 serve.sh base`, presence()'s C / 2); a value that came from the file (or a
# default) follows the file, so m7.sh's load_settings before each step picks up a decision written mid-phase (plan 48).
# _M7F_<name> remembers what the file last set, so a child script tells an inherited file value from its caller's own.
load_settings() {
  [ -f "$STATE/settings.env" ] || return 0
  local k v f
  while IFS='=' read -r k v || [ -n "$k" ]; do   # || : a last line without a newline still counts
    [[ $k =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    f=_M7F_$k
    if [ -z "${!k+x}" ] || [ "${!k}" = "${!f-}" ] || ! [[ $(declare -p "$k" 2>/dev/null) =~ ^declare\ -[a-zA-Z]*x ]]; then
      export "$k=$v" "$f=$v"
    fi
  done < "$STATE/settings.env"
  return 0
}
load_settings
C=${C:-48}
CONV1D=${CONV1D:-off}   # after settings.env (E13 writes it there); on: training imports the causal-conv1d kernel (R8 E13 A/B: kept only at >= 1.15x tok/s, same loss)
# a run with more errored rows fails its step (exit 4) instead of counting as done. 0.10: healthy runs so far peaked at
# 1.6% (65 runs measured 2026-11-22, plan 22); the S2a 400 run and two no-server runs were at 100%
MAX_ERR_SHARE=${MAX_ERR_SHARE:-0.10}
# output tokens per question by system:thinking, base Qwen3.5-9B, measured in Japan's base-dev (2026-11-23, Pause 1;
# temp_files/scripts/m7/pause1_spq.py). Goodput (health.py) and the ETA (bench.sh --need) read them; workers come from
# the shared pool, not from these
TOKENS_PER_Q=${TOKENS_PER_Q:-"s2:on=15700 s2a:on=1700 s0:on=5700 naive_rag:on=3500 naive_rag_slice:on=4700 s2:off=1100 s2a:off=500 s0:off=280 naive_rag:off=170"}
# prompt tokens per question by system (base, thinking on; Phase 1/2 traces: S2a 66,007 over 4.2 turns, S2 33.4k p50,
# NaiveRAG 5.8k, S0 267; docs/FT_roadmap_v2.md §5). Goodput (health.py) counts them as work; thinking off reuses them (estimate)
PREFILL_PER_Q=${PREFILL_PER_Q:-"s2=33400 s2a=66000 naive_rag=5800 naive_rag_slice=5800 s0=270"}
# dollars kept back from the credit: the guard ends the phase when the rest would run out (user, 2026-11-22: was 1.50);
# the Mac watcher reads this line (CREDIT LOW fires at reserve + 1)
CREDIT_RESERVE=${CREDIT_RESERVE:-1.0}
LR=${LR:-1e-4}
RENDERING=${RENDERING:-all_on}
SERVE_MODE=${SERVE_MODE:-lora}   # lora | merged (Phase 2b)
FT_MAIN=${FT_MAIN:-runs/finetune/main/final}
FT_SHUF=${FT_SHUF:-runs/finetune/shuf/final}
TRAIN_DATA=${TRAIN_DATA:-data/synth/c/final/train.jsonl}   # R8; E13's max_len fallback points it at a copy without the longest rows

sha_check() { echo "$2  $1" | sha256sum -c - >/dev/null || { echo "sha256 mismatch: $1" >&2; return 1; }; }
gz() { gzip -c "$1" >> "$1.gz" && rm "$1"; }   # appends: eval grade later writes a new trace.jsonl next to the .gz
# Some vast.ai images put the instance id and key only in PID 1's environment, not in SSH/tmux shells (R7, Texas
# m:154930): m7.sh refused to run and end-phase couldn't destroy the box. Read from there when unset; never printed.
for k in CONTAINER_ID CONTAINER_API_KEY; do
  [ -n "${!k:-}" ] || ! [ -r "${PROC1_ENVIRON:-/proc/1/environ}" ] ||
    { v=$(tr '\0' '\n' < "${PROC1_ENVIRON:-/proc/1/environ}" | sed -n "s/^$k=//p" | head -1); [ -z "$v" ] || export "$k=$v"; }
done; unset k v
# vast.ai's CLI reads VAST_API_KEY from the environment; the per-instance key vast.ai injects stands in for it
[ -n "${VAST_API_KEY:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ] || export VAST_API_KEY=$CONTAINER_API_KEY
alive() { local p; p=$(cat "$OUT/pids/$1.pid" 2>/dev/null) && ps -p "$p" -o args= 2>/dev/null | grep -q -- "$2"; }
metric() {   # sum of one Prometheus metric over its label sets, from stdin
  awk -v n="$1" '$1 == n || index($1, n "{") == 1 { s += $NF; f = 1 } END { if (f) printf (s == int(s) ? "%d" : "%.4f"), s }'; }
policy_stop() { [ -f "$ROOT/data/synth/POLICY_STOP.md" ]; }
# DIR: every secret value in the environment (and its JSON-escaped form) -> REDACTED in DIR's logs, before they go to
# Drive (2026-11-22: a test printed the judge key into the runner log, which the guard copies into out/logs).
# python3: the Drive token JSON holds quotes and slashes that a sed pattern would need escaped.
SECRET_VARS="CMD_API_KEY VLLM_API_KEY VAST_API_KEY CONTAINER_API_KEY RCLONE_CONFIG_GDRIVE_TOKEN RCLONE_CONFIG_GDRIVE_CLIENT_SECRET RCLONE_CONFIG_GDRIVE_CLIENT_ID"
scrub_logs() {
  SECRET_VARS=$SECRET_VARS python3 - "$1" <<'PY'
import json, os, pathlib, sys
vals = [v for n in os.environ["SECRET_VARS"].split() if len(v := os.environ.get(n, "")) >= 8]
vals = sorted({x.encode() for v in vals for x in (v, json.dumps(v)[1:-1])}, key=len, reverse=True)
for p in pathlib.Path(sys.argv[1]).rglob("*.log") if vals else []:
    b = p.read_bytes()
    c = b
    for v in vals:
        c = c.replace(v, b"REDACTED")
    if c != b:
        p.write_bytes(c)
PY
}

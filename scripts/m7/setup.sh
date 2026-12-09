#!/usr/bin/env bash
# Box setup (docs/gpu_runbook.md §1a). Two ways in:
#  - from the Drive bundle folder (bundle.sh puts this file next to the tarball; no env.sh beside it): fetch the bundle
#    from Drive, check its sha256, unpack it into $M7_ROOT, then run the unpacked copy of this script;
#  - from the repo: everything else. Each part skips itself when already done, so a rerun is cheap.
#   setup.sh              full setup; the train venv installs in the background (Phase 2 needs it, Phase 1 does not)
#   setup.sh train-venv   only the train venv, in the foreground
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

if [ ! -f "$here/env.sh" ]; then
  root=${M7_ROOT:-/workspace/pokesage}
  if [ ! -f "$root/scripts/m7/env.sh" ]; then   # never unpack over a working tree: it would reset the judge cache
    rclone copy "${M7_DRIVE:-gdrive:Pokesage/Files}/bundle" "$here"
    bundle=${M7_BUNDLE:-$(ls -t "$here"/pokesage_m7_*.tar.gz | head -1)}
    (cd "$(dirname "$bundle")" && sha256sum -c "$(basename "$bundle").sha256")
    mkdir -p "$root" && tar xzf "$bundle" -C "$root"
  fi
  exec bash "$root/scripts/m7/setup.sh" "$@"
fi

. "$here/env.sh"
cd "$ROOT"
mkdir -p "$LOGS" "$OUT/locks" "$TOOLS"
# uv's 30 s default timed out on a wheel while the model download shared the line (Phase 1, 2026-11-22)
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
command -v uv >/dev/null || pip install -q uv==0.13.4   # the uv that resolved the locks
unset UV_NO_CACHE   # the vastai image sets it; a rerun after a stalled download then keeps the wheels it already has

# F80 (R8, Türkiye m:24733): the venvs need ~8.3 GB of PyPI wheels; a host that fetched them at ~1 MB/s sat for hours.
# 15 s of the biggest wheel (torch) decides before the Drive restore and the model download. Healthy hosts: 7-37 MB/s.
# R13 (Japan m:39311, 2026-12-07): one of PyPI's Fastly addresses sat at 0 MB/s while another gave 46 MB/s, and uv kept
# the slow one. So each address gets 8 s; the fastest is pinned in the hosts file and decides the gate.
if [ ! -f .venv-serve/READY ] || [ ! -f .venv-train/READY ]; then
  best=0 ip=
  for a in $PYPI_IPS; do   # 28 = time cap reached: fine
    b=$(curl -s --max-time 8 --resolve "files.pythonhosted.org:443:$a" -o /dev/null -w '%{speed_download}' "$NET_PROBE_URL" || true)
    echo "PyPI via $a: $(awk -v b="${b:-0}" 'BEGIN { printf "%.1f", b / 1e6 }') MB/s"
    awk -v b="${b:-0}" -v m="$best" 'BEGIN { exit !(b > m) }' && { best=${b:-0}; ip=$a; }
  done
  awk -v b="$best" -v m="${NET_MIN_MBPS:-5}" 'BEGIN { exit !(b / 1e6 >= m) }' ||
    { printf 'PyPI download %.1f MB/s < %s MB/s: the venvs would take hours; rent another host (F80)\n' "$(awk -v b="$best" 'BEGIN { print b / 1e6 }')" "${NET_MIN_MBPS:-5}" >&2; exit 1; }
  if [ -n "$ip" ]; then   # a fresh line each run: a rerun repins to that run's fastest
    { grep -v ' files.pythonhosted.org$' "$HOSTS_FILE" 2>/dev/null || true; echo "$ip files.pythonhosted.org"; } > "$HOSTS_FILE.m7" &&
      cat "$HOSTS_FILE.m7" > "$HOSTS_FILE" && rm -f "$HOSTS_FILE.m7" && echo "pinned files.pythonhosted.org to $ip"
  fi
fi

conv1d() {   # plan 46 (I1): the Hub's prebuilt causal-conv1d for torch 2.11 + CUDA 12.8, every file sha-checked
  local d=.venv-train/conv1d sha f
  [ -f "$d/READY" ] && return 0
  mkdir -p "$d/causal_conv1d"
  while read -r sha f; do
    case $sha in ''|'#'*) continue ;; esac
    { curl -fsSL -o "$d/$f" "$CONV1D_URL/$f" && sha_check "$d/$f" "$sha"; } || { echo "conv1d sha mismatch or download failed: $f" >&2; return 1; }
  done < scripts/m7/locks/conv1d.txt
  touch "$d/READY"
}
train_venv() {
  [ -f .venv-train/READY ] && return 0
  uv venv -q --allow-existing --python 3.11 .venv-train
  uv pip sync -q --python .venv-train/bin/python --only-binary :all: --torch-backend cu128 scripts/m7/locks/train.txt
  uv pip install -q --python .venv-train/bin/python --no-deps -e .
  uv pip freeze --python .venv-train/bin/python > "$OUT/locks/train.freeze.txt"
  conv1d || exit 1   # installed always, used only with CONV1D=on (R8's E13 A/B decides)
  touch .venv-train/READY
  uv cache clean -q   # both venvs are built by now (this runs last); the cache is ~20 GB of wheels
}
if [ "${1:-}" = train-venv ]; then
  # setup's own background build may still run (01_setup calls `setup.sh && setup.sh train-venv`): a second uv sync on
  # the same venv races it (R13 2026-12-07), so wait for it. Not when this process is that background build.
  if [ "$(cat "$OUT/pids/train_venv.pid" 2>/dev/null)" != "$$" ] && alive train_venv "setup.sh train-venv"; then
    echo "waiting for the background train venv ($LOGS/train_venv.log)"
    while alive train_venv "setup.sh train-venv"; do sleep 5; done
    [ -f .venv-train/READY ] || { echo "the background train venv failed; see $LOGS/train_venv.log" >&2; exit 1; }
    exit 0
  fi
  train_venv; exit
fi
quant_venv() {   # R12 (plan 55): llm-compressor for the AWQ arm; started after train-venv (its cache clean would race)
  [ -f .venv-quant/READY ] && return 0
  uv venv -q --allow-existing --python 3.11 .venv-quant
  uv pip sync -q --python .venv-quant/bin/python --only-binary :all: --torch-backend cu128 scripts/m7/locks/quant.txt
  uv pip install -q --python .venv-quant/bin/python --no-deps -e .
  uv pip freeze --python .venv-quant/bin/python > "$OUT/locks/quant.freeze.txt"
  .venv-quant/bin/python -c 'import llmcompressor, compressed_tensors; assert compressed_tensors.__version__.startswith("0.17")'
  touch .venv-quant/READY
  uv cache clean -q
}
if [ "${1:-}" = quant-venv ]; then quant_venv; exit; fi

# Preflight: the locks are wheels for glibc >= 2.31, and the serve venv's torch 2.14 is built for CUDA 13 (driver >= 580)
grep -qx "vllm==$VLLM_VERSION" scripts/m7/locks/serve.txt || { echo "locks/serve.txt is not vllm==$VLLM_VERSION (configs/finetune.yaml)" >&2; exit 1; }
# awk NR==1, not `head -1`: head closes the pipe early and pipefail turns ldd's SIGPIPE into exit 141 (Ubuntu 24.04)
glibc=$(ldd --version | awk 'NR == 1 {print $NF}')
[ "$(printf '%s\n' 2.31 "$glibc" | sort -V | head -1)" = 2.31 ] || { echo "glibc $glibc < 2.31" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader | tee "$OUT/gpu.txt"
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. 'NR == 1 {print $1}')
[ "$driver" -ge 580 ] || { echo "driver $driver < 580: vLLM $VLLM_VERSION's torch needs CUDA 13" >&2; exit 1; }
# FlashInfer JIT-compiles its sampler with the image's nvcc, found as FlashInfer finds it (CUDA_HOME, PATH, /usr/local/cuda);
# R7's CUDA 12.1 image failed on `--compress-mode=size` (needs >= 12.8). Checked before the 20 GB download.
nvcc=${CUDA_HOME:+$CUDA_HOME/bin/nvcc}; [ -x "${nvcc:-}" ] || nvcc=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
cuda=$("$nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p')
[ -n "$cuda" ] && [ "$(printf '%s\n' 12.8 "$cuda" | sort -V | head -1)" = 12.8 ] ||
  { echo "image CUDA toolkit ${cuda:-missing} < 12.8: re-create the instance with vastai/pytorch:cuda-13.2.1-auto (FlashInfer's sampler JIT, roadmap F35)" >&2; exit 1; }

# 0. New host (roadmap §5): the phase state the old host left on Drive (markers, costs, runs, judge cache). First (plan
#    50): it copies the old host's out/ over this one, so the logs this host writes must come after it.
if [ ! -d "$STATE" ] && rclone lsf "$DRIVE/phase/state" >/dev/null 2>&1; then
  # each part only if Drive has it: a host lost before the first benchmark run left no runs/ (rclone: exit 3)
  # one archive first (end-phase writes it): Drive is per-file bound. The per-file pass after it copies only files that
  # are new or changed size since, i.e. what a later host synced step by step before it was lost
  # shortcut: --size-only keeps the archive's copy of a file rewritten at the same size since; fine for markers, jsonl
  # logs and runs (they only grow), revisit if a same-size rewrite ever matters
  sz=
  if rclone lsf "$DRIVE/phase/archive/phase_state.tar.gz" >/dev/null 2>&1; then
    if rclone copy "$DRIVE/phase/archive" "$ROOT/.archive" && tar xzf "$ROOT/.archive/phase_state.tar.gz" -C "$ROOT"; then
      sz=--size-only; echo "restored the phase archive"
    else
      echo "warning: the phase archive did not restore; copying file by file"
    fi
    rm -rf "$ROOT/.archive"
  fi
  # 16 transfers: Drive is per-file bound; R8's ≈ 1,800-file restore ran ≈ 25 min at the default 4 (Mac A/B: 2.35x faster)
  fetch() { if rclone lsf "$DRIVE/phase/$1" >/dev/null 2>&1; then rclone "$3" --transfers=16 --checkers=16 $sz "$DRIVE/phase/$1" "$2"; fi; }
  fetch state "$STATE" copy
  fetch out "$OUT" copy
  fetch runs runs copy
  fetch judge_verdicts.jsonl data/cache/judge_verdicts.jsonl copyto
  fetch queries data/index/queries copy   # the bundle's question vectors are a prefix of these (phases append)
  rm -f "$STATE"/*/*_smoke   # a new host runs its own smoke (request shapes, GPU clock) before any long run
  # the old host's control files: its credit deadline, last status line and current step (2026-11-24: a 2.8 h deadline)
  rm -f "$OUT/.deadline" "$OUT/logs/status.log" "$STATE/current"
  echo "restored phase state from $DRIVE/phase"
fi
mkdir -p "$STATE"

# 4-6 run in the background beside the serve venv (plan 50: they are independent downloads, and ran after it before)
tools() {
  # 4. llama.cpp's CPU build and the embedding GGUF the chunk vectors were made with, both sha-checked.
  if [ ! -x "$TOOLS/llama/llama-server" ]; then
    # `|| exit 1`: errexit ignores a failure inside an && list, so a bad checksum went on to unpack and run the download
    # (found by the fake box, plan 22)
    curl -fsSL -o "$TOOLS/$LLAMA_TAR" "$LLAMA_URL" && sha_check "$TOOLS/$LLAMA_TAR" "$LLAMA_SHA" || exit 1
    mkdir -p "$TOOLS/llama" && tar xzf "$TOOLS/$LLAMA_TAR" -C "$TOOLS/llama" --strip-components 1 && rm "$TOOLS/$LLAMA_TAR"
  fi
  if [ ! -f "$TOOLS/$GGUF" ]; then
    curl -fsSL -o "$TOOLS/$GGUF.part" "$GGUF_URL" && sha_check "$TOOLS/$GGUF.part" "$GGUF_SHA" && mv "$TOOLS/$GGUF.part" "$TOOLS/$GGUF" || exit 1
  fi

  # 5. Node 20 (the damage calculator's worker) and @smogon/calc at package-lock.json's versions.
  if [ ! -x "$TOOLS/node/bin/node" ]; then
    t=node-$NODE_VER-linux-x64.tar.xz
    curl -fsSL -o "$TOOLS/$t" "https://nodejs.org/dist/$NODE_VER/$t" && sha_check "$TOOLS/$t" "$NODE_SHA" || exit 1
    mkdir -p "$TOOLS/node" && tar xJf "$TOOLS/$t" -C "$TOOLS/node" --strip-components 1 && rm "$TOOLS/$t"
  fi
  [ -d pokesage/tools/node/node_modules ] || (cd pokesage/tools/node && npm ci --silent)

  # 6. vast.ai's CLI, for the credit in the status line and `vastai stop` at the end of a phase.
  command -v vastai >/dev/null || uv tool install -q "$VASTAI"
}
bgpart() {   # NAME FUNC: FUNC in the background (errexit holds), its output in setup_NAME.log, its times in setup_times.log
  ( trap 'echo "$(date -u +%T) end $1 rc=$?" >> "$LOGS/setup_times.log"' EXIT
    echo "$(date -u +%T) start $1" >> "$LOGS/setup_times.log"; "$2" ) > "$LOGS/setup_$1.log" 2>&1 &
}
waitpart() { wait "$2" || { echo "setup part '$1' failed; see $LOGS/setup_$1.log:" >&2; tail -20 "$LOGS/setup_$1.log" >&2; exit 1; }; }

# 1. The model (≈ 20 GB, ≈ 10 min) downloads while everything else installs. --no-cache: its own temporary uv cache,
#    so `uv cache clean` at the end can't pull hf out from under it.
HF_XET_HIGH_PERFORMANCE=1 nohup uvx -q --no-cache --from "$HF_HUB" hf download "$BASE_MODEL" --revision "$REVISION" \
  > "$LOGS/hf_download.log" 2>&1 &
dl=$!

bgpart tools tools; tools_pid=$!
# 2. The serve venv: vLLM + the harness, which runs next to the server.
echo "$(date -u +%T) start serve" >> "$LOGS/setup_times.log"
if [ ! -f .venv-serve/READY ]; then
  uv venv -q --allow-existing --python 3.11 .venv-serve
  uv pip sync -q --python .venv-serve/bin/python --only-binary :all: scripts/m7/locks/serve.txt
  uv pip install -q --python .venv-serve/bin/python --no-deps -e .
  uv pip freeze --python .venv-serve/bin/python > "$OUT/locks/serve.freeze.txt"
  touch .venv-serve/READY
fi
# FlashInfer's sampling kernel, built once now: a header/compiler clash shows here, not at vLLM's start (R7, roadmap F35)
[ -f .venv-serve/FLASHINFER_READY ] || { "$SERVE_PY" -c 'import flashinfer.sampling as s; s.get_sampling_module()' > "$LOGS/flashinfer_build.log" 2>&1 \
  && touch .venv-serve/FLASHINFER_READY; } || { echo "FlashInfer sampler build failed; see $LOGS/flashinfer_build.log (roadmap F35)" >&2; exit 1; }
echo "$(date -u +%T) end serve rc=0" >> "$LOGS/setup_times.log"

# 3. The train venv, in the background (it runs during Phase 1's benchmark runs).
mkdir -p "$OUT/pids"
if [ ! -f .venv-train/READY ] && ! alive train_venv "setup.sh train-venv"; then
  nohup bash "$here/setup.sh" train-venv > "$LOGS/train_venv.log" 2>&1 &
  echo $! > "$OUT/pids/train_venv.pid"
fi



waitpart tools "$tools_pid"
wait "$dl" || { echo "model download failed; see $LOGS/hf_download.log" >&2; exit 1; }
{ echo "setup $(date -u +%FT%TZ) host ${CONTAINER_ID:-?} model $BASE_MODEL@$REVISION"
  echo "vllm $("$SERVE_PY" -c 'import vllm; print(vllm.__version__)')"
  sha256sum scripts/m7/locks/*.txt; } | tee -a "$OUT/env.txt"
echo "setup done; the train venv finishes in the background ($LOGS/train_venv.log). Next: scripts/m7/m7.sh 1"

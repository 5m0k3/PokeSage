#!/usr/bin/env bash
# Every 15 s one row to $OUT/telemetry.csv: GPU (nvidia-smi), the vLLM server's load (/metrics: needs no key) and CPU%
# per process group, so a slow phase can be traced to GPU, server queue or CPU afterwards.
set -euo pipefail
. "$(dirname "$0")/env.sh"
csv=$OUT/telemetry.csv
names=(vllm:num_requests_running vllm:num_requests_waiting vllm:kv_cache_usage_perc vllm:num_preemptions_total
       vllm:prompt_tokens_total vllm:generation_tokens_total)
# R12 (plan 55): MTP acceptance = accepted / draft tokens; mean accepted length = 1 + accepted / drafts (empty without spec)
spec=(vllm:spec_decode_num_drafts_total vllm:spec_decode_num_draft_tokens_total vllm:spec_decode_num_accepted_tokens_total)
mkdir -p "$OUT"
# a file from an older phase (Drive's restore) has fewer columns: set it aside rather than append rows it can't name
[ ! -f "$csv" ] || head -1 "$csv" | grep -q ',spec_accepted$' || mv "$csv" "${csv%.csv}.$(date -u +%Y%m%dT%H%M%SZ).csv"
[ -f "$csv" ] || echo "utc,gpu_util,mem_used_mib,mem_total_mib,power_w,temp_c,running,waiting,kv_usage,preemptions,prompt_tokens,gen_tokens,cpu_vllm,cpu_embedder,cpu_harness,cpu_train,spec_drafts,spec_draft_tokens,spec_accepted" > "$csv"
while :; do
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
        --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)
  m=$(curl -s -m 5 "$VLLM_URL/metrics" || true)
  vals=$(for n in "${names[@]}"; do metric "$n" <<<"$m"; echo; done | paste -sd, -)
  sv=$(for n in "${spec[@]}"; do metric "$n" <<<"$m"; echo; done | paste -sd, -)
  # vLLM's engine processes are named VLLM::EngineCore; CPU% here is per core (100 = one core busy)
  cpu=$(ps -eo pcpu=,args= | awk '/vllm|VLLM/ {v += $1} /llama-server/ {e += $1} /pokesage\.eval/ {h += $1}
        /pokesage\.finetune/ {t += $1} END {printf "%.0f,%.0f,%.0f,%.0f", v, e, h, t}')
  echo "$(date -u +%FT%TZ),${gpu:-,,,,},$vals,$cpu,$sv" >> "$csv"
  sleep 15
done

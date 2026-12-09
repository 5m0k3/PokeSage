#!/usr/bin/env bash
# Phase 1 step 05 (runbook 1b-serving-check), run from /workspace/pokesage in the m7 tmux (needs VLLM_API_KEY).
# Starts vLLM on the base model, then llm.check 20 calls thinking on and 20 thinking off. Log: out/logs/manual_05_serving_check.log
L=out/logs/manual_05_serving_check.log
{
  scripts/m7/serve.sh base &&
  .venv-serve/bin/python -m pokesage.llm.check --alias pokesage-agent-vllm --n 20 --thinking &&
  echo "==== THINKING OFF" &&
  .venv-serve/bin/python -m pokesage.llm.check --alias pokesage-agent-vllm --n 20 \
    --thinking-on '{"chat_template_kwargs": {"enable_thinking": false}}' --max-tokens 4096 \
    --sampling '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}'
  echo "MANUAL05_RC=$?"
} 2>&1 | tee "$L"

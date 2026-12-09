"""Box: the black-box probe (plan 22 layer 3, plan 23): one request per shape the agents send (tools; tools + the
schema note; json_schema), thinking off, 64 tokens, built by the client's own _body, so a server that rejects what the
agents send fails here too, even while no run is active (2026-11-22: S2a's 400s surfaced 2 h into the rental).
health.py starts it in the background every PROBE_S while vLLM answers /health, and alerts from its last log line.
Appends one line to out/logs/probe.log: "EPOCH ANSWERED ok" or "EPOCH ANSWERED fail:shape,shape" (verdicts.py
trace-eta subtracts the answered requests from vLLM's count).
  .venv-serve/bin/python scripts/m7/ops/probe.py          from the repo root; needs VLLM_API_KEY"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pokesage.llm.client import get_client  # noqa: E402

TOOLS = [{"name": "get_base_stat", "description": "A Pokémon's base stat in one game",
          "parameters": {"type": "object", "properties": {"pokemon": {"type": "string"}}, "required": ["pokemon"]}}]
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
          "additionalProperties": False}
MSGS = [{"role": "system", "content": "You answer Pokémon questions."},
        {"role": "user", "content": "What is Pikachu's base Attack?"}]
SHAPES = {"tools": (TOOLS, None), "tools+schema": (TOOLS, SCHEMA), "schema": (None, SCHEMA)}

client = get_client("pokesage-agent-vllm")
fails = []
for name, (tools, schema) in SHAPES.items():
    try:
        client._send(client._body(MSGS, tools, schema, False, {"max_tokens": 64}))
    except Exception as e:   # any error is the finding; the text goes to the log, never a traceback
        fails.append(name)
        print(f"FAIL {name} {str(e)[:200]}")
Path("out/logs").mkdir(parents=True, exist_ok=True)
with open("out/logs/probe.log", "a") as f:
    f.write(f"{int(time.time())} {len(SHAPES) - len(fails)} {'fail:' + ','.join(fails) if fails else 'ok'}\n")

"""2b-lora-vs-merged (plan 26): the same 80 prompts at C on the model served as `smoke` (LoRA or merged), every request
exactly 256 tokens (ignore_eos, temperature 0), so tok/s compares and the first 20 texts give the temp-0 agreement.
  python3 scripts/m7/ops/load80.py lora|merged     -> out/lora_vs_merged_<mode>.json   (plain python3; VLLM_API_KEY)"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(os.environ.get("M7_ROOT", "/workspace/pokesage"))
URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000") + "/v1/chat/completions"
N, TOK = 80, 256


def ask(q: str) -> dict:
    body = {"model": "smoke", "messages": [{"role": "user", "content": q}], "max_tokens": TOK, "temperature": 0,
            "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json",
                                 "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return {"text": d["choices"][0]["message"].get("content") or "", "tokens": d["usage"]["completion_tokens"]}


if __name__ == "__main__":
    mode = sys.argv[1]
    qs = [json.loads(l)["question"] for l in open(R / "data/eval/dev.jsonl")][:N]
    t0 = time.time()
    with ThreadPoolExecutor(int(os.environ.get("C", "48"))) as ex:
        out = list(ex.map(ask, qs))
    wall = time.time() - t0
    res = {"mode": mode, "requests": N, "tokens": sum(o["tokens"] for o in out), "wall_s": round(wall, 2),
           "tok_s": round(sum(o["tokens"] for o in out) / wall, 1), "texts": [o["text"] for o in out[:20]]}
    (R / f"out/lora_vs_merged_{mode}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(f"{mode}: {res['tokens']} tokens in {res['wall_s']} s = {res['tok_s']} tok/s")

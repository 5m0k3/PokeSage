"""R12 speed benchmark (plan 55 Task 3): on whatever vLLM is serving, one request at a time, read vLLM's own measured
per-request times (--enable-per-request-metrics), never a stopwatch:
  decode D  = output tokens after the first / generation_time   at 1k, 8k, 32k tokens of context (256 tokens, ignore_eos)
  prefill P = prompt tokens / time_to_first_token               for 2k, 10k, 30k-token prompts (a random lead defeats the
                                                                 prefix cache)
  burst     = 48 requests at once for --burst48 seconds: generated tok/s (the per-request-metrics overhead A/B)
    python3 scripts/m7/ops/speedbench.py LABEL [--model NAME] [--repeats 3] [--burst48 S] [--burst-only] [--out out/speed]
Plain python3 (no venv); VLLM_URL, VLLM_API_KEY from the environment. Exit 2: the server sends no per-request metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
CHARS_PER_TOKEN = 3.8   # filler length only; the measured rates use the server's own prompt_tokens
DECODE_CTX = {"1k": 1_000, "8k": 8_000, "32k": 32_000}
PREFILL = {"2k": 2_000, "10k": 10_000, "30k": 30_000}
TOK = 256


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {
        "Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def served_model() -> str:
    req = urllib.request.Request(URL + "/v1/models", headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def ask(model: str, tokens: int, max_tokens: int) -> dict:
    """One request with a ~tokens-long prompt; a random lead so no earlier request's prefix is reused."""
    text = uuid.uuid4().hex + " " + ("the quick brown fox jumps over the lazy dog " * int(tokens * CHARS_PER_TOKEN / 44 + 1))
    return post("/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": text[: int(tokens * CHARS_PER_TOKEN)]}],
        "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})


def decode_rate(r: dict) -> tuple[float | None, float | None]:
    m, n = r.get("metrics") or {}, r["usage"]["completion_tokens"]
    g = m.get("generation_time_ms")
    return ((n - 1) / (g / 1000) if g and n > 1 else None), m.get("mean_itl_ms")


def burst(model: str, seconds: float) -> float:
    """Generated tokens per second with 48 requests always in flight, for `seconds` (the last ones may run over)."""
    end, toks = time.time() + seconds, []

    def worker(_):
        while time.time() < end:
            toks.append(ask(model, 2_000, TOK)["usage"]["completion_tokens"])
    t0 = time.time()
    with ThreadPoolExecutor(48) as ex:
        list(ex.map(worker, range(48)))
    return sum(toks) / (time.time() - t0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("label")
    ap.add_argument("--model")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--burst48", type=float, default=0, help="seconds of the 48-in-flight burst (0 = none)")
    ap.add_argument("--burst-only", action="store_true", help="a server without per-request metrics: the burst only")
    ap.add_argument("--out", type=Path, default=Path("out/speed"))
    a = ap.parse_args(argv)
    model = a.model or served_model()
    res = {"label": a.label, "model": model, "url": URL, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "decode": {}, "prefill": {}, "mean_itl_ms": {}, "burst48_gen_tok_s": None}
    if not a.burst_only:
        if ask(model, 200, 2).get("metrics") is None:
            print("no per-request metrics in the response: start vLLM with --enable-per-request-metrics "
                  "(serve.sh PER_REQ_METRICS=1), or pass --burst-only", file=sys.stderr)
            return 2
        for k, n in DECODE_CTX.items():
            rates = [decode_rate(ask(model, n, TOK)) for _ in range(a.repeats)]
            res["decode"][k] = st.median(r[0] for r in rates if r[0])
            res["mean_itl_ms"][k] = st.median(r[1] for r in rates if r[1])
        for k, n in PREFILL.items():
            rs = [ask(model, n, 1) for _ in range(a.repeats)]
            res["prefill"][k] = st.median(r["usage"]["prompt_tokens"] / (r["metrics"]["time_to_first_token_ms"] / 1000)
                                          for r in rs)
    if a.burst48:
        res["burst48_gen_tok_s"] = burst(model, a.burst48)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.label}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("label", "decode", "prefill", "burst48_gen_tok_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

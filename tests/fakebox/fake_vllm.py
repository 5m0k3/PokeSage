"""A strict stand-in for vLLM 0.34's OpenAI server (plan 22), for tests and the fake box. No model: replies are built
from the request's own tool and output schemas, in the shape of responses recorded on the M7 box.

Strict where the real server is (checked against the v0.34.0 source, 2026-11-22):
- every chat request is rendered through the real Qwen3.5 chat template (tests/fixtures), so a template exception is
  a 400 with vLLM's error body ("System message must be at the beginning." took every S2a row on the box);
- assistant tool-call arguments are json-decoded before rendering, a malformed string coerced to {}
  (vllm/renderers/chat_utils/chat_message.py `_postprocess_messages`);
- a prompt longer than --max-model-len alone is a 400 (vllm/renderers/params.py); prompt + max_tokens over it only
  shrinks max_tokens;
- an unknown model is a 404 (vllm/entrypoints/openai/models/serving.py); with VLLM_API_KEY set, /v1 needs the key.

    python tests/fakebox/fake_vllm.py serve MODEL --port 8000 [--max-model-len N] [--served-model-name N]
                                      [--lora-modules NAME=PATH ...]     (other vllm serve flags are ignored)
    python tests/fakebox/fake_vllm.py --embedding --port 8089             (llama-server's /v1/embeddings)
Port 0 picks a free one; the server prints "PORT <n>" when it listens.
Env: FAKE_VLLM_FAULTS = path of a JSON file read on every request (so a test can change it while the server runs):
  {"status_all": 400|403|500, "die_after": N, "delay_s": S, "finish": "length"|"content_filter", "bad_tool_args": true, "refuse": true}
  (refuse: every reply is our model declining in plain text, no tool call)
  R12 (plan 55): {"reasoning_tokens": N (default 12), "budget_ignored": true, "nometrics": true}
  R13 (plan 57): {"spec_accept": 0.05} = the share of drafted tokens accepted (default 0.5)
  --enable-per-request-metrics adds vLLM's `metrics` object (refused with --disable-log-stats, as vLLM does);
  thinking_token_budget cuts reasoning at N; --speculative-config adds the spec-decode counters to /metrics.
FAKE_VLLM_LOG = path: one JSON line per chat request (status, tools, schema, thinking, model, error).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import threading
import os
import struct
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

FIX = Path(__file__).resolve().parents[1] / "fixtures"
RECORDED = json.loads((FIX / "vllm_responses.json").read_text())
CHARS_PER_TOKEN = 3.8   # shortcut: measured mean on Qwen (progress 2026-11-21), not the tokenizer; upgrade if a test sits near the limit
SCHEMA_NOTE = "matching exactly this schema:\n"   # pokesage/llm/client.py: the schema riding in the system message


class BadRequest(Exception):
    def __init__(self, status: int, message: str, err_type: str = "BadRequestError", param: str | None = None):
        super().__init__(message)
        self.status, self.body = status, {"error": {"message": message, "type": err_type, "param": param, "code": status}}


def _raise(msg):
    raise BadRequest(400, msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):   # transformers' filter
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


_ENV = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
_ENV.globals["raise_exception"] = _raise
_ENV.filters["tojson"] = _tojson
TEMPLATE = _ENV.from_string((FIX / "qwen3_5_chat_template.jinja").read_text())


def _kwargs(body: dict) -> dict:
    """chat_template_kwargs, top level (the OpenAI SDK flattens extra_body) or still under extra_body."""
    return {**(body.get("extra_body") or {}).get("chat_template_kwargs", {}), **body.get("chat_template_kwargs", {})}


def render(body: dict) -> str:
    """The prompt text vLLM would build, or BadRequest as vLLM would answer."""
    msgs = copy.deepcopy(body.get("messages") or [])
    for m in msgs:   # vLLM's _postprocess_messages
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            if not m["tool_calls"]:
                m.pop("tool_calls")
            for tc in m.get("tool_calls", []):
                a = tc.get("function", {}).get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a) if a else {}
                    except json.JSONDecodeError:
                        a = {}
                tc.setdefault("function", {})["arguments"] = a if isinstance(a, dict) else {}
    try:
        return TEMPLATE.render(messages=msgs, tools=body.get("tools"), add_generation_prompt=True, **_kwargs(body))
    except BadRequest:
        raise
    except Exception as e:   # a jinja error on a malformed message is a 400 too
        raise BadRequest(400, f"{type(e).__name__}: {e}")


_TOK = []


def _tokenizer():
    """The real Qwen3.5 tokenizer (pokesage.finetune.tokenizer, data/models/, git-ignored): /tokenize answers with real
    ids. Missing file: a 501 the caller sees, never invented ids."""
    if not _TOK:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from pokesage.finetune.tokenizer import DEFAULT, QwenTokenizer
        if not DEFAULT.exists():
            raise BadRequest(501, f"fake vLLM: {DEFAULT} missing (python -m pokesage.finetune.tokenizer fetches it)")
        _TOK.append(QwenTokenizer())
    return _TOK[0]


def render_or_error(body: dict) -> str | None:
    """None when vLLM would accept the request's messages, else its 400 message."""
    try:
        render(body)
        return None
    except BadRequest as e:
        return e.body["error"]["message"]


def minimal_instance(schema: dict, root: dict | None = None):
    """The smallest value that validates against a (strict) JSON schema."""
    root = root or schema
    if "$ref" in schema:
        return minimal_instance(root["$defs"][schema["$ref"].split("/")[-1]], root)
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    if "anyOf" in schema:
        opts = [o for o in schema["anyOf"] if o.get("type") != "null"]
        return minimal_instance(opts[0], root) if opts else None
    t = schema.get("type", "object")
    t = next((x for x in t if x != "null"), "null") if isinstance(t, list) else t
    if t == "object":
        props = schema.get("properties", {})
        return {k: minimal_instance(props[k], root) for k in schema.get("required", props)}
    if t == "array":
        return [minimal_instance(schema.get("items", {}), root) for _ in range(schema.get("minItems", 0))]
    return {"string": "x" * max(1, schema.get("minLength", 1)), "integer": schema.get("minimum", 1),
            "number": schema.get("minimum", 1), "boolean": False, "null": None}[t]


def output_schema(body: dict) -> dict | None:
    rf = body.get("response_format") or {}
    if rf.get("type") == "json_schema":
        return rf["json_schema"]["schema"]
    sys_msg = next((m["content"] for m in body.get("messages", []) if m.get("role") == "system"), "")
    if isinstance(sys_msg, str) and SCHEMA_NOTE in sys_msg:
        return json.JSONDecoder().raw_decode(sys_msg.split(SCHEMA_NOTE, 1)[1])[0]
    return None


def reply(body: dict, prompt_tokens: int, faults: dict) -> dict:
    """A response in the recorded vLLM shape: a tool call while tools are on offer and none has run yet, else the
    output schema's minimal instance (or "ok")."""
    thinking = _kwargs(body).get("enable_thinking", True) is not False
    msgs, tools = body.get("messages", []), body.get("tools")
    call = tools and body.get("tool_choice") != "none" and not any(m.get("role") == "tool" for m in msgs)
    # the recorded thinking-on shapes; thinking off differs only in `reasoning` (null), set below
    r = copy.deepcopy(RECORDED[("tool_call" if call else "answer") + "_thinking_on"])
    ch, msg = r["choices"][0], r["choices"][0]["message"]
    r["model"] = body.get("model")
    if call:
        fn = tools[0]["function"]
        args = json.dumps(minimal_instance(fn.get("parameters") or {"type": "object"}))
        msg["tool_calls"] = [{"id": "call_fake0", "type": "function",
                              "function": {"name": fn["name"], "arguments": '{"broken": ' if faults.get("bad_tool_args") else args}}]
    else:
        schema = output_schema(body)
        msg["content"] = json.dumps(minimal_instance(schema)) if schema else "ok"
    msg["reasoning"] = "Fake reasoning." if thinking else None
    reasoning = faults.get("reasoning_tokens", 12) if thinking else 0
    if body.get("thinking_token_budget") is not None and not faults.get("budget_ignored"):
        reasoning = min(reasoning, body["thinking_token_budget"])
    out = len(json.dumps(msg.get("tool_calls") or msg.get("content"))) // 4 + reasoning
    if body.get("ignore_eos") and body.get("max_tokens"):   # vLLM writes exactly max_tokens (load80.py, speedbench.py)
        out = body["max_tokens"]
    if faults.get("refuse"):
        msg["content"], msg["tool_calls"] = "I'm sorry, I can't help with that.", []
    if faults.get("finish"):
        ch["finish_reason"] = faults["finish"]
        if faults["finish"] == "length":
            msg["content"], msg["tool_calls"] = "", []
    r["usage"] = {**r["usage"], "prompt_tokens": prompt_tokens, "completion_tokens": out,
                  "total_tokens": prompt_tokens + out,
                  "completion_tokens_details": {**r["usage"]["completion_tokens_details"], "reasoning_tokens": reasoning}}
    return r


def embedding(text: str, dim: int) -> list[float]:
    """Deterministic unit-ish vector from the text's hash (retrieval runs; meaning is irrelevant here)."""
    h = hashlib.sha256(text.encode()).digest() * (dim * 4 // 32 + 1)
    return [x / 2**31 for x in struct.unpack(f"<{dim}i", h[: dim * 4])]


class State:
    served: set[str] = set()
    base: str = ""
    max_len = 73728
    embed_dim = 0
    chats = 0
    counters = {"vllm:prompt_tokens_total": 0, "vllm:generation_tokens_total": 0, "vllm:request_success_total": 0,
                "vllm:prefix_cache_queries_total": 0, "vllm:prefix_cache_hits_total": 0}
    details = False     # --enable-prompt-tokens-details
    prefix_on = True    # vLLM >= 0.11 caches prefixes unless --no-enable-prefix-caching
    unit = 576          # the hybrid model's block (R7's log); --prefix-match-unit lowers it
    per_req = False     # --enable-per-request-metrics (R12)
    spec = False        # --speculative-config (R12): spec-decode counters on /metrics
    seen: list[str] = []


def prefix_cache(text: str, prompt_tokens: int) -> int:
    """Cached prompt tokens: the longest prefix shared with an earlier prompt, in whole match units. shortcut: no
    eviction (an unbounded cache), enough for the request shape and the counters; real hit rates come from the box."""
    if not State.prefix_on:
        return 0
    best = max((len(os.path.commonprefix([text, t])) for t in State.seen[-200:]), default=0)
    State.seen.append(text)
    return min(int(best / CHARS_PER_TOKEN) // State.unit * State.unit, prompt_tokens)


COUNTERS_LOCK = threading.Lock()


def faults() -> dict:
    p = os.environ.get("FAKE_VLLM_FAULTS")
    try:
        return json.loads(Path(p).read_text()) if p else {}
    except (OSError, ValueError):
        return {}


def log(rec: dict) -> None:
    if p := os.environ.get("FAKE_VLLM_LOG"):
        with open(p, "a") as f:
            f.write(json.dumps(rec) + "\n")


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body, ctype="application/json"):
        raw = (json.dumps(body) if not isinstance(body, str) else body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, "", "text/plain")
        if self.path == "/metrics":
            c = State.counters
            text = "\n".join([f"vllm:num_requests_running{{model_name=\"m\"}} 0", "vllm:num_requests_waiting 0",
                              "vllm:kv_cache_usage_perc 0.01", "vllm:num_preemptions_total 0",
                              *(f"{k} {v}" for k, v in c.items())]) + "\n"
            return self._send(200, text, "text/plain")
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": m, "object": "model", "parent": None if m == State.base else State.base}
                                                                for m in sorted(State.served)]})   # a LoRA module names its base
        self._send(404, {"error": {"message": "Not Found", "type": "NotFoundError", "param": None, "code": 404}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        key = os.environ.get("VLLM_API_KEY")
        if key and not State.embed_dim and self.headers.get("Authorization") != f"Bearer {key}":
            return self._send(401, {"error": "Unauthorized"})   # shortcut: vLLM's 401 body from memory, not the source
        if self.path == "/v1/embeddings":
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self._send(200, {"object": "list", "model": body.get("model"),
                                    "data": [{"object": "embedding", "index": i, "embedding": embedding(t, State.embed_dim or 1024)}
                                             for i, t in enumerate(texts)]})
        if self.path == "/v1/completions" and body.get("prompt_logprobs") is not None:
            # the adapter check (verdicts.py adapter): token-id prompt, vLLM's documented prompt_logprobs shape (first
            # entry None). shortcut: not a recorded response; an adapter scores 0.53 nats/token, base 1.0
            lp = -1.0 if body.get("model") == State.base else -0.53
            return self._send(200, {"choices": [{"index": 0, "text": "x", "prompt_logprobs": [None] + [
                {str(t): {"logprob": lp, "rank": 1, "decoded_token": "x"}} for t in body["prompt"][1:]]}]})
        if self.path == "/tokenize":   # TokenizeChatRequest / TokenizeResponse (vllm/entrypoints/serve/tokenize/protocol.py)
            try:
                if body.get("continue_final_message") and body.get("add_generation_prompt", True):
                    raise BadRequest(400, "Cannot set both `continue_final_message` and `add_generation_prompt` to True.")
                if State.served and body.get("model") not in (None, *State.served):
                    raise BadRequest(404, f"The model `{body.get('model')}` does not exist.", "NotFoundError", "model")
                ids = _tokenizer().encode(render(body), add_special_tokens=False)
                if faults().get("tokenize_extra"):   # a server whose template differs from training's (E12 fault)
                    ids = ids + [ids[-1]]
            except BadRequest as e:
                return self._send(e.status, e.body)
            return self._send(200, {"count": len(ids), "max_model_len": State.max_len, "tokens": ids, "token_strs": None})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": {"message": "Not Found", "type": "NotFoundError", "param": None, "code": 404}})
        f = faults()
        State.chats += 1
        if f.get("die_after") is not None and State.chats > f["die_after"]:
            os._exit(1)   # the server crashed: the client sees a dropped connection
        time.sleep(f.get("delay_s", 0))
        rec = {"model": body.get("model"), "tools": bool(body.get("tools")), "schema": output_schema(body) is not None,
               "thinking": _kwargs(body).get("enable_thinking", True) is not False}
        try:
            if f.get("status_all"):
                s = f["status_all"]
                raise BadRequest(s, {400: "Bad request (fault)", 403: "Forbidden", 500: "Internal server error"}.get(s, "fault"),
                                 {400: "BadRequestError", 403: "PermissionDeniedError"}.get(s, "InternalServerError"))
            if State.served and body.get("model") not in State.served:
                raise BadRequest(404, f"The model `{body.get('model')}` does not exist.", "NotFoundError", "model")
            prompt = len(render(body)) // CHARS_PER_TOKEN
            if prompt > State.max_len:
                raise BadRequest(400, f"This model's maximum context length is {State.max_len} tokens. However, your "
                                 f"prompt contains {int(prompt)} input tokens, which exceeds this limit even without any "
                                 "output tokens. Please reduce the length of the input prompt.", param="input_tokens")
            r = reply(body, int(prompt), f)
            cached = prefix_cache(render(body), int(prompt))
            if State.details:   # vLLM --enable-prompt-tokens-details; without it the recorded null stays
                r["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
            if State.per_req:   # vLLM's per-request metrics; shortcut: 0.1 ms per uncached prompt token, 25 ms per output token
                n = r["usage"]["completion_tokens"]
                r["metrics"] = None if f.get("nometrics") else {
                    "time_to_first_token_ms": round(0.1 * (r["usage"]["prompt_tokens"] - cached), 3),
                    "generation_time_ms": 25.0 * max(n - 1, 0), "queue_time_ms": 0.0,
                    "mean_itl_ms": 25.0 if n > 1 else None, "tokens_per_second": round(n / max(0.025 * n, 1e-3), 3)}
        except BadRequest as e:
            log({**rec, "status": e.status, "error": e.body["error"]["message"]})
            return self._send(e.status, e.body)
        share = f.get("spec_accept", 0.5)   # half the drafted tokens accepted, or the faults file's share (R13: a broken drafter)
        with COUNTERS_LOCK:   # 48 requests in flight: an unlocked read-add-write loses updates (R13 rehearsal: 50% read as 19%)
            State.counters["vllm:prompt_tokens_total"] += r["usage"]["prompt_tokens"]
            State.counters["vllm:generation_tokens_total"] += r["usage"]["completion_tokens"]
            State.counters["vllm:request_success_total"] += 1
            if State.spec:
                n = r["usage"]["completion_tokens"]
                State.counters["vllm:spec_decode_num_drafts_total"] += n
                State.counters["vllm:spec_decode_num_draft_tokens_total"] += n
                State.counters["vllm:spec_decode_num_accepted_tokens_total"] += n * share   # no int(): 1-token replies count
            if State.prefix_on:
                State.counters["vllm:prefix_cache_queries_total"] += r["usage"]["prompt_tokens"]
                State.counters["vllm:prefix_cache_hits_total"] += cached
        log({**rec, "status": 200})
        self._send(200, r)

    def log_message(self, *a):
        pass


def start(*args: str, env: dict | None = None):
    """Run the server in a subprocess (die_after must never take the test process down); returns (proc, port)."""
    import subprocess
    p = subprocess.Popen([sys.executable, __file__, *args], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, **(env or {})})
    line = p.stdout.readline()
    assert line.startswith("PORT "), f"fake vLLM did not start: {line!r}"
    return p, int(line.split()[1])


class Server(ThreadingHTTPServer):
    # vLLM (uvicorn) queues 2048 pending connections; http.server's default 5 made Linux reset some of load80.py's 48
    # simultaneous requests (Colab Linux gate, 2026-11-23), which the real server would have queued
    request_queue_size = 2048
    daemon_threads = True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="*")   # `serve MODEL` as vllm takes it
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-model-len", type=int, default=73728)
    ap.add_argument("--served-model-name")
    ap.add_argument("--lora-modules", nargs="*", default=[])
    ap.add_argument("--embedding", action="store_true")
    ap.add_argument("--runner")   # `vllm serve ... --runner pooling`: the GPU embedder fallback
    ap.add_argument("--embed-dim", type=int, default=1024)
    ap.add_argument("--enable-prompt-tokens-details", action="store_true")
    ap.add_argument("--prefix-match-unit", type=int)
    ap.add_argument("--gpu-memory-utilization", type=float)
    ap.add_argument("--no-enable-prefix-caching", action="store_true")
    ap.add_argument("--enable-per-request-metrics", action="store_true")
    ap.add_argument("--disable-log-stats", action="store_true")
    ap.add_argument("--speculative-config")
    a, _ = ap.parse_known_args(argv)
    if a.enable_per_request_metrics and a.disable_log_stats:   # vLLM's own start-up check (docs: per_request_metrics)
        sys.exit("vllm: error: --enable-per-request-metrics requires stats logging; remove --disable-log-stats")
    State.per_req, State.spec = a.enable_per_request_metrics, bool(a.speculative_config)
    if State.spec:
        State.counters.update({f"vllm:spec_decode_num_{k}_total": 0 for k in ("drafts", "draft_tokens", "accepted_tokens")})
    # a flag this vLLM build would reject at start (E27's fallback test): the process exits before serving
    if (bad := os.environ.get("FAKE_VLLM_REJECT")) and f"--{bad}" in (argv or []):
        sys.exit(f"vllm: error: unrecognized arguments: --{bad}")
    # FAKE_VLLM_NO_DETAILS: a build that ignores the flag (prompt_tokens_details stays null): E27's cross-check alerts
    State.details = a.enable_prompt_tokens_details and not os.environ.get("FAKE_VLLM_NO_DETAILS")
    State.prefix_on = not a.no_enable_prefix_caching
    State.unit = a.prefix_match_unit or 576
    State.max_len = a.max_model_len
    State.embed_dim = a.embed_dim if a.embedding or a.runner == "pooling" else 0
    model = a.served_model_name or (a.cmd[1] if len(a.cmd) > 1 else None)
    loras = [] if os.environ.get("FAKE_VLLM_DROP_LORA") else a.lora_modules   # a server started without its adapter
    State.served = {x for x in [model, *(m.split("=")[0] for m in loras)] if x}
    State.base = model
    srv = Server((a.host, a.port), Handler)
    print(f"PORT {srv.server_port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])

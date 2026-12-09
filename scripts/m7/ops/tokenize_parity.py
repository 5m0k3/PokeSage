"""R7 step 04, E12 (plan 46): the token ids our training render gives each served prompt equal vLLM's /tokenize ids.

For the first N Dataset C rows of every (part, shape, thinking) group, each supervised turn's prompt (what
data.render_turns trains after: the history plus the generation prompt) is encoded by our tokenizer and by the server
(`POST /tokenize`, chat form, the same messages and tools). Any difference, or a request the server refuses, fails E12:
training would teach a prompt the server never builds. Messages go in OpenAI form (tool-call arguments as JSON strings),
as the agents send them; vLLM decodes them back to dicts for the template.
  .venv-serve/bin/python scripts/m7/ops/tokenize_parity.py [TRAIN_JSONL] [--n 20] [--tokenizer hf|mac]
hf: the pinned model's transformers tokenizer (what training uses on the box); mac: pokesage.finetune.tokenizer (fake box).
Exit 0 = parity, 1 = a mismatch or refusal (printed). Needs VLLM_API_KEY and the base model served on :8000.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pokesage.finetune.data import _template  # noqa: E402


def openai_messages(msgs: list[dict]) -> list[dict]:
    """Tool-call arguments as JSON strings: the wire form vLLM accepts (our rows keep dicts for the template)."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": json.dumps(tc["function"]["arguments"],
                                                                                           ensure_ascii=False)}}
                               for tc in m["tool_calls"]]
        out.append(m)
    return out


def prompts(row: dict) -> list[tuple[list[dict], bool]]:
    """(history, thinking) for every turn render_turns supervises: the last one when thinking, else every assistant turn."""
    msgs, on = row["messages"], row["thinking"]
    turns = [len(msgs) - 1] if on else [k for k, m in enumerate(msgs) if m["role"] == "assistant"]
    return [(msgs[:k], on) for k in turns]


def pick(rows, n: int) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        g = groups[(r.get("part"), r.get("shape"), r["thinking"])]
        if len(g) < n:
            g.append(r)
    return [r for g in groups.values() for r in g]


def server_ids(url: str, model: str, history: list[dict], tools, on: bool) -> list[int]:
    body = {"model": model, "messages": openai_messages(history), "add_generation_prompt": True,
            "add_special_tokens": False, "chat_template_kwargs": {"enable_thinking": on}}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"{url}/tokenize", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["tokens"]


def check(rows, tok, url: str, model: str) -> tuple[int, int]:
    """(prompts compared, failures)."""
    seen = bad = 0
    for r in rows:
        for history, on in prompts(r):
            seen += 1
            ours = tok.encode(_template(tok, history, r.get("tools"), True, on), add_special_tokens=False)
            try:
                theirs = server_ids(url, model, history, r.get("tools"), on)
            except urllib.error.HTTPError as e:
                bad += 1
                print(f"FAIL {r['id'][:70]} turn {len(history)}: server {e.code} {e.read()[:300]!r}")
                continue
            if ours != theirs:
                bad += 1
                i = next((k for k, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
                print(f"FAIL {r['id'][:70]} turn {len(history)} think={on}: first difference at token {i} "
                      f"(ours {ours[i:i + 5]}, server {theirs[i:i + 5]}; lengths {len(ours)} / {len(theirs)})")
    return seen, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("train", nargs="?", default="data/synth/c/final/train.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tokenizer", choices=["hf", "mac"], default="hf")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    model = next(l.split(":", 1)[1].split("#")[0].strip() for l in (ROOT / "configs/finetune.yaml").read_text().splitlines()
                 if l.startswith("base_model:"))
    if a.tokenizer == "hf":
        from transformers import AutoTokenizer
        rev = next(l.split(":", 1)[1].split("#")[0].strip() for l in (ROOT / "configs/finetune.yaml").read_text()
                   .splitlines() if l.startswith("revision:"))
        tok = AutoTokenizer.from_pretrained(model, revision=rev)
    else:
        from pokesage.finetune.tokenizer import QwenTokenizer
        tok = QwenTokenizer()
    rows = pick((json.loads(l) for l in open(ROOT / a.train if not Path(a.train).is_absolute() else a.train)), a.n)
    seen, bad = check(rows, tok, a.url, model)
    print(f"E12 tokenize parity: {seen - bad}/{seen} prompts equal ({len(rows)} rows, {a.n} per part x shape x mode)")
    print(f"VERDICT {'PASS' if seen and not bad else 'FAIL'}")
    sys.exit(0 if seen and not bad else 1)


if __name__ == "__main__":
    main()

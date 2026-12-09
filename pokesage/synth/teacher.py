"""R4 (plans 37, 38): the one place that calls the Dataset C teacher: `dataset_c.teachers[part]`, else `dataset_c.generator`
in configs/synth.yaml (DeepSeek V4.1 Flash on CommandCode since plan 38). `call` is one chat request; `run` is a resumable
pool of them that keeps results.jsonl and a ledger.jsonl (so the account-wide CommandCode guard and the 5-minute monitor see
every call). Parallelism comes from
`dataset_c.workers[generator]`: the Qwen upstream 429s above ~8 calls at once (measured 2026-11-26).
"""

from __future__ import annotations

import itertools
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from pokesage.llm import guards
from pokesage.synth.worker import config, is_peak, or_key, or_models, provider_cfg, provider_of

RETRIES = 6   # transient errors (429 "upstream unavailable", 5xx, network): back off 2, 4, 8 ... 60 s, with jitter


class Gate:
    """How many calls may be in flight. Starts at `start`; a clean window (no error) raises it by `step` while below `top` and
    nothing has failed yet; a window with more than 5% errors lowers it by `step` (not below `floor`) and stops all climbing,
    so it settles at the highest level that holds (the Qwen upstream 429s when pushed: measured clean at 16-28, 34% at 32)."""

    def __init__(self, start: int, floor: int, top: int, step: int = 4, window: int = 50, log: Callable[[dict], None] = lambda e: None):
        self.limit, self.floor, self.top, self.step, self.window, self.log = start, floor, top, step, window, log
        self.cond, self.in_flight, self.n, self.bad, self.frozen = threading.Condition(), 0, 0, 0, False
        log({"limit": start, "why": "start"})

    def enter(self) -> None:
        with self.cond:
            while self.in_flight >= self.limit:
                self.cond.wait()
            self.in_flight += 1

    def leave(self, error: bool) -> None:
        with self.cond:
            self.in_flight -= 1
            self.n, self.bad = self.n + 1, self.bad + error
            if self.n >= self.window:
                if self.bad / self.n > 0.05:
                    self.limit, self.frozen = max(self.floor, self.limit - self.step), True
                    self.log({"limit": self.limit, "why": f"{self.bad} errors in {self.n} calls: down a step, no more climbing"})
                elif self.bad == 0 and not self.frozen and self.limit < self.top:
                    self.limit = min(self.top, self.limit + self.step)
                    self.log({"limit": self.limit, "why": f"{self.n} calls with no error: up"})
                self.n = self.bad = 0
            self.cond.notify_all()


def teacher(part: str | None = None) -> tuple[str, dict]:
    """The registered teacher for a Dataset C part (`dataset_c.teachers[part]`, else `generator`)."""
    dc = config()["dataset_c"]
    # PSAGE_TEACHER (scripts/r4_run.sh c2-pilot-qwen): one run on another teacher without editing the config; the ledger
    # and the run dir name record which teacher ran
    name = os.environ.get("PSAGE_TEACHER") or (dc.get("teachers") or {}).get(part) or dc["generator"]
    return name, or_models()[name]


_FAKE = itertools.count()


def _fake(messages: list[dict]) -> dict:
    """PSAGE_FAKE_TEACHER=DIR (rehearsal, plan 38): replay DIR/results.jsonl's recorded reply for the job whose question
    the request carries (DIR/jobs.jsonl), else the ok rows in turn; never opens a socket."""
    d = Path(os.environ["PSAGE_FAKE_TEACHER"])
    res = {i: r for i, r in read(d).items() if r["ok"]}
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    jobs = map(json.loads, (d / "jobs.jsonl").open(encoding="utf-8")) if (d / "jobs.jsonl").exists() else []
    hit = next((j["id"] for j in jobs if j["id"] in res and j.get("question") and j["question"] in user), None)
    r = res[hit] if hit else list(res.values())[next(_FAKE) % len(res)]
    return {k: r[k] for k in ("content", "reasoning", "tool_calls", "usage", "finish", "cost_usd")}


def call(messages: list[dict], *, effort: str | None = None, max_tokens: int | None = None, json_mode: bool = False,
         schema: dict | None = None, tools: list[dict] | None = None, post: Callable = requests.post, timeout: int = 300,
         model: str | None = None) -> dict:
    """One request -> {content, reasoning, tool_calls, usage, cost_usd, finish}. Raises guards.LimitReached, guards.PolicyStop
    (a refusal or moderation signal) or RuntimeError with .transient set (see guards.classify). `model`: a registered name
    (run() passes the part's teacher); default the `generator`."""
    if os.environ.get("PSAGE_FAKE_TEACHER"):
        return _fake(messages)
    name, reg = (model, or_models()[model]) if model else teacher()
    if guards.banned(reg["id"]):
        raise RuntimeError(f"{reg['id']} is banned from automation (CLAUDE.md)")
    prov = provider_of(reg)
    eff = effort or reg.get("reasoning_effort", "low")
    body = {"model": reg["id"], "messages": messages, "max_tokens": max_tokens or reg.get("max_tokens", 16000)}
    if prov == "openrouter":
        body["usage"] = {"include": True}
        if reg.get("or_provider"):
            body["provider"] = reg["or_provider"]
        if reg.get("reasoning_max_tokens"):
            body["reasoning"] = {"max_tokens": reg["reasoning_max_tokens"]}
        elif reg.get("reasoning", True):
            body["reasoning"] = {"effort": eff}
    else:
        body["reasoning_effort"] = eff
    if schema:   # strict output shape: JSON mode alone let a model send strings where the contract wants lists
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}
    elif json_mode:
        body["response_format"] = {"type": "json_object"}
    if tools:
        body["tools"] = tools
    started = datetime.now(timezone.utc)
    try:
        r = post(provider_cfg(prov)["url"], json=body, timeout=timeout,
                 headers={"Authorization": f"Bearer {or_key(prov)}", "X-Title": "PokeSage"})
    except requests.RequestException as e:
        err = RuntimeError(f"API: {e}")
        err.transient = True
        raise err from e
    if r.status_code != 200:
        raise guards.classify(r.status_code, r.text)
    ch = (r.json().get("choices") or [{}])[0]
    m = ch.get("message") or {}
    if ch.get("finish_reason") == "content_filter" or m.get("refusal"):
        raise guards.PolicyStop(f"moderation refusal (finish={ch.get('finish_reason')}): {json.dumps(ch)[:2000]}")
    usage = r.json().get("usage") or {}
    rates = reg.get("rates") or {}
    cost = usage.get("cost")
    if cost is None:
        cost = guards.cost_usd(usage, rates, is_peak(prov, started) if rates.get("peak_x") else False)
    # the thinking field differs by model on CommandCode/OpenRouter: reasoning_content or reasoning
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
            "tool_calls": m.get("tool_calls") or [], "usage": usage, "finish": ch.get("finish_reason"),
            "cost_usd": cost}


def read(out_dir: Path) -> dict[str, dict]:
    """id -> its last row in results.jsonl (a later line replaces an earlier failed one)."""
    f = out_dir / "results.jsonl"
    return {r["id"]: r for r in map(json.loads, f.open(encoding="utf-8"))} if f.exists() else {}



def run(jobs: list[dict], out_dir: Path, build: Callable[[dict], dict], *, part: str | None = None, workers: int | None = None,
        call=call, sleep: Callable = time.sleep) -> dict:
    """Run jobs ({"id": ..., ...}); build(job) -> kwargs for call(). Finished ids are skipped (resume). Stops everything on a
    policy event (writes POLICY_STOP.md), an exhausted plan, or the CommandCode 5 h / weekly guard. -> counts."""
    name, reg = teacher(part)
    prov, caps = provider_of(reg), provider_cfg(provider_of(reg))
    dc = config()["dataset_c"]
    gcfg = (dc.get("gate") or {}).get(name)
    workers = workers or (gcfg["top"] if gcfg else dc["workers"][name])
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {i for i, r in read(out_dir).items() if r["ok"]}
    todo = [j for j in jobs if j["id"] not in done]
    gate = Gate(gcfg["start"], gcfg["floor"], gcfg["top"], gcfg.get("step", 4), gcfg.get("window", 50),
                lambda e: open(out_dir / "gate.jsonl", "a").write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), **e}) + "\n")) \
        if gcfg and workers == gcfg['top'] else Gate(workers, workers, workers)
    lock, stop, stats = threading.Lock(), threading.Event(), {"ok": 0, "failed": 0, "n429": 0, "stopped": "", "skipped": len(jobs) - len(todo)}
    history = guards.account_spend(lambda row: provider_of(or_models().get(row.get("model"))))
    dearest = [0.0]

    def write(name_: str, row: dict) -> None:
        with lock, (out_dir / name_).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def one(job: dict) -> None:
        kw = {**build(job), "model": name}
        for attempt in range(RETRIES):
            if stop.is_set():
                return
            if guards.STOP_FILE.exists():
                stats["stopped"] = "POLICY_STOP.md exists"; stop.set(); return
            with lock:
                block = guards.window_block(history, prov, caps, datetime.now(timezone.utc), dearest[0])
            if block:
                stats["stopped"] = block; stop.set(); return
            t0 = time.time()
            gate.enter()
            failed = True
            try:
                res = call(**kw)
                failed = False
            except guards.PolicyStop as e:
                guards.write_stop({"model": reg["id"], "job": job["id"], "part": str(out_dir)}, e, json.dumps(kw.get("messages"))[:3000])
                stats["stopped"] = f"POLICY STOP on {job['id']}"; stop.set(); return
            except guards.LimitReached as e:
                stats["stopped"] = str(e); stop.set(); return
            except RuntimeError as e:
                if not getattr(e, "transient", False) or attempt == RETRIES - 1:
                    write("results.jsonl", {"id": job["id"], "ok": False, "error": str(e)[:300]}); stats["failed"] += 1; return
                stats["n429"] += "429" in str(e)
                write("retries.jsonl", {"ts": datetime.now(timezone.utc).isoformat(), "id": job["id"], "error": str(e)[:120]})   # the monitor counts these
                sleep(min(60, 2 ** (attempt + 1)) + random.random() * 2)
                continue
            finally:
                gate.leave(failed)
            u = res["usage"]
            with lock:
                history.append((datetime.now(timezone.utc), prov, res["cost_usd"])); dearest[0] = max(dearest[0], res["cost_usd"])
            write("ledger.jsonl", {"ts": datetime.now(timezone.utc).isoformat(), "provider": prov, "model": name, "cost_usd": res["cost_usd"],
                                   "input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0),
                                   "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                   "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)})
            write("results.jsonl", {"id": job["id"], "ok": True, "secs": round(time.time() - t0, 1), **res})
            stats["ok"] += 1
            return

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    return stats

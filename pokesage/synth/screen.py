"""R4: GLM (`pokesage-train-judge`) reads every generated think before it may train (user, 2026-11-26: all samples, past and
future). Code checks only see that names and numbers appear in the notes, not that they are joined correctly: this screen
failed 21 of 98 code-clean C1 thinks. Every part (C1, C2, later C4/C5) calls `screen`.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pokesage import tracing
from pokesage.cache.base import JsonlCache, _h
from pokesage.llm import guards

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "synth" / "c" / "screen_cache.jsonl"
SMOGON_CACHE = ROOT / "data" / "synth" / "c" / "smogon_cache.jsonl"
PROMPT = (Path(__file__).parent / "prompts" / "screen_think.md").read_text(encoding="utf-8")
SMOGON_PROMPT = (Path(__file__).parent / "prompts" / "smogon_audit.md").read_text(encoding="utf-8")
MAX_ERROR_SHARE = 0.1


class ThinkVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fail"]
    reason: str


class SmogonAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fail"]
    tier_set_mixup: bool
    type_or_mechanics_error: bool
    reason: str


def _openrouter_fallback():
    from pokesage import settings
    from pokesage.llm.client import get_client
    cfg = settings.load("llm")
    fb = cfg.aliases["pokesage-train-judge"].model_copy(
        update={"backend": "openrouter-teacher", "thinking_on": {"reasoning": {"effort": "high"}}}
    )
    return get_client("pokesage-train-judge", cfg.model_copy(update={"aliases": {**cfg.aliases, "pokesage-train-judge": fb}}))


def _key(prefix: str, client, text: str) -> str:
    return prefix + _h([client.model, text])


def _ask(client, text: str, output_model, prompt_id: str, qid: str):
    return client.chat([{"role": "user", "content": text}], output=output_model, prompt_id=prompt_id, node="judge", question_id=qid)


def _think_text(template: str, it: dict) -> str:
    return template.format(source=it["notes"], question=it["question"], answer=it["answer"], think=it["think"])


def queue(items: list[dict], *, client=None, cache_path: Path = CACHE) -> None:
    """Batch submit mode: make the think screen's call for every item with no cached verdict, so the client queues it.
    Writes nothing (screen() would truncate the run's screen.jsonl)."""
    from pokesage.llm.batch import Queued
    if client is None:
        from pokesage.llm.client import get_client
        client = get_client("pokesage-train-judge")
    cache = JsonlCache(cache_path)
    for it in items:
        text = _think_text(PROMPT, it)
        if cache.get(_key("screen:", client, text)) is None:
            try:
                _ask(client, text, ThinkVerdict, "screen_think@4", it["id"])
            except Queued:
                pass


def _run_screen_pool(items: list[dict], run_dir: Path, *, prompt_template: str, prompt_id: str, output_model,
                     out_name: str, key_prefix: str, format_fn, workers: int = 32, client=None,
                     cache_path: Path = CACHE, fallback_fn=_openrouter_fallback) -> dict[str, dict]:
    default_client = client is None
    if client is None:
        from pokesage.llm.client import get_client
        client = get_client("pokesage-train-judge")
    if getattr(client, "is_batch", False):
        workers = max(len(items), 1)   # a batch leaves when the questions stop arriving: ask them all at once
    cache = JsonlCache(cache_path)
    (run_dir / "judge").mkdir(parents=True, exist_ok=True)
    if out_name == "screen.jsonl":
        (run_dir / "judge" / "screen_total.txt").write_text(str(len(items)))   # the monitor counts screen.jsonl against this
    out_file, lock = (run_dir / "judge" / out_name).open("w", encoding="utf-8"), threading.Lock()
    out: dict[str, dict] = {}

    def run_pass(todo: list[dict], active_client) -> None:
        stop = threading.Event()
        limit_err: list[Exception] = []

        def one(it: dict) -> None:
            if stop.is_set():
                return
            text = format_fn(prompt_template, it)
            key = _key(key_prefix, active_client, text)
            v = cache.get(key)
            if v is None and not stop.is_set():
                for attempt in range(3):
                    try:
                        r = _ask(active_client, text, output_model, prompt_id, it["id"])
                        if r.parsed is None:
                            raise ValueError(f"screen reply did not parse: {r.parse_error}")
                        v = r.parsed.model_dump()
                        cache.set(key, v)
                        break
                    except guards.PolicyStop:
                        stop.set()
                        raise
                    except guards.LimitReached as e:
                        stop.set()
                        with lock:
                            if not limit_err:
                                limit_err.append(e)
                        return
                    except (ValueError, RuntimeError) as e:
                        msg = str(e)
                        if attempt < 2 and any(t in msg for t in ("429", "502", "503", "504", "temporarily unavailable")):
                            time.sleep(4.0 * (attempt + 1))
                            continue
                        v = {"verdict": "error", "reason": msg[:200]}
                        break
            if v is None:
                return
            with lock:
                out[it["id"]] = v
                out_file.write(json.dumps({"id": it["id"], **v}, ensure_ascii=False) + "\n")
                out_file.flush()

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
        if limit_err:
            raise limit_err[0]

    tracing.start_run("think_screen", run_id="judge", runs_dir=run_dir)
    try:
        try:
            run_pass(items, client)
        except guards.LimitReached as e:
            if not default_client or getattr(client, "backend_name", None) != "commandcode":
                raise
            remaining = [it for it in items if it["id"] not in out]
            print(json.dumps({"screen_fallback": "openrouter-teacher", "reason": str(e)[:200], "remaining": len(remaining)}), flush=True)
            if remaining:
                run_pass(remaining, fallback_fn())
    finally:
        tracing.end_run()
        out_file.close()
    errors = Counter(v["verdict"] for v in out.values())["error"]
    if errors > MAX_ERROR_SHARE * len(items):
        raise RuntimeError(f"think screen: {errors}/{len(items)} rows errored (see {run_dir}/judge/{out_name}); nothing was kept")
    return out


def screen(items: list[dict], run_dir: Path, *, workers: int = 32, client=None, cache_path: Path = CACHE,
           fallback_fn=_openrouter_fallback) -> dict[str, dict]:
    """items [{id, notes, question, answer, think}] -> {id: {verdict: pass|fail|error, reason}}."""
    return _run_screen_pool(
        items, run_dir, prompt_template=PROMPT, prompt_id="screen_think@4", output_model=ThinkVerdict,
        out_name="screen.jsonl", key_prefix="screen:",
        format_fn=_think_text,
        workers=workers, client=client, cache_path=cache_path, fallback_fn=fallback_fn,
    )


def screen_smogon(items: list[dict], run_dir: Path, *, workers: int = 32, client=None, cache_path: Path = SMOGON_CACHE,
                  fallback_fn=_openrouter_fallback) -> dict[str, dict]:
    """Audit Smogon strategy rows (both thinking-on and agent_off) against retrieved notes via `smogon_audit.md`,
    with `pokesage-smogon-audit` (DeepSeek on Wafer), not the GLM think screen's model."""
    if client is None:
        from pokesage.llm.client import get_client
        client = get_client("pokesage-smogon-audit")
    return _run_screen_pool(
        items, run_dir, prompt_template=SMOGON_PROMPT, prompt_id="smogon_audit@1", output_model=SmogonAudit,
        out_name="smogon_screen.jsonl", key_prefix="smogon:",
        format_fn=lambda tmpl, it: (
            f"{tmpl}\n\nQuestion: {it['question']}\n\nRetrieved Sources:\n{it['notes']}\n\n"
            f"<think>\n{it.get('think') or '(thinking off)'}\n</think>\n\nCandidate Answer JSON:\n{it['answer']}"
        ),
        workers=workers, client=client, cache_path=cache_path, fallback_fn=fallback_fn,
    )

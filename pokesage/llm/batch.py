"""GLM judging through OpenRouter's Batch API (docs: openrouter.ai/docs/guides/features/batch-api). Morph's batch GLM
5.3 Flash (fp8) costs about a fifth of its live price; results arrived in about a minute (2026-11-28).

Only the transport changes: BatchClient._send queues the request body and blocks; requests that arrive within QUIET_S of
each other go as one batch; each caller gets back its reply body, shaped like a live one. So parsing, repair, verdict
caches, ledger, spend cap and policy stops all work as for a live call. Callers need one thread per item (eval grade and
the think screen do that in batch mode).

A batch can take half a day, so `python -m pokesage.eval.judge_batch` splits it: RECORD queues every request into one
batch and nothing waits; REPLAY later answers the same calls from that batch's saved results.

shortcut: the older wait-in-process path (`--batch`) is still here for batches that return in minutes; a killed process
there resubmits on the next run (pays again, cents).
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future
from datetime import datetime, timezone

import requests

from pokesage.llm import guards
from pokesage.llm.client import _system_note, body_hash
from pokesage.llm.openai_compat import OpenAICompatClient
from pokesage.tracing import current_run

URL = "https://openrouter.ai/api/v1/batches"
QUIET_S = 10.0       # a batch leaves once no new request has arrived for this long
POLL_S = 60.0        # the docs: once a minute is enough
MAX_WAIT_S = 3600.0  # then stop and say so (plan 42): a batch cannot be cancelled
FINAL = ("completed", "failed", "expired", "cancelled")

RECORD: dict | None = None   # submit mode: custom_id -> (batcher, request body); send() queues and raises Queued
REPLAY: dict | None = None   # collect mode: custom_id -> that request's result line; send() answers from it


class Queued(BaseException):
    """The request is queued for a later batch. Not an Exception: no retry or error handler may swallow it."""


def reply_body(cid: str, r: dict | None) -> dict:
    """A result line's reply body, or what a live call would have raised."""
    if r is None:
        raise RuntimeError(f"API batch: no result for request {cid}")
    if r.get("error") or (r.get("response") or {}).get("status_code") != 200:
        problem = r.get("error") or r.get("response") or {}
        raise guards.classify((r.get("response") or {}).get("status_code") or 400, json.dumps(problem))
    return r["response"]["body"]


class Batcher:
    """One per (model, provider, key) in a process, shared by every client that batches to it."""

    def __init__(self, model: str, provider: str, key: str) -> None:
        self.model, self.provider = model, provider
        self.headers = {"Authorization": f"Bearer {key}", "X-Title": "PokeSage"}
        self.lock = threading.Lock()
        self.pending: dict[str, tuple[dict, Future]] = {}
        self.last, self.log_dir, self.flusher = 0.0, None, None

    def send(self, body: dict) -> dict:
        """Blocks until this request's batch is back; raises what a live call would raise."""
        cid = body_hash(body)[:32]
        if RECORD is not None:
            RECORD[cid] = (self, body)
            raise Queued(cid)
        if REPLAY is not None:
            return reply_body(cid, REPLAY.get(cid))
        run = current_run()
        with self.lock:
            if cid not in self.pending:   # identical requests share one line
                self.pending[cid] = (body, Future())
            future = self.pending[cid][1]
            self.last, self.log_dir = time.monotonic(), run.dir if run else guards.RUNS / "no-run"
            if self.flusher is None:
                self.flusher = threading.Thread(target=self._flush, daemon=True)
                self.flusher.start()
        return future.result()

    def _flush(self) -> None:
        while True:
            time.sleep(min(QUIET_S / 4, 0.5))
            with self.lock:
                if not self.pending:
                    self.flusher = None
                    return
                if time.monotonic() - self.last < QUIET_S:
                    continue
                items, self.pending = self.pending, {}
                log_dir = self.log_dir
            threading.Thread(target=self._run, args=(items, log_dir), daemon=True).start()

    def _run(self, items: dict[str, tuple[dict, Future]], log_dir) -> None:
        try:
            results = {r.get("custom_id"): r for r in self._submit_and_wait(items, log_dir)}
            for cid, (_, future) in items.items():
                try:
                    future.set_result(reply_body(cid, results.get(cid)))
                except Exception as e:
                    future.set_exception(e)
        except BaseException as e:   # a batch-level failure belongs to every caller still waiting
            for _, future in items.values():
                if not future.done():
                    future.set_exception(e)

    def post(self, bodies: dict[str, dict]) -> str:
        """Submit one batch {custom_id: body}; its id."""
        # the docs require model and provider before requests (the body is read as a stream)
        payload = {"endpoint": "/v1/chat/completions", "model": self.model,
                   "provider": {"only": [self.provider.lower()], "allow_fallbacks": False},
                   "requests": [{"custom_id": cid, "body": body} for cid, body in bodies.items()]}
        r = requests.post(URL, headers=self.headers, json=payload, timeout=300)
        if r.status_code >= 300:
            raise guards.classify(r.status_code, r.text)
        return r.json()["id"]

    def _submit_and_wait(self, items: dict[str, tuple[dict, Future]], log_dir) -> list[dict]:
        bid, t0 = self.post({cid: body for cid, (body, _) in items.items()}), time.monotonic()
        self._log(log_dir, bid, {"status": "submitted"}, len(items), 0)
        while True:
            time.sleep(POLL_S)
            job = self._get(f"{URL}/{bid}")
            if job is not None:
                self._log(log_dir, bid, job, len(items), time.monotonic() - t0)
                if job["status"] in FINAL:
                    break
            if time.monotonic() - t0 > MAX_WAIT_S:
                raise guards.LimitReached(f"batch {bid} not finished after {MAX_WAIT_S / 60:.0f} min; it cannot be cancelled "
                                          "(GET /api/v1/batches/<id> later, or run this step again without --batch)")
        if job["status"] != "completed":
            raise guards.classify(400, f"batch {bid} {job['status']}: {json.dumps(job.get('error'))}")
        return self.results(bid, job, t0)

    def status(self, bid: str) -> dict | None:
        """The batch as it is now (one request, no waiting); None on a passing problem."""
        return self._get(f"{URL}/{bid}")

    def results(self, bid: str, job: dict, t0: float | None = None) -> list[dict]:
        """A completed batch's result lines."""
        t0 = time.monotonic() if t0 is None else t0
        if job.get("results") is not None:
            return job["results"]
        out, cursor = [], None   # a large batch pages its results
        while True:
            page = self._get(f"{URL}/{bid}/results", {"after": cursor} if cursor else None)
            if page is None:
                time.sleep(POLL_S)
                if time.monotonic() - t0 > MAX_WAIT_S:
                    raise guards.LimitReached(f"batch {bid}: results not finished downloading after {MAX_WAIT_S / 60:.0f} min")
                continue
            out += page["data"]
            if not page.get("has_more"):
                return out
            cursor = page["next_cursor"]

    def _get(self, url: str, params: dict | None = None) -> dict | None:
        """None on a passing problem (the batch is paid for: keep asking)."""
        try:
            r = requests.get(url, headers=self.headers, params=params, timeout=120)
        except requests.RequestException:
            return None
        if r.status_code in (409, 429) or r.status_code >= 500:
            return None
        if r.status_code != 200:
            raise guards.classify(r.status_code, r.text)
        return r.json()

    @staticmethod
    def _log(log_dir, bid: str, job: dict, total: int, elapsed: float) -> None:
        counts = job.get("request_counts") or {}
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "batches.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "id": bid, "status": job["status"],
                                "completed": counts.get("completed", 0), "failed": counts.get("failed", 0), "total": total,
                                "elapsed_s": round(elapsed)}) + "\n")


_BATCHERS: dict[tuple[str, str, str], Batcher] = {}


def batcher_for(model: str, provider: str, key: str) -> Batcher:
    return _BATCHERS.setdefault((model, provider, key), Batcher(model, provider, key))


class BatchClient(OpenAICompatClient):
    is_batch = True

    def __init__(self, *, batch_provider: str, **kw) -> None:
        super().__init__(**kw)
        self.batcher = batcher_for(self.model, batch_provider, self.sdk.api_key)

    def _body(self, messages, tools, schema, thinking, params) -> dict:
        # Morph returns no reasoning at all under response_format, json_schema or json_object (measured 2026-11-28: 0 of
        # 24 replies thought; without it 4 of 4), so the schema rides in the system message and _validate checks the reply
        if schema is not None:
            messages = _system_note(list(messages), "Return JSON (and nothing else) matching exactly this schema:\n"
                                    + json.dumps(schema, ensure_ascii=False))
        return super()._body(messages, tools, None, thinking, params)

    def _send(self, body: dict) -> dict:
        body = dict(body)
        body.update(body.pop("extra_body", {}))
        body.pop("provider", None)   # a batch names its provider once, at the top level
        body.pop("usage", None)
        return self.batcher.send(body)

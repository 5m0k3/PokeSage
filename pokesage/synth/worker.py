"""Run planned batches through OpenRouter (configs/synth.yaml `openrouter.models`), N at a time, resumably.

State is files: a batch is done when its output file exists (written to a temp name, then renamed, so a
crash never leaves half a file). Running again skips done batches.

No Claude model is ever called from here (CLAUDE.md). Any refusal, moderation block or policy message from
any provider is a PolicyStop: every worker stops, nothing is retried or re-routed, and POLICY_STOP.md holds
the full details. The run will not start again until a human has read that file and deleted it.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests


from pokesage.llm.guards import (BANNED, PLAN_LIMIT, SAFETY, STOP_FILE, TRANSIENT, LimitReached,  # noqa: F401
                                  PolicyStop, classify, load_env, window_spend)
from pokesage.llm.guards import account_spend as _account_spend

from .context import config

log = logging.getLogger(__name__)
PROMPTS = Path(__file__).parent / "prompts"
# STOP_FILE, SAFETY, TRANSIENT, BANNED, PLAN_LIMIT, PolicyStop, LimitReached, load_env: pokesage/llm/guards.py
MAX_FAILS = 3  # a batch that keeps failing (not a limit) is skipped after this many tries; see errors/
MAX_429 = 10   # consecutive rate limits before a model is dropped for the rest of the run (free tiers)

SAMPLE_FIELDS = {
    "job_id": {"type": "string"}, "slot": {"type": "integer"}, "twin_part": {"type": "integer"},
    "question": {"type": "string"}, "reasoning": {"type": "string"}, "answer": {"type": "string"},
    "games": {"type": "array", "items": {"type": "string"}}, "gens": {"type": "array", "items": {"type": "string"}},
    "used_alias": {"type": "string"}, "evidence": {"type": "string"},
    "skip": {"type": "boolean"}, "skip_reason": {"type": "string"},
}
SCHEMAS = {
    "generate": {"type": "object", "required": ["samples"], "additionalProperties": False, "properties": {
        "samples": {"type": "array", "items": {"type": "object", "required": list(SAMPLE_FIELDS),
                                                "additionalProperties": False, "properties": SAMPLE_FIELDS}}}},
    "judge": {"type": "object", "required": ["verdicts"], "additionalProperties": False, "properties": {
        "verdicts": {"type": "array", "items": {"type": "object", "required": ["id", "verdict", "reason"],
                                                 "additionalProperties": False, "properties": {
                                                     "id": {"type": "string"},
                                                     "verdict": {"type": "string", "enum": ["pass", "fail"]},
                                                     "reason": {"type": "string"},
                                                     # the pilot judge (Opus) also grades each sample on the
                                                     # /synth-review rubric, so the comparison sees more than
                                                     # pass/fail; optional, so a cheap judge may omit it
                                                     "scores": {"type": "object", "additionalProperties": False,
                                                                "properties": {k: {"type": "boolean"} for k in
                                                                               ("grounded", "correct_gen",
                                                                                "self_contained", "persona", "tier",
                                                                                "trap", "clean", "useful")}}}}}}},
}
DIRS = {"generate": ("batches", "raw"), "judge": ("judge_batches", "judged")}

# --- Chat-completions backend: every model in configs/synth.yaml `openrouter.models`, each served by the
# provider it names (`provider:`, default openrouter); URL, key and spending windows are in `providers:` ---
OR_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_NAMES = ("OPENROUTER_API_KEY", "OPENROUTER_KEY", "openrouter_key", "openrouter_api_key")


def or_models() -> dict:
    return (config().get("openrouter") or {}).get("models") or {}


def provider_of(reg: dict | None) -> str:
    return (reg or {}).get("provider", "openrouter")


def provider_cfg(name: str) -> dict:
    return ((config().get("providers") or {}).get(name)) or {}


def or_key(provider: str = "openrouter") -> str:
    load_env()
    names = provider_cfg(provider).get("key") or (KEY_NAMES if provider == "openrouter" else ())
    return next((os.environ[k] for k in names if os.environ.get(k)), "")


def is_peak(provider: str, when: datetime) -> bool:
    """Inside the provider's peak-price hours (UTC, weekdays)? CommandCode doubles DeepSeek's price then."""
    cfg = provider_cfg(provider)
    return when.weekday() < 5 and any(a <= when.hour < b for a, b in cfg.get("peak_utc") or [])


def price(u: dict, reg: dict, when: datetime) -> float:
    """$ for one call from its token usage and the model's `rates` ($/M; cached input at its own rate, x peak_x
    in peak hours). Used when the provider reports no cost (CommandCode)."""
    r = reg.get("rates") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    usd = ((u.get("prompt_tokens", 0) - cached) * r.get("in", 0) + cached * r.get("cached", r.get("in", 0))
           + u.get("completion_tokens", 0) * r.get("out", 0)) / 1e6
    return usd * (r.get("peak_x", 1) if is_peak(provider_of(reg), when) else 1)


def render(batch: dict) -> str:
    """The user message: one <job> block per job, source last so the slots are read first."""
    parts = []
    for j in batch["jobs"]:
        if batch["kind"] == "generate":
            keys = ("slot", "persona", "complexity", "use_alias", "twin", "premise", "avoid",  # avoid: last failure
                    "qtype", "difficulty", "origin")  # eval v3 slots only
            slots = [{k: s[k] for k in keys if k in s} for s in j["slots"]]
            meta = (f"<doc_type>{j['doc_type']}</doc_type>\n<title>{j['title']}</title>\n"
                    + (f"<part>{j['part']}</part>\n" if j.get("part", "1/1") != "1/1" else "")  # a section of a longer page
                    + f"<games>{json.dumps(j['games'])}</games>\n<gens>{json.dumps(j['gens'])}</gens>\n"
                    f"<aliases>{json.dumps(j['aliases'], ensure_ascii=False)}</aliases>\n"
                    f"<slots>{json.dumps(slots)}</slots>")
        else:
            meta = f"<samples>{json.dumps(j['samples'], ensure_ascii=False)}</samples>"
        ref = f'\n<facts>\n{j["facts"]}\n</facts>' if j.get("facts") else ""  # L4 reference data (facts.py)
        if j.get("already_asked"):  # eval set: fresh questions, not paraphrases of training
            ref += f'\n<already_asked>{json.dumps(j["already_asked"], ensure_ascii=False)}</already_asked>'
        parts.append(f'<job id="{j["job_id"]}">\n{meta}\n<source>\n{j["source"]}\n</source>{ref}\n</job>')
    return "\n\n".join(parts)


def or_payload(batch: dict, effort: str, reg: dict) -> dict:
    name = batch.get("prompt") or ("generate.md" if batch["kind"] == "generate" else "judge.md")  # Runner.prompts
    system = (PROMPTS / name).read_text(encoding="utf-8")
    schema = SCHEMAS[batch["kind"]]
    if reg.get("structured", True):
        fmt = {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}
    else:  # no strict mode on this model: the schema rides in the prompt, JSON mode keeps the shape
        system += ("\n\n# Output schema\n\nReturn JSON (and nothing else) matching exactly this schema:\n"
                   + json.dumps(schema, ensure_ascii=False))
        fmt = {"type": "json_object"}
    payload = {"model": reg["id"], "messages": [{"role": "system", "content": system},
                                                {"role": "user", "content": render(batch)}],
               # max_tokens is RESERVED against the account's credit while a call is in flight: a verdict list is
               # ~2k tokens, so judges get a small cap (four parallel 20k-token Opus reservations got 402s)
               "response_format": fmt,
               "max_tokens": reg.get("max_tokens", 20000 if batch["kind"] == "generate" else 8000)}
    if provider_of(reg) == "openrouter":  # OpenRouter-only fields
        payload["usage"] = {"include": True}
        if reg.get("reasoning", True):
            payload["reasoning"] = {"effort": effort}
    elif reg.get("reasoning_effort"):  # the OpenAI-standard field, where the provider accepts it
        re_ = reg["reasoning_effort"]
        payload["reasoning_effort"] = re_ if isinstance(re_, str) else effort   # a string: this model's own level
    return payload


_or_fail = classify  # moved to pokesage/llm/guards.py


def _or_content(data: dict, reg: dict | None = None, when: datetime | None = None) -> dict:
    """The model's JSON reply -> {structured_output, usage, total_cost_usd} (records() and the ledger read it)."""
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = (msg.get("content") or "").strip()
    m = re.search(r"\{.*\}", content, re.S)  # some models fence or preamble the JSON
    try:
        obj = json.loads(m.group(0) if m else content)
    except (json.JSONDecodeError, TypeError):
        detail = json.dumps(ch, ensure_ascii=False)  # finish=error: the provider's reason sits in the choice
        # never the model's own reasoning: 2026-11-08 a plan about the Dream World's "safeguards" halted the run
        said = json.dumps({**ch, "message": {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}},
                          ensure_ascii=False)
        if SAFETY.search(content) or SAFETY.search(said):  # a refusal in plain text or in the error object
            raise PolicyStop(f"model refused (finish={ch.get('finish_reason')}): {detail}") from None
        err = RuntimeError(f"no JSON in reply (finish={ch.get('finish_reason')}): "
                           f"{content[:200] if content else detail[:400]}")
        err.transient = False
        err.truncated = ch.get("finish_reason") == "length"  # reasoning ate the output budget
        raise err
    u = data.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    return {"structured_output": obj,
            "usage": {"input_tokens": u.get("prompt_tokens", 0), "cache_read": 0, "cache_write": 0,
                      "output_tokens": u.get("completion_tokens", 0),
                      "thinking": det.get("reasoning_tokens", 0)},
            "total_cost_usd": u.get("cost") or (price(u, reg, when or datetime.now(timezone.utc)) if reg else 0)}


def call_openrouter(batch: dict, effort: str, timeout: int) -> dict:
    """One chat-completions call -> {structured_output, usage, total_cost_usd}. Raises LimitReached (out of
    credit), PolicyStop (any refusal or moderation signal), or RuntimeError (transient=True/False)."""
    reg = or_models().get(batch["model"])
    if not reg:
        raise RuntimeError(f"model '{batch['model']}' is not in configs/synth.yaml openrouter.models")
    if reg["id"].lower().startswith(BANNED):
        raise RuntimeError(f"model '{reg['id']}' is banned from automation (CLAUDE.md)")
    prov = provider_of(reg)
    key = or_key(prov)
    if not key:
        raise RuntimeError(f"no {prov} key in .env (configs/synth.yaml providers.{prov}.key)")
    started = datetime.now(timezone.utc)
    try:
        r = requests.post(provider_cfg(prov).get("url", OR_URL), json=or_payload(batch, effort, reg),
                          timeout=timeout, headers={"Authorization": f"Bearer {key}", "X-Title": "PokeSage"})
    except requests.RequestException as e:
        err = RuntimeError(f"API: {e}")
        err.transient = True
        raise err
    if r.status_code != 200:
        raise _or_fail(r.status_code, r.text)
    data = r.json()
    if data.get("error"):
        raise _or_fail(200, json.dumps(data["error"]))
    ch = (data.get("choices") or [{}])[0]
    if ch.get("finish_reason") == "content_filter" or (ch.get("message") or {}).get("refusal"):
        raise PolicyStop(f"moderation refusal (finish={ch.get('finish_reason')}): {json.dumps(ch)}")
    return _or_content(data, reg, started)


def records(batch: dict, out: dict) -> list[dict]:
    """Model output -> rows to keep, each carrying its slot's plan (persona, tier, premise...).

    A generated row's id ends with @<model>.<attempt>: the pilot runs the same slot on several models, and a
    bare @<attempt> id would let one model's judge verdict answer for another (that is how the first Haiku vs
    Sonnet pilot got contaminated). Judge payloads never carry these ids: plan_judging swaps in short blind
    ids and the batch's `id_map` swaps them back here, so the judge cannot tell who wrote a sample."""
    if batch["kind"] == "judge":
        blind = batch.get("id_map") or {}
        rows = []
        for v in out["structured_output"]["verdicts"]:
            row = {"id": blind.get(v["id"], v["id"]), "verdict": v["verdict"], "reason": v["reason"],
                   "judge": batch["model"]}
            if v.get("scores"):
                row["scores"] = v["scores"]
            rows.append(row)
        return rows
    plan = {(j["job_id"], s["slot"]): (j, s) for j in batch["jobs"] for s in j["slots"]}
    rows = []
    for smp in out["structured_output"]["samples"]:
        if (smp["job_id"], smp["slot"]) not in plan:
            continue  # a slot the model made up
        j, s = plan[(smp["job_id"], smp["slot"])]
        key = f"{j['job_id']}/{s['slot']}"
        rows.append({"id": f"{key}.{smp['twin_part']}@{batch['model']}.{batch['attempt']}", "slot_key": key,
                     "batch_id": batch["batch_id"], "model": batch["model"], "attempt": batch["attempt"],
                     "bucket": j["bucket"], "doc": j["doc"], "doc_type": j["doc_type"], "title": j["title"],
                     "persona": s["persona"], "complexity": s["complexity"], "premise": s["premise"],
                     "twin": s["twin"], **{k: s[k] for k in ("qtype", "difficulty", "origin") if k in s},
                     **({"docs": j["docs"]} if j.get("docs") else {}), **smp})
    return rows


def write_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def write_stop(batch: dict, err: Exception) -> None:
    """Everything a human needs to judge a policy event, in one file that blocks every later run."""
    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    reg = or_models().get(batch["model"], {})
    excerpt = render(batch)[:3000]
    with STOP_FILE.open("a", encoding="utf-8") as f:  # append: two workers may hit it at once
        f.write(f"# POLICY STOP {datetime.now(timezone.utc).isoformat()}\n\n"
                f"- model: `{batch['model']}` ({reg.get('id', '?')})\n- batch: `{batch['batch_id']}` "
                f"({batch['kind']})\n\n## Full response / error\n\n```\n{err}\n```\n\n"
                f"## Prompt excerpt (first 3,000 chars of the user message)\n\n```\n{excerpt}\n```\n\n"
                "Every worker stopped. Nothing was retried or sent to another model. Read this, decide what to "
                "do, then delete this file to allow runs again.\n\n")


def split(batch: dict) -> list[dict]:
    """A batch cut off by the output limit -> two halves (by job, or by slot for a one-job batch); [] if it
    holds a single slot. The halves' ids are the original's plus a/b, so the stem keeps its bucket-model-hash
    shape and pending() can tell the original was split."""
    jobs = batch["jobs"]
    if len(jobs) > 1:
        halves = [jobs[:len(jobs) // 2], jobs[len(jobs) // 2:]]
    elif len(jobs[0]["slots"]) > 1:
        sl = jobs[0]["slots"]
        halves = [[{**jobs[0], "slots": sl[:len(sl) // 2]}], [{**jobs[0], "slots": sl[len(sl) // 2:]}]]
    else:
        return []
    return [{**batch, "batch_id": batch["batch_id"] + x, "jobs": h} for x, h in zip("ab", halves)]


def account_spend() -> list[tuple[datetime, str, float]]:
    """Every ledgered call across data/synth and runs/ (guards.account_spend); old synth rows name no provider."""
    return _account_spend(lambda row: provider_of(or_models().get(row.get("model"))))


class Runner:
    def __init__(self, root: Path, workers: int, effort: str, timeout: int, call=call_openrouter,
                 budget_usd: float | None = None, offpeak_only: bool = False, prompts: dict | None = None) -> None:
        self.root, self.workers, self.effort, self.timeout, self.call = root, workers, effort, timeout, call
        self.prompts = prompts or {}  # kind -> prompt file for this root (eval v3: its own generate and screen)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.cooldown_until = 0.0  # shared: one 429 slows every worker, so N effectively drops while it lasts
        self.limit_message = ""
        self.done = 0
        # budget: what this dir's ledger has spent, plus a reservation per in-flight call. shortcut: the
        # reservation is the model's dearest call so far (0 before its first), so the cap can be overshot by one
        # call per model (cents on flash models); use /api/v1/models prices if the budget ever gets tight.
        self.budget = budget_usd
        self.spent = sum(json.loads(line)["cost_usd"] for line in (root / "ledger.jsonl").open(encoding="utf-8")) \
            if (root / "ledger.jsonl").exists() else 0.0
        self.reserved = 0.0
        self.dearest: dict[str, float] = {}
        self.offpeak_only = offpeak_only
        self.history = account_spend()   # account-wide calls, for the provider's 5-hour/weekly caps
        self.n429: dict[str, int] = {}  # consecutive rate limits per model
        self.dropped: set[str] = set()   # models given up on for this run (MAX_429)

    def pending(self, kind: str, bucket: str | None = None, model: str | None = None) -> list[Path]:
        src, dst = DIRS[kind]
        out = []
        # bucket order of configs/synth.yaml (the plan's A2 -> A8), so finished buckets become usable one by one;
        # stems are "[retry-]<bucket>-<model>-<hash>" and bucket names have no "-"
        rank = {b: i for i, b in enumerate(config()["buckets"])}
        key = lambda p: (rank.get(p.stem.removeprefix("retry-").split("-")[0], len(rank)), p.stem)  # noqa: E731
        for p in sorted((self.root / src).glob("*.json"), key=key):
            if (self.root / dst / f"{p.stem}.jsonl").exists() or self.fails(p.stem) >= MAX_FAILS \
                    or (self.root / src / f"{p.stem}a.json").exists():  # truncated once and split in two
                continue
            if bucket and f"{bucket}-" not in p.stem:
                continue
            if getattr(self, "retries_only", False) and not p.stem.startswith("retry-"):
                continue  # a re-scan's regenerations, without starting any bucket's first attempts
            # stem = "[retry-]<bucket>-<model>-<hash>": bucket and hash have no "-", the model may ("glm-flash"),
            # so compare the whole middle part (a substring test would let "glm" also pick up "glm-flash")
            if model and p.stem.removeprefix("retry-").split("-", 1)[-1].rsplit("-", 1)[0] != model:
                continue
            out.append(p)
        return out

    def fails(self, batch_id: str) -> int:
        p = self.root / "errors" / f"{batch_id}.txt"
        return len(p.read_text(encoding="utf-8").split("\n---\n")) - 1 if p.exists() else 0

    def ledger(self, row: dict) -> None:
        with self.lock, (self.root / "ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def error(self, batch: dict, msg: str) -> None:
        (self.root / "errors").mkdir(exist_ok=True)
        with (self.root / "errors" / f"{batch['batch_id']}.txt").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} {msg}\n---\n")
        log.warning("batch %s failed: %s", batch["batch_id"], msg[:200])

    def reserve(self, model: str) -> float | None:
        """Hold budget for one call, or None (and stop the run) if it would pass this run's cap, the provider's
        5-hour or weekly cap (account-wide, from every ledger), or start in peak hours under --offpeak-only."""
        prov = provider_of(or_models().get(model))
        cfg, now = provider_cfg(prov), datetime.now(timezone.utc)
        with self.lock:
            est = self.dearest.get(model, 0.0)
            stop = None
            if self.budget is not None and self.spent + self.reserved + est > self.budget:
                stop = (f"budget cap ${self.budget:.2f} reached (spent ${self.spent:.2f} + "
                        f"${self.reserved:.2f} in flight); raise --budget-usd to continue")
            elif self.offpeak_only and is_peak(prov, now):
                end = next(b for a, b in cfg["peak_utc"] if a <= now.hour < b)
                stop = f"{prov} peak hours (2x price); --offpeak-only resumes after {end:02d}:00 UTC"
            else:
                spend = window_spend(self.history, prov, now)
                for name, cap in (("5h", cfg.get("window_usd")), ("week", cfg.get("week_usd"))):
                    used, frees = spend[name]
                    if cap and used + self.reserved + est > cap:
                        stop = (f"{prov} {name} window: ${used:.2f} spent + ${self.reserved:.2f} in flight of our "
                                f"${cap:.2f} guard; room frees from {frees:%Y-%m-%d %H:%M} UTC")
                        break
            if stop:
                self.limit_message = stop
                self.stop.set()
                return None
            self.reserved += est
            return est

    def one(self, path: Path) -> None:
        batch = json.loads(path.read_text(encoding="utf-8"))
        if self.prompts.get(batch["kind"]):
            batch["prompt"] = self.prompts[batch["kind"]]
        dst = self.root / DIRS[batch["kind"]][1] / f"{batch['batch_id']}.jsonl"
        for attempt in range(5):
            if self.stop.is_set() or batch["model"] in self.dropped:
                return
            wait = self.cooldown_until - time.time()
            if wait > 0:
                time.sleep(wait)
            est = self.reserve(batch["model"])
            if est is None:
                return
            t0 = time.time()
            try:
                out = self.call(batch, self.effort, self.timeout)
            except PolicyStop as e:
                self.stop.set()
                write_stop(batch, e)
                self.limit_message = f"POLICY STOP on {batch['model']} ({batch['batch_id']}): see {STOP_FILE}"
                log.error(self.limit_message)
                return
            except LimitReached as e:
                self.limit_message = str(e)
                self.stop.set()
                return
            except RuntimeError as e:
                with self.lock:
                    self.reserved -= est
                    self.n429[batch["model"]] = self.n429.get(batch["model"], 0) + 1 \
                        if getattr(e, "status", 0) == 429 else 0
                    if self.n429[batch["model"]] >= MAX_429:
                        self.dropped.add(batch["model"])
                        log.warning("model %s dropped for this run after %d rate limits in a row",
                                    batch["model"], MAX_429)
                        return
                if getattr(e, "truncated", False) and batch["kind"] == "generate" and (halves := split(batch)):
                    for h in halves:  # cut off by the output limit: two smaller calls instead of a failure
                        (self.root / DIRS["generate"][0] / f"{h['batch_id']}.json").write_text(
                            json.dumps(h, ensure_ascii=False), encoding="utf-8")
                    log.warning("batch %s truncated; split into %sa/b (next pass)", batch["batch_id"],
                                batch["batch_id"])
                    with self.lock:
                        self.done += 1  # progress, so the run makes another pass for the halves
                    return
                if getattr(e, "transient", False) and attempt < 4:
                    log.warning("batch %s: transient API error, backing off (try %d): %s", batch["batch_id"],
                                attempt + 1, str(e)[:200])  # visible, so a wave monitor can stop on API trouble
                    with self.lock:  # back off everyone, with jitter so workers don't retry in lockstep
                        self.cooldown_until = max(self.cooldown_until, time.time() + 15 * 2 ** attempt + random.random() * 10)
                    continue
                self.error(batch, str(e))
                return
            cost = out.get("total_cost_usd", 0)
            with self.lock:
                self.reserved -= est
                self.spent += cost
                self.history.append((datetime.now(timezone.utc), provider_of(or_models().get(batch["model"])), cost))
                self.dearest[batch["model"]] = max(self.dearest.get(batch["model"], 0.0), cost)
                self.n429[batch["model"]] = 0
            try:
                rows = records(batch, out)
            except (KeyError, TypeError) as e:  # 2026-11-08: a reply without "samples" crashed the whole run
                rows = None
                got = json.dumps(out.get("structured_output"), ensure_ascii=False)[:600]  # what came instead
                self.error(batch, f"malformed structured output (missing {e}); retried next pass; got: {got}")
            if rows is not None:
                write_atomic(dst, rows)
            u = out.get("usage", {})
            self.ledger({"ts": datetime.now(timezone.utc).isoformat(), "batch_id": batch["batch_id"],
                         "kind": batch["kind"], "model": batch["model"], "cost_usd": cost,
                         "provider": provider_of(or_models().get(batch["model"])),
                         "input": u.get("input_tokens", 0), "cache_read": u.get("cache_read", 0),
                         "cache_write": u.get("cache_write", 0), "output": u.get("output_tokens", 0),
                         "thinking": u.get("thinking", 0), "secs": round(time.time() - t0, 1)})
            with self.lock:
                self.done += rows is not None
            return

    def run(self, kind: str, bucket: str | None = None, max_calls: int | None = None,
            model: str | None = None) -> int:
        """Run every pending batch of one kind; returns how many finished. Stops early on a limit, the
        budget cap or a policy stop, and refuses to start while POLICY_STOP.md exists."""
        if STOP_FILE.exists():
            self.limit_message = f"{STOP_FILE} exists: a policy event is unresolved. Read it, then delete it."
            self.stop.set()
            return 0
        todo = self.pending(kind, bucket, model)[:max_calls]
        if not todo:
            return 0
        log.info("%s: %d batches, %d workers", kind, len(todo), self.workers)
        before = self.done
        with ThreadPoolExecutor(self.workers) as ex:
            for i, _ in enumerate(ex.map(self.one, todo), 1):
                if i % 25 == 0:
                    log.info("%s: %d/%d", kind, i, len(todo))
        return self.done - before

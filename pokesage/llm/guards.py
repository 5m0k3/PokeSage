"""Safety stop, limit detection and spending windows shared by every model caller (synth worker, agent client).

Moved here from pokesage/synth/worker.py (M0, 2026-11-13) so the data generator and the agents classify provider
errors the same way and count spend against the same account-wide windows. worker.py re-imports these names.

Project rule (CLAUDE.md): any refusal, moderation block or policy message is a PolicyStop. The whole run stops,
nothing is retried or re-routed, and POLICY_STOP.md holds the full details until a human deletes it.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from pokesage.ingest.common import PROJECT_ROOT

STOP_FILE = PROJECT_ROOT / "data" / "synth" / "POLICY_STOP.md"  # one file blocks every run: synth and agents
RUNS = PROJECT_ROOT / "runs"
TRANSIENT = re.compile(r"overloaded|rate.?limit|429|529|503|timed? ?out|ECONNRESET|network", re.I)
# a provider's safety system or the model itself declined: never worked around, always a full stop
# Refusal phrases need the model as subject ("I can't help"): game text says "Pressing A won't help" or "Pikachu refuses
# to evolve", and that stopped the Japan box's Phase 1 for nothing (2026-11-23).
SAFETY = re.compile(r"flagged|moderation|/legal/aup|usage polic|content.?polic|\brefusal\b|"
                    r"\bI(?:['’]m| am)? (?:(?:must|have to|will) )?refuse\b|"
                    r"\bI(?:['’]m| am)? (?:can['’]t|cannot|won['’]t|unable to) (?:help|assist|comply|provide)", re.I)
# a burst limit that clears within a minute (OpenRouter: "limited to 100 requests per minute"), even when it says "limit
# exceeded": retried, never read as a spent plan
PER_MINUTE = re.compile(r"per minute", re.I)
BANNED = ("anthropic/", "claude")  # no Claude in automation (CLAUDE.md); CommandCode lists bare "claude-*" ids
# a plan's spending cap, not a burst rate limit: stop cleanly instead of backing off and retrying
PLAN_LIMIT = re.compile(r"quota|usage limit|spend(?:ing)? limit|credit|weekly|window|limit (?:reached|exceeded)|insufficient", re.I)


class LimitReached(Exception):
    """Out of credit, or a spending window would be passed. The run stops cleanly and can resume later."""


class PolicyStop(Exception):
    """A refusal or moderation/policy signal. Stops the whole run; see STOP_FILE."""


def load_env() -> None:
    """Read PROJECT_ROOT/.env (KEY=VALUE lines, .gitignored) into the environment, overwriting nothing."""
    p = PROJECT_ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def banned(model_id: str) -> bool:
    return model_id.lower().startswith(BANNED)


def classify(status: int, text: str) -> Exception:
    """An HTTP error from a provider -> LimitReached, PolicyStop, or RuntimeError with .transient set."""
    # 402 "in_flight_budget_exhausted": parallel calls have credit reserved and a new one does not fit YET;
    # it clears as they finish, so it is a back-off-and-retry, not an empty account
    in_flight = status == 402 and "in_flight" in text
    if (
        status in (401, 402) and not in_flight
        or status == 429 and PLAN_LIMIT.search(text) and not PER_MINUTE.search(text)
        or status == 400 and re.search(r"insufficient credits?|out of credits?|usage limit|spend(?:ing)? limit|quota exceeded", text, re.I)
    ):
        return LimitReached(f"API {status}: {text[:300]}")
    if status == 403 and os.environ.get("POLICY_403") == "error":
        # M7 box only (scripts/m7/env.sh; user 2026-11-22: nothing may interrupt the box run): the row fails and is
        # logged, health.py alerts the operator, the run goes on. Everywhere else a 403 stays a full stop.
        err = RuntimeError(f"API 403 (not a stop: POLICY_403=error): {text[:300]}")
        err.status, err.transient = 403, False
        return err
    if status == 403 or SAFETY.search(text):
        return PolicyStop(f"API {status}: {text}")  # full text: it goes into POLICY_STOP.md
    err = RuntimeError(f"API {status}: {text[:300]}")
    err.status = status
    err.transient = in_flight or status == 429 or status >= 500 or bool(TRANSIENT.search(text))
    return err


def refusal(text: str) -> Exception:
    """Our model declined -> PolicyStop. On the M7 box (scripts/m7/env.sh: POLICY_REFUSAL=error; user 2026-11-23: our own
    open-weight model on our own GPU, no provider involved) the row fails instead and health.py alerts the operator."""
    if os.environ.get("POLICY_REFUSAL") == "error":
        err = RuntimeError(f"model refused (not a stop: POLICY_REFUSAL=error): {text[:300]}")
        err.transient = False
        return err
    return PolicyStop(text)


def write_stop(header: dict, err: Exception, excerpt: str) -> None:
    """Everything a human needs to judge a policy event, in one file that blocks every later run."""
    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    meta = "\n".join(f"- {k}: `{v}`" for k, v in header.items())
    with STOP_FILE.open("a", encoding="utf-8") as f:  # append: two workers may hit it at once
        f.write(f"# POLICY STOP {datetime.now(timezone.utc).isoformat()}\n\n{meta}\n\n## Full response / error\n\n"
                f"```\n{err}\n```\n\n## Prompt excerpt (first 3,000 chars)\n\n```\n{excerpt[:3000]}\n```\n\n"
                "Every worker stopped. Nothing was retried or sent to another model. Read this, decide what to "
                "do, then delete this file to allow runs again.\n\n")


def cost_usd(usage: dict, rates: dict, peak: bool = False) -> float:
    """$ for one call from OpenAI-style usage and $/M `rates` {in, cached, out, peak_x}. CommandCode reports no
    cost, so this is the cost of record."""
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    usd = ((usage.get("prompt_tokens", 0) - cached) * rates.get("in", 0) + cached * rates.get("cached", rates.get("in", 0))
           + usage.get("completion_tokens", 0) * rates.get("out", 0)) / 1e6
    return usd * (rates.get("peak_x", 1) if peak else 1)


def account_spend(resolve: Callable[[dict], str] = lambda row: "openrouter",
                  roots: tuple[Path, ...] = (PROJECT_ROOT / "data" / "synth", RUNS)) -> list[tuple[datetime, str, float]]:
    """(time, provider, $) of every call in every ledger.jsonl under data/synth and runs/: a plan's 5-hour and
    weekly caps are per account, so data generation and agent runs count against the same windows.
    `resolve` names the provider for old rows that lack a `provider` field."""
    out = []
    for root in roots:
        if not root.exists():
            continue
        for f in root.rglob("ledger.jsonl"):
            for line in f.open(encoding="utf-8"):
                row = json.loads(line)
                if row.get("cost_usd"):
                    out.append((datetime.fromisoformat(row["ts"]), row.get("provider") or resolve(row), row["cost_usd"]))
    return out


def window_spend(history: list[tuple[datetime, str, float]], provider: str, now: datetime) -> dict:
    """Spend in the last 5 hours and 7 days (rolling: never less than a fixed window that started inside it),
    and when the oldest call of each window drops out."""
    out = {}
    for name, span in (("5h", timedelta(hours=5)), ("week", timedelta(days=7))):
        rows = [(t, c) for t, p, c in history if p == provider and t > now - span]
        out[name] = (sum(c for _, c in rows), min((t for t, _ in rows), default=now) + span)
    return out


def window_block(history: list[tuple[datetime, str, float]], provider: str, caps: dict, now: datetime,
                 extra: float = 0.0) -> str | None:
    """A reason to stop if one more call (estimated at `extra` $) would pass the 5-hour or weekly guard, else None."""
    spend = window_spend(history, provider, now)
    for name, cap in (("5h", caps.get("window_usd")), ("week", caps.get("week_usd"))):
        used, frees = spend[name]
        if cap and used + extra > cap:
            return (f"{provider} {name} window: ${used:.2f} spent of our ${cap:.2f} guard; "
                    f"room frees from {frees:%Y-%m-%d %H:%M} UTC")
    return None


_METERS: dict[tuple[datetime, tuple[str, ...]], float] = {}   # (since, backends) -> $, shared by every client here
_METER_LOCK = threading.Lock()


def spend_since(since: datetime, backends: tuple[str, ...]) -> float:
    """$ spent on `backends` since `since`: every ledger read once per process, then meter_add keeps it current (an agent
    run builds many clients, and each one's own history would miss the others' calls)."""
    with _METER_LOCK:
        if (since, backends) not in _METERS:
            _METERS[since, backends] = sum(c for t, p, c in account_spend() if p in backends and t >= since)
        return _METERS[since, backends]


def meter_add(provider: str, cost: float, at: datetime) -> None:
    with _METER_LOCK:
        for since, backends in _METERS:
            if provider in backends and at >= since:
                _METERS[since, backends] += cost

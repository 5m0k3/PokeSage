"""Quality alerts for a live Dataset C run (plan 38), read from the files the run writes; no model is called. The monitor
(scripts/monitor_teacher.sh) prints these every interval, so a run going bad is seen while it runs, not at `finish`.

Over the last WINDOW results: code-check failures (the part's own check: C1 rationale, C2 grounded; other parts skip) above
30%; instruction talk in returned thinks above 5% (DeepSeek narrated its prompt in 42/200 C2 thinks before plan 38's fix).
Whole run: GLM screen `fail` above 15%; retries (429s, 5xx) above 5% of calls; account-wide spend in the last 5 h above
80% of the guard (only providers that have a window: CommandCode); total spend above 80% of configs/llm.yaml `spend_cap`.

    python -m pokesage.synth.alerts DIR   # the spend-vs-cap line, then one "!! ..." line per alert
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pokesage import settings
from pokesage.synth import validate

WINDOW = 100


def _rows(f: Path) -> list[dict]:
    return [json.loads(line) for line in f.open(encoding="utf-8") if line.strip()] if f.exists() else []


def _check(part: str, job: dict, res: dict) -> list[str]:
    if part == "c1":
        return validate.rationale_problems(res["content"].strip(), job["source"], job["gold"], job["question"])
    if part == "c2":
        from pokesage.synth import c2
        return c2.check(job, res)[1]
    if part == "c4":
        from pokesage.synth import trajectories
        return trajectories.check(job, res)[1]
    return []


def _c4_thinks(res: dict) -> str:
    raw = res.get("content") or ""
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and isinstance(obj.get("turn_thinks"), list):
            return "\n".join(str(t) for t in obj["turn_thinks"])
    except ValueError:
        pass
    return raw


def _c5_alerts(d: Path) -> tuple[list[str], list[str | None], int, int]:
    res = _rows(d / "results.jsonl")[-WINDOW:]
    out = []
    if res:
        bad = sum(bool(r.get("error")) and not str(r.get("error")).startswith("judge:") for r in res)
        if bad > 0.30 * len(res):
            out.append(f"!! run errors on {bad}/{len(res)} of the latest results (> 30%): read DIR/results.jsonl")
    spans = [s.get("attrs") or {} for s in _rows(d / "trace.jsonl")
             if (s.get("name") or "").startswith("llm ") and (s.get("attrs") or {}).get("node") != "judge"][-WINDOW:]
    thinks = [((a.get("langfuse.observation.output") or {}).get("reasoning") or "") for a in spans]
    retries = sum(a.get("retries", 0) for a in spans)
    return out, thinks, len(spans), retries


def _spend() -> list:
    from pokesage.llm import guards
    return guards.account_spend(lambda row: "commandcode")


def _capped(spend: list) -> tuple[float, float] | None:
    """($ spent against the total cap, the cap), or None when no cap is configured."""
    cap = settings.load("llm").spend_cap
    if not cap:
        return None
    return sum(c for t, p, c in spend if p in cap.backends and t >= cap.since), cap.usd


def cap_line(spend: list | None = None) -> str:
    got = _capped(_spend() if spend is None else spend)
    return f"spend ${got[0]:.3f} / cap ${got[1]:.2f}" if got else ""


def alerts(d: Path, window_usd: float = 16.0, spend: list | None = None) -> list[str]:
    is_c5 = (d / "manifest.json").exists() and ("-s2a-" in d.name or "-s2-" in d.name)
    part = "c1" if d.name.startswith("c1_think") else "c2" if d.name.startswith("c2") else "c4" if d.name.startswith("c4") else "c5" if is_c5 else ""
    out: list[str] = []
    if part == "c5":
        c5_out, thinks, calls, retries = _c5_alerts(d)
        out.extend(c5_out)
    else:
        jobs = {j["id"]: j for j in _rows(d / ("runs.jsonl" if part == "c4" else "jobs.jsonl"))}
        res = [r for r in _rows(d / "results.jsonl") if r.get("ok")][-WINDOW:]
        if part and res:
            bad = sum(bool(_check(part, jobs[r["id"]], r)) for r in res if r["id"] in jobs)
            if bad > 0.30 * len(res):
                out.append(f"!! code checks fail on {bad}/{len(res)} of the latest results (> 30%): read DIR/results.jsonl")
        thinks = [r.get("reasoning") if part == "c2" else _c4_thinks(r) if part == "c4" else r.get("content") for r in res]
        calls, retries = len(_rows(d / "ledger.jsonl")), len(_rows(d / "retries.jsonl"))
    meta = sum(bool(t and validate.META_TALK.search(t)) for t in thinks)
    if thinks and meta > 0.05 * len(thinks):
        out.append(f"!! instruction talk in {meta}/{len(thinks)} of the latest thinks (> 5%): the prompt leaks")
    sc = _rows(d / "judge" / "screen.jsonl")
    fails = sum(r.get("verdict") == "fail" for r in sc)
    if len(sc) >= 20 and fails > 0.15 * len(sc):
        out.append(f"!! GLM screen fails {fails}/{len(sc)} (> 15%)")
    total_calls = calls + (retries if part != "c5" else 0)
    if total_calls >= 50 and retries > 0.05 * total_calls:
        out.append(f"!! retries {retries} of {total_calls} calls (> 5%): 429s or upstream errors")
    led = _rows(d / "ledger.jsonl")
    prov = led[-1].get("provider") if led else None
    if not prov and part and part != "c5":
        from pokesage.synth import teacher, worker
        prov = worker.provider_of(teacher.teacher(part)[1])
    elif not prov and part == "c5":
        prov = "openrouter-teacher"
    prov = prov or "commandcode"
    if spend is None:
        spend = _spend()
    windowed = {name for name, b in settings.load("llm").backends.items() if b.window_usd}
    now = datetime.now(timezone.utc)
    provs = {prov} | ({r.get("provider") for r in led if r.get("provider")} if part == "c5" else set())
    for p in sorted(provs & windowed):
        w = sum(c for t, pr, c in spend if pr == p and t > now - timedelta(hours=5))
        if w > 0.8 * window_usd:
            out.append(f"!! {p} 5 h window spend ${w:.2f} (> 80% of ${window_usd:.0f}): the guard will stop calls soon")
    if (got := _capped(spend)) and got[0] > 0.8 * got[1]:
        out.append(f"!! total spend ${got[0]:.2f} (> 80% of the ${got[1]:.2f} cap): calls stop at the cap")
    return out


if __name__ == "__main__":
    spend = _spend()
    for line in [cap_line(spend), *alerts(Path(sys.argv[1]), spend=spend)]:
        if line:
            print(line, flush=True)

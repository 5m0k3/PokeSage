"""Regenerate one bucket x tier of Dataset A with another model, without re-planning (plan 15, phase C).

`manifest` must never run again: it re-plans from today's text and deletes finished batches. So a slice is
redone from the jobs already planned: the bucket's first-attempt batches are read, only the rule's tier slots
are kept, and the jobs are re-packed into a separate root (configs/synth.yaml `replace`). The normal `run` loop
then generates, checks and retries there (`run --pilot <name>`), and `build` swaps the slice: every old row of
that bucket x tier is dropped and only the new root's passing rows go in (no fallback to the old rows).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import context
from .manifest import SYNTH, make_batch, pack


def rule_for(name: str) -> dict:
    """The `replace` rule whose dir is this pilot name's dir."""
    d = context.config()[f"pilot_{name}"]["dir"]
    return next(r for r in context.config().get("replace", []) if r["dir"] == d)


def plan(rule: dict, src: Path = SYNTH, out: Path | None = None, limit_batches: int | None = None) -> dict:
    """Write the slice's batches to out/batches/ (default: SYNTH / rule["dir"]). Packing covers every job, in
    job-id order, so a pilot (`limit_batches`) and the full run produce the same batch ids: the full run skips
    what the pilot already wrote. Never writes to or deletes from src."""
    out = out or SYNTH / rule["dir"]
    jobs: dict[str, dict] = {}
    for p in sorted((src / "batches").glob(f"{rule['bucket']}-*.json")):   # first attempts only (no retry- prefix)
        b = json.loads(p.read_text(encoding="utf-8"))
        for j in b["jobs"]:
            slots = [s for s in j["slots"] if s["complexity"] == rule["tier"]]
            if slots and j["job_id"] not in jobs:
                jobs[j["job_id"]] = {**j, "slots": slots}
    items = [make_batch(rule["bucket"], rule["model"], chunk, attempt=1)
             for chunk in pack([jobs[k] for k in sorted(jobs)], context.config())]
    d = out / "batches"
    d.mkdir(parents=True, exist_ok=True)
    written = 0
    for b in items[:limit_batches]:
        p = d / f"{b['batch_id']}.json"
        if not p.exists():
            p.write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
            written += 1
    return {"dir": str(out), "jobs": len(jobs), "slots": sum(len(j["slots"]) for j in jobs.values()),
            "batches": len(items), "written_now": written, "on_disk": len(list(d.glob("*.json")))}

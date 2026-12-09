"""One GLM batch per task (user, 2026-11-29: a batch can take 12 h, so never two in a row and nothing waits).

    python -m pokesage.eval.judge_batch submit RUN_DIR [RUN_DIR ...]        # queue grading + think screen, send, exit
    python -m pokesage.eval.judge_batch collect OUT.jsonl [--not-covered-cap 0.14]  --runs RUN_DIR [RUN_DIR ...]

submit: every ungraded knowledge row of the runs, and the screen item of every row the export could keep
(graded or not: wrong runs are dropped later, for a few extra screen calls). The batch id goes to
RUN_DIR_1/judge_batch.json. Run it again only after collect, for rows still ungraded (delete that file first).
collect: run after the batch shows `completed` on OpenRouter (it asks once and exits otherwise). Grades the runs from
the saved replies, then exports; the Smogon audit runs live (DeepSeek). A request the batch does not hold is never
sent again: its row stays ungraded, or its think counts as a screen error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pokesage.agents.contract import Answer
from pokesage.eval import data, export as E, runner
from pokesage.eval.runner import read_results, regrade
from pokesage.llm import batch
from pokesage.llm.client import get_client, set_batch
from pokesage.synth import screen

STATE = "judge_batch.json"


def submit(runs: list[Path], *, changed=E.code_changed) -> dict:
    state = runs[0] / STATE
    if state.exists():
        raise SystemExit(f"{state} exists: this batch was already sent. Collect it (or delete the file to send again).")
    set_batch(True)
    batch.RECORD = {}
    try:
        judge = runner.judge_or_none()
        for d in runs:
            split = json.loads((d / "manifest.json").read_text())["split"]
            seeds = {r["id"]: r for r in data.rows(split)}
            for r in read_results(d / "results.jsonl"):
                if r["answer"] is not None and r["verdict"] == "ungraded" and seeds[r["id"]].get("grader") != "code":
                    try:
                        judge.grade(seeds[r["id"]], Answer.model_validate(r["answer"]))
                    except batch.Queued:
                        pass
        grading = len(batch.RECORD)
        items: list[dict] = []
        for share in (0.0, 1.0):   # every thinking-on turn, then every thinking-off row: collect's export picks some of each
            E.export(runs, off_share=share, changed=changed, keep=lambda r: E.kept_run({**r, "verdict": "correct"}),
                     screen_fn=lambda got, _: items.extend(got) or {}, smogon_fn=lambda *_: {})
        screen.queue(items, client=get_client("pokesage-train-judge"))
        queued = batch.RECORD
    finally:
        batch.RECORD = None
    if not queued:
        raise SystemExit("nothing to send: every row is graded and every think has a cached verdict")
    batchers = {b for b, _ in queued.values()}
    if len(batchers) != 1:
        raise SystemExit("grading and screening use different batch models or providers: they cannot share one batch")
    bid = batchers.pop().post({cid: body for cid, (_, body) in queued.items()})
    info = {"id": bid, "submitted": datetime.now(timezone.utc).isoformat(), "requests": len(queued), "grading": grading,
            "screen": len(queued) - grading, "runs": [str(d) for d in runs]}
    state.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def collect(out: Path, runs: list[Path], *, not_covered_cap: float | None = None, changed=E.code_changed) -> dict:
    info = json.loads((runs[0] / STATE).read_text())
    if [str(d) for d in runs] != info["runs"]:
        raise SystemExit(f"this batch was sent for {info['runs']}: pass the same runs in the same order")
    if out.exists():
        raise SystemExit(f"{out} exists: not overwriting an export")
    set_batch(True)
    batcher = get_client("pokesage-train-judge").batcher
    job = batcher.status(info["id"])
    if job is None or job["status"] != "completed":
        counts = (job or {}).get("request_counts") or {}
        print(f"batch {info['id']}: {job['status'] if job else 'status unavailable'} "
              f"{counts.get('completed', 0)}/{info['requests']}. Nothing waits; run collect again when it is completed.")
        sys.exit(3)
    batch.REPLAY = {r.get("custom_id"): r for r in batcher.results(info["id"], job)}
    try:
        graded = {str(d): regrade(d, workers=32) for d in runs}
        rows, rep = E.export(runs, not_covered_cap=not_covered_cap, changed=changed)
    finally:
        batch.REPLAY = None
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"batch": info["id"], "grading": graded, "export": rep}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("runs", type=Path, nargs="+")
    c = sub.add_parser("collect")
    c.add_argument("out", type=Path)
    c.add_argument("--runs", type=Path, nargs="+", required=True)
    c.add_argument("--not-covered-cap", type=float)
    a = ap.parse_args()
    got = submit(a.runs) if a.cmd == "submit" else collect(a.out, a.runs, not_covered_cap=a.not_covered_cap)
    print(json.dumps(got))


if __name__ == "__main__":
    main()

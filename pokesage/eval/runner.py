"""`eval run` (roadmap 6): one system over one split, every row graded the same way, everything on disk.

runs/<run_id>/results.jsonl  one line per row: the answer, its meta, the verdict (strict) and the lenient grade
runs/<run_id>/manifest.json  git, configs, prompts, models, and the hash of every eval file read
runs/<run_id>/trace.jsonl    the spans (M0 tracing)

A row whose system raises is recorded with `error` and scored incorrect; the run goes on. A policy stop or a spending
limit is never caught: it stops the run (project rule). `run_id` of an existing run resumes it, skipping finished ids.
"""

from __future__ import annotations

import fcntl
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import time
from datetime import datetime, timezone
from pathlib import Path

from pokesage import settings, tracing
from pokesage.agents.contract import Answer
from pokesage.cache.base import JsonlCache
from pokesage.eval import data
from pokesage.judges.programmatic import ProgrammaticJudge
from pokesage.llm.guards import LimitReached, PolicyStop
from pokesage.settings import CONFIGS
from pokesage.tracing.manifest import write_manifest

JUDGE_CACHE = data.ROOT / "data" / "cache" / "judge_verdicts.jsonl"


def judge_or_none(cfg=None):
    """LLMJudge for the knowledge rows, or None while `pokesage-judge` is unset (chosen in M3). The judge-family rule
    (never DeepSeek, never the agent's family, never Claude) holds here too, not only in judge-select."""
    cfg = cfg or settings.load("llm")
    alias = cfg.aliases.get("pokesage-judge")
    if alias is None:
        return None
    from pokesage.eval.labels import check_candidate
    from pokesage.judges.llm import LLMJudge
    from pokesage.llm.client import get_client
    check_candidate(alias.model)
    client = get_client("pokesage-judge", cfg)
    # the thinking setting is part of the judge's identity, so verdicts cached under another setting are not reused
    model_id = f"{alias.model}+{json.dumps(client.thinking_on, sort_keys=True)}" if alias.thinking else alias.model
    return LLMJudge(client, JsonlCache(JUDGE_CACHE), model_id=model_id)


def read_results(path: Path) -> list[dict]:
    """results.jsonl, dropping a half-written last line (a kill mid-write) so the run can resume."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for i, x in enumerate(lines):
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    return out


def is_server_error(error: str | None) -> bool:
    """A row the server lost (an HTTP error status, a dropped connection), not the model: a resume runs it again
    (2026-11-22: every S2a row got a 400 and the run counted as finished). A timeout stays: on thinking-on runs a
    slow answer is a benchmark outcome."""
    return bool(error) and error.startswith("RuntimeError: API") and "Timeout" not in error


def run(system, split: str, *, limit: int | None = None, ids: set[str] | None = None, strata: set[str] | None = None,
        run_id: str | None = None, runs_dir: Path | None = None, mode: str = "benchmark", workers: int = 1,
        grade: bool = True, agent_override: dict | None = None, retrieval_config: Path | None = None) -> Path:
    rows = [r for r in data.rows(split) if (not ids or r["id"] in ids) and (not strata or r["stratum"] in strata)]
    rows = rows[:limit] if limit else rows
    code = ProgrammaticJudge(data.gold(), data.errata(), mode)
    judge = judge_or_none() if grade else None   # --no-grade: judge rows stay `ungraded` for `eval grade` later
    if retrieval_config:   # idempotent; the CLI already set it before building the system (the retriever is cached)
        from pokesage.retrieval import retriever
        retriever.CONFIG = retrieval_config
    rc = None   # recorded relative to the repo root, so the manifest is the same on any machine
    if retrieval_config:
        rc = str(retrieval_config.relative_to(data.ROOT) if retrieval_config.is_relative_to(data.ROOT) else retrieval_config)
    run_ = tracing.start_run(system.name, run_id=run_id, runs_dir=runs_dir)
    out = run_.dir / "results.jsonl"
    old = json.loads((run_.dir / "manifest.json").read_text()) if (run_.dir / "manifest.json").exists() else None
    keys = ("split", "mode", "system", "agent_override", "retrieval_config")
    now = (split, mode, system.name, agent_override, rc)
    if old and tuple(old.get(k) for k in keys) != now:
        tracing.end_run()
        raise ValueError(f"resume of {run_.run_id}: it was " + " ".join(f"{k}={old.get(k)}" for k in keys)
                         + ", not " + " ".join(f"{k}={v}" for k, v in zip(keys, now)))
    prev = read_results(out)
    kept = [r for r in prev if not is_server_error(r.get("error"))]
    if len(kept) < len(prev):   # drop the rows the server lost, so they run again and each id keeps one line
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        tmp.replace(out)
    done = {r["id"] for r in kept}
    # the abstention-slice run: exactly the slice's rows, by a system that keeps held-out games out of retrieval
    on_slice = bool(ids) and ids == set(data.abstention_slice()) and getattr(system, "excludes_held_out", False)
    meta = dict(system=system.name, models=getattr(system, "models", {}), prompts=getattr(system, "prompts", []),
                eval_files=data.files(split), extra={"split": split, "mode": mode, "abstention_slice": on_slice,
                                                    "agent_override": agent_override, "retrieval_config": rc},
                started=old["started"] if old else run_.started,
                retrieval_config=retrieval_config or CONFIGS / "retrieval.yaml")
    write_manifest(run_.dir, **meta)
    try:
        todo = [row for row in rows if row["id"] not in done]
        with out.open("a", encoding="utf-8") as f:
            def write(rec: dict) -> None:   # only the main thread writes, so lines never interleave
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if workers <= 1:
                for row in todo:
                    write(_one(system, row, code, judge, split))
            else:
                # `workers` questions in flight at once, each doing its system call(s) then its judge call. A policy
                # stop or limit cancels the questions not yet started; the client's stop-file check blocks new calls
                # from the ones in flight. Results land in finishing order; every line is keyed by id.
                with ThreadPoolExecutor(workers) as ex:
                    futs = [ex.submit(_one, system, row, code, judge, split) for row in todo]
                    try:
                        for fut in as_completed(futs):
                            write(fut.result())
                    except BaseException:
                        for x in futs:
                            x.cancel()
                        raise
    finally:
        results = read_results(out)   # totals over the whole run, resumed sessions included
        totals = {"rows": len(rows), "finished": len(results), "errors": sum(bool(r["error"]) for r in results),
                  "ungraded": sum(r["verdict"] == "ungraded" for r in results)}
        write_manifest(run_.dir, **meta, totals=totals)
        tracing.end_run()
    return run_.dir


@contextmanager
def slot():
    """A place among at most N questions in flight across every eval process that shares EVAL_SLOTS=DIR:N (bench.sh
    on the M7 box: one pool per matrix, so a run that finishes hands its share to the others; user 2026-11-23).
    One flock'd file per slot: the OS releases it if the process dies, so a crash never leaks a slot."""
    spec = os.environ.get("EVAL_SLOTS")
    if not spec:
        yield
        return
    d, n = spec.rsplit(":", 1)
    os.makedirs(d, exist_ok=True)
    while True:
        for i in random.sample(range(int(n)), int(n)):
            f = open(os.path.join(d, f"slot{i}"), "a")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield
            finally:
                f.close()   # closing the file drops the lock
            return
        time.sleep(0.5 + random.random())   # jitter: hundreds of waiting threads must not poll in step


def _one(system, row: dict, code: ProgrammaticJudge, judge, split: str) -> dict:
    rec = {"id": row["id"], "split": split, "stratum": row["stratum"], "tier": row.get("tier"),
           "bucket": row.get("bucket"), "grader": row.get("grader"), "premise": bool(row.get("premise")),
           "answer": None, "meta": {}, "latency_ms": 0.0, "verdict": "incorrect", "lenient": False,
           "abstained": False, "false_premise_corrected": None, "error": None, "grade_reason": ""}
    with slot():   # outside the timer: waiting for a slot is not the question's latency
        t0 = time.perf_counter()
        with tracing.span("question", kind="chain", question_id=row["id"], system=system.name):
            try:
                ans, meta = system.answer(row)
            except (PolicyStop, LimitReached):
                raise                                   # project rule: stop everything
            except Exception as e:                      # one bad row must not lose the run
                rec.update(error=f"{type(e).__name__}: {e}", latency_ms=(time.perf_counter() - t0) * 1000,
                           meta=getattr(e, "meta", {}))   # an agent's turns, evidence and cost up to the failure
                return rec
    rec.update(answer=ans.model_dump(), meta=meta, latency_ms=(time.perf_counter() - t0) * 1000,
               abstained=ans.answer_type == "abstain")
    return grade_row(rec, row, code, judge)


def grade_row(rec: dict, row: dict, code: ProgrammaticJudge, judge) -> dict:
    """Grade one answered row: code rows by the programmatic judge, knowledge rows by the LLM judge (or `ungraded`
    when there is none, or it failed: `eval grade` fills those later)."""
    ans = Answer.model_validate(rec["answer"])
    if row.get("grader") == "code":
        v = code.grade(row, ans)
    elif judge is None:
        rec["verdict"] = "ungraded"
        return rec
    else:
        try:
            v = judge.grade(row, ans)
        except (PolicyStop, LimitReached):
            raise
        except Exception as e:
            rec.update(verdict="ungraded", error=f"judge: {type(e).__name__}: {e}")
            return rec
        rec["error"] = None   # a judge error from an earlier attempt is gone once the row is graded
    rec.update(verdict=v.label, lenient=v.lenient if v.lenient is not None else v.label == "correct",
               abstained=v.abstained, false_premise_corrected=v.false_premise_corrected, grade_reason=v.reason,
               grader_id=v.grader)
    return rec


def regrade(run_dir: Path, all_judge_rows: bool = False, workers: int = 1) -> dict:
    """`eval grade`: re-grade a run from its saved answers, without re-running the system.
    - Code rows are always re-graded with the current graders (deterministic and free), so a grader fix reaches
      old runs; `code_changed` counts the verdicts that moved.
    - Judge rows left `ungraded` (no judge yet, or the judge failed) are judged; `all_judge_rows` (`--all`: a new judge
      was chosen) re-judges every one.
    Each call is recorded in the manifest's `regrades`. Safe to re-run. Do not run it while `eval run --resume`
    appends to the same run: the rename would drop the appended rows."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    split, mode = manifest["split"], manifest.get("mode", "benchmark")
    out = run_dir / "results.jsonl"
    recs = read_results(out)
    rows = {r["id"]: r for r in data.rows(split)}
    code = ProgrammaticJudge(data.gold(), data.errata(), mode)
    changed = 0
    for r in recs:
        if r["grader"] == "code" and r["answer"] is not None:
            before = (r["verdict"], r["lenient"])
            grade_row(r, rows[r["id"]], code, None)
            changed += before != (r["verdict"], r["lenient"])
    todo = [r for r in recs if r["answer"] is not None and (r["verdict"] == "ungraded" or
                                                            (all_judge_rows and r["grader"] == "judge"))]
    judge = judge_or_none() if todo else None
    if todo and judge is None:
        raise ValueError("no judge: set pokesage-judge in configs/llm.yaml")
    stamp = {"at": datetime.now(timezone.utc).isoformat(), "all": all_judge_rows, "rows": len(todo),
             "code_changed": changed, "judge": getattr(judge, "model", None),
             "llm_yaml_sha256": _sha(settings.CONFIGS / "llm.yaml")}
    if todo:   # the judge's spans and cost go into the run's own trace.jsonl and ledger.jsonl
        tracing.start_run(manifest["system"], run_id=run_dir.name, runs_dir=run_dir.parent)
    try:
        if workers <= 1:
            for r in todo:
                grade_row(r, rows[r["id"]], code, judge)
        else:   # as in `run`: a policy stop or limit cancels the rows not yet started; each row is its own dict
            with ThreadPoolExecutor(workers) as ex:
                futs = [ex.submit(grade_row, r, rows[r["id"]], code, judge) for r in todo]
                try:
                    for fut in as_completed(futs):
                        fut.result()
                except BaseException:
                    for x in futs:
                        x.cancel()
                    raise
    finally:
        if todo:
            tracing.end_run()
        # write whatever was graded, even when a policy stop or limit cut the loop; tmp + rename so a kill never
        # leaves a half-written results file
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        os.replace(tmp, out)
        _manifest_update(run_dir, manifest, stamp, recs)
    left = sum(r["verdict"] == "ungraded" for r in todo)
    return {"graded": len(todo) - left, "still_ungraded": left, "code_changed": changed}


def _manifest_update(run_dir: Path, manifest: dict, stamp: dict, recs: list[dict]) -> None:
    totals = {**manifest.get("totals", {}), "ungraded": sum(r["verdict"] == "ungraded" for r in recs),
              "errors": sum(bool(r["error"]) for r in recs)}
    m = {**manifest, "totals": totals, "regrades": [*manifest.get("regrades", []), stamp]}
    tmp = run_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    os.replace(tmp, run_dir / "manifest.json")


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]

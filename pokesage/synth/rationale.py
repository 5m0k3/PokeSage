"""R4 Task 3 (plan 37): hindsight thinking for C1. The teacher sees the question, the gold answer and the page, and writes the
recall-style reasoning that leads there; it is kept only if `validate.rationale_problems` finds nothing wrong AND GLM (`screen`)
passes it. The teacher's own
reasoning_content is never used: only the text it was asked to write.

    python -m pokesage.synth.rationale pilot [SEED] [EFFORT]  # 60 rows -> data/synth/c/c1_think_pilot[SEED]_<teacher>; no EFFORT = 30 low + 30 medium
    python -m pokesage.synth.rationale full      # every think_target row -> data/synth/c/c1_think_<teacher> (plan 38: names the teacher, so
                                                 # a resume never skips ids another teacher did; c1.jsonl is rebuilt from c1_base)
    python -m pokesage.synth.rationale finish DIR   # check + GLM-screen, fold into data/synth/c/c1.jsonl and print the report
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

from pokesage.synth import context, screen, teacher, validate

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "data" / "synth" / "c"
SYSTEM = (Path(__file__).parent / "prompts" / "rationale.md").read_text(encoding="utf-8")
CHUNK = 3000   # tokens of page the teacher sees: the chunk that overlaps the question and answer most


def source_for(doc: str, question: str, gold: str) -> str:
    """The page chunk (<= CHUNK tokens) sharing most words with question + gold; '' if the page is missing."""
    try:
        body = context.load(doc)[1]
    except FileNotFoundError:
        return ""
    want = set(re.findall(r"\w{4,}", f"{question} {gold}".lower()))
    return max(context.chunks(body, CHUNK), key=lambda c: len(want & set(re.findall(r"\w{4,}", c.lower()))), default="")


def jobs(c1_base: Path, n: int | None = None, efforts: tuple = ("low",), seed: int = 7) -> list[dict]:
    """One job per think_target row with a page; with n, a seeded sample of n, efforts alternating (the E20 split)."""
    rows = [r for r in map(json.loads, c1_base.open(encoding="utf-8")) if r["think_target"]]
    if n:
        random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        src = source_for(r["doc"], r["question"], r["gold"])
        if src:
            out.append({"id": r["id"], "question": r["question"], "gold": r["gold"], "source": src, "effort": efforts[len(out) % len(efforts)]})
        if n and len(out) == n:
            break
    return out


def build(job: dict) -> dict:
    user = f"Question: {job['question']}\n\nCorrect answer: {job['gold']}\n\nBackground notes:\n{job['source']}"
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], "effort": job["effort"], "max_tokens": 6000}


def finish(c1_base: Path, run_dir: Path, dst: Path, keep: int | None = None, screen_fn: Callable = screen.screen) -> dict:
    """Write dst = c1_base with the thinks that pass the code checks and the GLM screen folded in (first `keep`, in job order);
    return the report. A row whose think fails stays, thinking off."""
    job = {j["id"]: j for j in map(json.loads, (run_dir / "jobs.jsonl").open(encoding="utf-8"))}
    res, why, ok_ids, toks = teacher.read(run_dir), Counter(), [], []
    for i, j in job.items():
        r = res.get(i)
        if not r or not r["ok"]:
            why["no result" if not r else "call failed"] += 1
            continue
        probs = validate.rationale_problems(r["content"].strip(), j["source"], j["gold"], j["question"])
        if probs:
            why[probs[0].split(":")[0].split(" ")[0]] += 1
        else:
            ok_ids.append(i); toks.append(context.tokens(r["content"]))
    verdicts = screen_fn([{"id": i, "notes": job[i]["source"], "question": job[i]["question"], "answer": job[i]["gold"],
                           "think": res[i]["content"].strip()} for i in ok_ids], run_dir)
    passed = [i for i in ok_ids if verdicts[i]["verdict"] == "pass"]
    ok = set(passed[:keep]) if keep else set(passed)
    rows = []
    for r in map(json.loads, c1_base.open(encoding="utf-8")):
        if r["id"] in ok:
            r["reasoning"], r["train_think"] = res[r["id"]]["content"].strip(), True
        rows.append(r)
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    cost, glm = (sum(json.loads(line)["cost_usd"] or 0 for line in f.open(encoding="utf-8")) if f.exists() else 0.0
                 for f in (run_dir / "ledger.jsonl", run_dir / "judge" / "ledger.jsonl"))
    by_eff = {e: (sum(i in set(ok_ids) for i, j in job.items() if j["effort"] == e), sum(j["effort"] == e for j in job.values())) for e in {j["effort"] for j in job.values()}}
    return {"jobs": len(job), "valid": len(ok_ids), "screen": dict(Counter(v["verdict"] for v in verdicts.values())),
            "kept": len(ok), "rejected_by": dict(why), "median_think_tokens": statistics.median(toks) if toks else 0,
            "valid_by_effort": by_eff, "cost_usd": round(cost, 4), "glm_usd": round(glm, 4), "usd_per_passed": round((cost + glm) / max(len(passed), 1), 5)}


def _run(js: list[dict], d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    (d / "jobs.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in js), encoding="utf-8")
    return teacher.run(js, d, build, part="c1")


if __name__ == "__main__":
    cmd, base = sys.argv[1], C / "c1_base.jsonl"
    keep, name = context.config()["dataset_c"]["c1"]["think_keep"], teacher.teacher("c1")[0]
    if cmd == "pilot":
        seed, eff = int(sys.argv[2]) if len(sys.argv) > 2 else 7, tuple(sys.argv[3:4]) or ("low", "medium")
        d = C / ("c1_think_pilot" + (str(seed) if seed != 7 else "") + f"_{name}")
        print(json.dumps(_run(jobs(base, 60, eff, seed), d)))
        print(json.dumps(finish(base, d, d / "c1_pilot.jsonl")))
    elif cmd == "full":
        d = C / f"c1_think_{name}"
        print(json.dumps(_run(jobs(base, efforts=(sys.argv[2] if len(sys.argv) > 2 else "low",)), d)))
        print(json.dumps(finish(base, d, C / "c1.jsonl", keep)))
    else:
        print(json.dumps(finish(base, Path(sys.argv[2]), C / "c1.jsonl", keep)))

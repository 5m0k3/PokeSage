"""`eval audit` (plan 53 Task 3): judge audits of saved answers, base vs ft-all325a16, for the R10 write-up.

Four kinds, each a small strict-JSON questionnaire to `pokesage-judge` (GLM 5.3 Flash), cached so a re-run is free:
- taxonomy: why a wrong/partial retrieval-system answer failed. "Retrieval miss" (no search returned the gold page)
  is decided by code and never sent; the judge picks among the rest and rates severity 0-3.
- faithfulness: the answer's atomic claims vs the evidence the system saw (supported / unsupported / contradicted),
  and whether each claim's cited E-id supports it.
- think: does the final answer state the conclusion its reasoning reached (100 rows per thinking-on cell)?
- pairwise: blind A/B of base vs fine-tuned answers to the same question, both orders, anti-verbosity rubric.

The judge never learns which model wrote what. A policy signal stops everything (CLAUDE.md). Rows whose call fails
for another reason are kept with `error`; a pass with > 10% errors exits non-zero (fail loudly).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import zip_longest
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pokesage.agents import prompts
from pokesage.cache.base import _h, cached_call
from pokesage.eval import r10, rules
from pokesage.llm import guards

KINDS = ("taxonomy", "faithfulness", "think", "pairwise")
ITEM_CHARS = 6000        # per evidence item: base S2a prompts reach ~34k tokens; cut long items, never drop rows
REASONING_CHARS = 12000  # head + tail of the reasoning for the think audit
THINK_PER_CELL = 100
EVID = re.compile(r"^\[(E\d+)\]", re.M)


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaxonomyOut(_Out):
    cause: Literal["distractor", "ignored_evidence", "evidence_insufficient", "reasoning_math", "premature_stop",
                   "format", "other"]
    severity: Literal[0, 1, 2, 3]
    note: str


class Claim(_Out):
    text: str
    label: Literal["supported", "unsupported", "contradicted"]
    cited: list[str]
    cite_supports: bool | None


class FaithfulnessOut(_Out):
    claims: list[Claim]


class ThinkOut(_Out):
    consistent: bool
    note: str


class PairwiseOut(_Out):
    winner: Literal["A", "B", "tie"]
    reason: str


OUT = {"taxonomy": TaxonomyOut, "faithfulness": FaithfulnessOut, "think": ThinkOut, "pairwise": PairwiseOut}


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[… {len(text) - limit:,} characters cut …]\n{text[-half:]}"


def _items(text: str) -> list[dict]:
    starts = [(m.start(), m.group(1)) for m in EVID.finditer(text)]
    out = []
    for i, (pos, eid) in enumerate(starts):
        body = text[pos:starts[i + 1][0] if i + 1 < len(starts) else len(text)].split("</sources>")[0].strip()
        out.append({"id": eid, "text": shorten(body, ITEM_CHARS), "truncated": len(body) > ITEM_CHARS})
    return out


def evidence_for(trace_row: dict, system: str) -> list[dict]:
    """The evidence the answering call saw: NaiveRAG's <sources>, S2a's tool results, S2's composer evidence."""
    calls = trace_row.get("llm") or []
    if system == "s2a":
        seen, out = set(), []
        for c in calls:
            for m in c["input"]:
                if m.get("role") == "tool" and m.get("content") not in seen:
                    seen.add(m["content"])
                    try:
                        eid = json.loads(m["content"]).get("evidence_id") or "?"
                    except (ValueError, AttributeError):
                        eid = "?"
                    out.append({"id": eid, "text": shorten(m["content"], ITEM_CHARS),
                                "truncated": len(m["content"]) > ITEM_CHARS})
        return out
    node = {"naive_rag": "naive_rag", "s2": "composer"}[system]
    last = [c for c in calls if c["node"] == node][-1:]
    users = [m["content"] for c in last for m in c["input"] if m.get("role") == "user"]
    return _items(users[-1]) if users else []


def _render_evidence(ev: list[dict]) -> str:
    return "\n\n".join(e["text"] for e in ev) or "(no evidence)"


def _answer(r: dict) -> str:
    return (r.get("answer") or {}).get("answer") or "(no answer)"


def _cited(r: dict) -> str:
    """The contract keeps citations in their own field, not always inline: show them to the faithfulness judge."""
    ids = (r.get("answer") or {}).get("citations") or []
    return f"\n\nSources cited: {', '.join(ids)}" if ids else ""


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def jobs_taxonomy(cell: str, run: str, rows: list[dict], tr: dict, dev: dict) -> list[dict]:
    system = cell.split("|")[0]
    jobs = []
    for r in rows:
        if r["verdict"] not in ("incorrect", "partially_correct") or r.get("abstained"):
            continue
        t, d = tr.get(r["id"], {}), dev[r["id"]]
        hit = r10.gold_hit(t, d.get("docs") or [d.get("doc") or ""])
        job = {"kind": "taxonomy", "cell": cell, "run": run, "id": r["id"]}
        if hit is not None and not hit["any"]:
            jobs.append(job | {"fixed": {"cause": "retrieval_miss", "severity": None,
                                         "note": "gold page never retrieved"}})
            continue
        ev = evidence_for(t, system)
        jobs.append(job | {"truncated": any(e["truncated"] for e in ev), "values": {
            "question": d["question"], "reference": d.get("answer") or "", "evidence": _render_evidence(ev),
            "answer": _answer(r), "verdict": r["verdict"]}})
    return jobs


def jobs_faithfulness(cell: str, run: str, rows: list[dict], tr: dict, dev: dict) -> list[dict]:
    system = cell.split("|")[0]
    jobs = []
    for r in rows:
        if r.get("abstained") or r.get("error"):
            continue
        ev = evidence_for(tr.get(r["id"], {}), system)
        jobs.append({"kind": "faithfulness", "cell": cell, "run": run, "id": r["id"],
                     "truncated": any(e["truncated"] for e in ev),
                     "values": {"question": dev[r["id"]]["question"], "evidence": _render_evidence(ev),
                                "answer": _answer(r) + _cited(r)}})
    return jobs


def jobs_think(cell: str, run: str, rows: list[dict], tr: dict, dev: dict, n: int = THINK_PER_CELL) -> list[dict]:
    jobs = []
    for r in sorted(rows, key=lambda r: _sha(r["id"]))[:n]:     # same sample of ids for base and FT
        text = "\n\n".join(c["output"].get("reasoning") or "" for c in tr.get(r["id"], {}).get("llm") or [])
        if text.strip():
            jobs.append({"kind": "think", "cell": cell, "run": run, "id": r["id"],
                         "truncated": len(text) > REASONING_CHARS,
                         "values": {"question": dev[r["id"]]["question"], "reasoning": shorten(text, REASONING_CHARS),
                                    "answer": _answer(r)}})
    return jobs


def jobs_pairwise(cell: str, run_base: str, run_ft: str, base: list[dict], ft: list[dict], dev: dict) -> list[dict]:
    b, f = rules.paired(base, ft)
    jobs = []
    for x, y in zip(b, f):
        d = dev[x["id"]]
        for order, (a, c) in (("base_first", (x, y)), ("ft_first", (y, x))):
            jobs.append({"kind": "pairwise", "cell": cell, "run": f"{run_base}|{run_ft}", "id": x["id"], "order": order,
                         "values": {"question": d["question"], "reference": d.get("answer") or "",
                                    "block_a": _answer(a), "block_b": _answer(c)}})
    return jobs


def combine(base_first: str, ft_first: str) -> str:
    """Two verdicts (A/B/tie per order) -> base / ft / tie. A model wins if it wins one order and does not lose the
    other; a split (each wins once) is a tie."""
    votes = {"A": "base", "B": "ft", "tie": None}[base_first], {"A": "ft", "B": "base", "tie": None}[ft_first]
    won = {v for v in votes if v}
    return won.pop() if len(won) == 1 else "tie"


def run_jobs(jobs: list[dict], client, cache, workers: int = 16, progress=None) -> list[dict]:
    loaded = {k: prompts.load(f"audit_{k}") for k in {j["kind"] for j in jobs if "fixed" not in j}}

    def one(j: dict) -> dict:
        base = {k: j[k] for k in ("kind", "cell", "run", "id", "order", "truncated") if k in j}
        if "fixed" in j:
            return base | {"result": j["fixed"], "cost_usd": 0.0, "error": None}
        p, spent = loaded[j["kind"]], [0.0]

        def ask():
            r = client.chat([{"role": "user", "content": p.render(**j["values"])}], output=OUT[j["kind"]],
                            prompt_id=p.id, node=f"audit_{j['kind']}", question_id=j["id"])
            spent[0] = r.cost_usd
            if r.parsed is None:
                raise ValueError(f"reply did not parse: {r.parse_error}")
            return r.parsed.model_dump()
        key = "audit:" + _h([p.id, client.model, j["run"], j["id"], j.get("order"), _sha(json.dumps(j["values"]))])
        try:
            return base | {"result": cached_call(cache, key, ask), "cost_usd": spent[0], "error": None}
        except (guards.PolicyStop, guards.LimitReached):
            raise
        except Exception as e:  # noqa: BLE001  kept as an error row, counted against the 10% failure rule
            return base | {"result": None, "cost_usd": spent[0], "error": f"{type(e).__name__}: {e}"[:300]}

    out = []
    pool = ThreadPoolExecutor(max_workers=workers)
    futs = [pool.submit(one, j) for j in jobs]
    try:
        for fut in as_completed(futs):
            out.append(fut.result())
            if progress:
                progress(out[-1])
    finally:
        pool.shutdown(wait=True, cancel_futures=True)     # a policy stop cancels every job not yet started
    return sorted(out, key=lambda o: (o["cell"], o["id"], o.get("order") or ""))


def build_jobs(kinds: list[str], runs_dir: Path = Path("runs"),
               maps: tuple[Path, ...] = (Path("logs/mac_grade/7.runs.map"), Path("logs/mac_grade/8.runs.map")),
               dev_path: Path = Path("data/eval/v3/dev.jsonl"), serve: str | None = None,
               serve_maps: tuple[Path, Path] = (Path("logs/mac_grade/13.runs.map"),
                                                Path("logs/mac_grade/12.runs.map"))) -> list[dict]:
    """Every job of the asked kinds, base and ft-all325a16, cells interleaved so a --limit pilot spans them.
    serve (R13, plan 57): only the served model's jobs (R10 audited base and R8 already); pairwise is base vs it and
    R8 vs it, the served model in the "ft" seat, the pair named in the cell."""
    cs = r10.cells(list(maps))
    sm = f"ft-{serve}" if serve else None
    if serve:
        cs |= r10.serve_cells(serve, *serve_maps)[0]
    dev = {(x := json.loads(line))["id"]: x for line in dev_path.read_text().splitlines() if line.strip()}
    want = {"taxonomy": [(s, t) for s in ("naive_rag", "s2a", "s2") for t in ("on", "off")],
            "faithfulness": [(s, "on") for s in ("naive_rag", "s2a", "s2")] + [("naive_rag", "off"), ("s2", "off")],
            "think": [(s, "on") for s in r10.SYSTEMS],
            "pairwise": [(s, "on") for s in r10.SYSTEMS]}
    per_cell: list[list[dict]] = []
    for kind in kinds:
        for s, t in want[kind]:
            if kind == "pairwise":
                for a, b, cell in ([("base", sm, f"{s}|{t}|base-vs-{sm}"), (r10.BEST, sm, f"{s}|{t}|r8-vs-{sm}")] if sm
                                   else [("base", r10.BEST, f"{s}|{t}")]):
                    per_cell.append(jobs_pairwise(cell, cs[s, t, a], cs[s, t, b], rules.load(runs_dir / cs[s, t, a]),
                                                  rules.load(runs_dir / cs[s, t, b]), dev))
                continue
            runs = {m: cs[s, t, m] for m in ((sm,) if sm else ("base", r10.BEST))}
            for m, rid in runs.items():
                tr = r10.trace_rows(runs_dir / rid / "box/trace.jsonl.gz", keep_text=True)
                make = {"taxonomy": jobs_taxonomy, "faithfulness": jobs_faithfulness, "think": jobs_think}[kind]
                per_cell.append(make(f"{s}|{t}|{m}", rid, rules.load(runs_dir / rid), tr, dev))
                del tr    # one run's texts in memory at a time (8 GB Mac)
    jobs = []
    for i in range(max((len(c) for c in per_cell), default=0)):    # round-robin over cells
        jobs += [c[i] for c in per_cell if i < len(c)]
    return jobs


class StatusCounter:
    """Counts the HTTP status of every failed send (the client retries 429s silently, so the ramp counts them here)."""

    def __init__(self, client) -> None:
        self.counts, self._lock, send = Counter(), threading.Lock(), client._send

        def counted(body):
            try:
                return send(body)
            except Exception as e:
                with self._lock:
                    self.counts[getattr(e, "status", type(e).__name__)] += 1
                raise
        client._send = counted   # instance attribute: only this client, only this run


def ramp_run(jobs: list[dict], client, cache, levels: list[int], log) -> list[dict]:
    """Run the jobs in slices of max(200, 6 x workers), raising the workers level by level; the first slice that sees
    a 429 stops the climb and the rest runs at the last level without one. Returns every result.
    Measured 2026-12-04 (GLM 5.3 Flash on OpenRouter, Pareto nvfp4): no 429 up to 128 workers, but the provider
    queues instead: 16 → 136, 32 → 157, 64 → 141 calls/min, and at 128 completions nearly stopped. Use 32."""
    status = StatusCounter(client)
    out, i, lvl, ramping, t_all = [], 0, 0, True, time.time()
    spent = [0.0]
    while i < len(jobs):
        w = levels[lvl]
        chunk = jobs[i:i + max(200, 6 * w)] if ramping else jobs[i:]
        before, t0, done = status.counts[429], time.time(), [0]
        last = [t0]

        def progress(o, n=len(chunk), w=w, start=len(out)):
            done[0] += 1
            spent[0] += o["cost_usd"]
            if time.time() - last[0] >= 30 or done[0] == n:
                last[0] = time.time()
                total = start + done[0]
                rate = total / max(time.time() - t_all, 1e-9)
                log(f"progress {total}/{len(jobs)} workers {w} · {rate * 60:.0f} calls/min · ETA "
                    f"{(len(jobs) - total) / max(rate, 1e-9) / 60:.0f} min · errors {sum(x['error'] is not None for x in out) + 0} "
                    f"· 429s {status.counts[429]} · ${spent[0]:.4f}")
        res = run_jobs(chunk, client, cache, w, progress)
        out += res
        i += len(chunk)
        n429 = status.counts[429] - before
        secs = time.time() - t0
        log(f"LEVEL workers {w}: {len(chunk)} jobs in {secs:.0f} s = {len(chunk) / secs * 60:.0f} calls/min, "
            f"429s {n429}, errors {sum(o['error'] is not None for o in res)}, other failed sends "
            f"{dict((k, v) for k, v in status.counts.items() if k != 429)}")
        if ramping:
            if n429:
                ramping, lvl = False, max(lvl - 1, 0)
                log(f"RAMP STOP: 429s at {w} workers; the rest runs at {levels[lvl]}")
            elif lvl + 1 < len(levels):
                lvl += 1
            else:
                ramping = False
                log(f"RAMP END: no 429 up to {w} workers; the rest runs at {w}")
    return out


def main(kinds: list[str], limit: int | None, workers: int, out_dir: Path = Path("data/eval/v3/r10"),
         ramp: list[int] | None = None, serve: str | None = None) -> Path:
    from pokesage.cache.base import JsonlCache
    from pokesage.eval.runner import judge_or_none
    judge = judge_or_none()            # the judge of record, with its family check and thinking-aware identity
    if judge is None:
        raise SystemExit("pokesage-judge is not configured")
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = out_dir / "audit_progress.log"

    def log(msg: str) -> None:
        line = f"{datetime.now():%F %H:%M:%S} {msg}"
        with logf.open("a") as fh:
            fh.write(line + "\n")
        if not msg.startswith("progress"):
            print(line, flush=True)
    per_kind = []
    for kind in kinds:
        jobs = build_jobs([kind], serve=serve)
        if limit:
            jobs = jobs[:limit] if kind != "pairwise" else jobs[:2 * limit]    # pairwise: both orders of each row
        per_kind.append(jobs)
    jobs = [j for group in zip_longest(*per_kind) for j in group if j]    # kinds mixed: every slice is representative
    log(f"START {len(jobs)} jobs ({', '.join(f'{k} {len(g)}' for k, g in zip(kinds, per_kind))}); "
        f"{'ramp ' + str(ramp) if ramp else f'{workers} workers'}")
    cache = JsonlCache(out_dir / "audit_cache.jsonl")
    res = ramp_run(jobs, judge.client, cache, ramp, log) if ramp else run_jobs(jobs, judge.client, cache, workers)
    failed = []
    for kind in kinds:
        rows = sorted((o for o in res if o["kind"] == kind), key=lambda o: (o["cell"], o["id"], o.get("order") or ""))
        path = out_dir / f"audit_{kind}{'.pilot' if limit else ''}.jsonl"
        path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in rows))
        errors = sum(o["error"] is not None for o in rows)
        log(f"DONE {kind}: {len(rows)} rows, {errors} errors, ${sum(o['cost_usd'] for o in rows):.4f} -> {path}")
        if errors > 0.1 * max(len(rows), 1):
            failed.append(kind)
    if not limit:
        summarise(out_dir)
    if failed:
        log(f"FAILED (> 10% errors): {', '.join(failed)}")
        sys.exit(4)
    return out_dir


def summarise(out_dir: Path = Path("data/eval/v3/r10")) -> dict:
    """Per kind and cell: pairwise wins (both-order rule) and order agreement; failure causes and mean severity;
    claim labels and cited-source support; reasoning consistency. Writes audit_summary.json."""
    def load(kind):
        p = out_dir / f"audit_{kind}.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    res: dict = {}
    votes = defaultdict(dict)
    for o in load("pairwise"):
        if o["result"]:
            votes[o["cell"], o["id"]][o["order"]] = o["result"]["winner"]
    for cell in sorted({c for c, _ in votes}):
        vs = [v for (c, _), v in votes.items() if c == cell and len(v) == 2]
        won = Counter(combine(v["base_first"], v["ft_first"]) for v in vs)
        # the same answer wins in both orders, or both orders tie: the judge agrees with itself
        agree = sum({"A": "base", "B": "ft", "tie": "tie"}[v["base_first"]] ==
                    {"A": "ft", "B": "base", "tie": "tie"}[v["ft_first"]] for v in vs)
        res.setdefault("pairwise", {})[cell] = {"n": len(vs), "ft": won["ft"], "base": won["base"], "tie": won["tie"],
                                                "order_agreement": agree / max(len(vs), 1)}
    by = defaultdict(list)
    for o in load("taxonomy"):
        if o["result"]:
            by[o["cell"]].append(o["result"])
    for cell, rs in sorted(by.items()):
        sev = [r["severity"] for r in rs if r["severity"] is not None]
        res.setdefault("taxonomy", {})[cell] = {"n": len(rs), "causes": dict(Counter(r["cause"] for r in rs)),
                                                "severity_mean": sum(sev) / len(sev) if sev else None,
                                                "severe_3": sum(s == 3 for s in sev)}
    by = defaultdict(list)
    for o in load("faithfulness"):
        if o["result"]:
            by[o["cell"]] += o["result"]["claims"]
    for cell, cl in sorted(by.items()):
        cited = [c for c in cl if c["cite_supports"] is not None]
        res.setdefault("faithfulness", {})[cell] = {
            "claims": len(cl), **{k: sum(c["label"] == k for c in cl) / max(len(cl), 1)
                                  for k in ("supported", "unsupported", "contradicted")},
            "cited_share": len(cited) / max(len(cl), 1),
            "cite_supports": sum(c["cite_supports"] for c in cited) / max(len(cited), 1)}
    by = defaultdict(list)
    for o in load("think"):
        if o["result"]:
            by[o["cell"]].append(o["result"]["consistent"])
    for cell, xs in sorted(by.items()):
        res.setdefault("think", {})[cell] = {"n": len(xs), "consistent": sum(xs) / len(xs)}
    errors = {k: sum(o["error"] is not None for o in load(k)) for k in KINDS}
    res["errors"] = errors
    (out_dir / "audit_summary.json").write_text(json.dumps(res, indent=1))
    return res

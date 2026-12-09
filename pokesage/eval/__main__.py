"""The eval harness CLI (roadmap 6).

    python -m pokesage.eval run --system naive_rag --split dev [--pilot] [--limit N] [--ids FILE] [--strata a,b]
                                [--resume RUN_ID] [--workers N]   # systems: oracle, null, s0, naive_rag, naive_rag_slice
    python -m pokesage.eval grade runs/<run_id> [--all] # LIVE: judge the rows left ungraded (--all: every judge row)
    python -m pokesage.eval report runs/<run_id> [--vs runs/<other>]
    python -m pokesage.eval nodes runs/<run_id>        # each S2 node's report card (nodes.md, nodes.json)
    python -m pokesage.eval slice                              # fix the 30-row abstention slice (once)
    python -m pokesage.eval judge-select --models z-ai/glm-5.3-flash ...   # LIVE: kappa against the labels (M3)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pokesage import settings
from pokesage.eval import data


def _ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    lines = [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return {json.loads(x)["id"] if x.startswith("{") else x for x in lines}


def _json_arg(s: str) -> dict:
    try:
        v = json.loads(s)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not valid JSON: {e}")
    if not isinstance(v, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return v


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pokesage.eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--system", required=True)
    r.add_argument("--split", choices=list(settings.load("eval").splits), default="dev")
    r.add_argument("--dataset", type=Path, help="a non-eval JSONL of rows to run instead of --split (R4 C5 seeds); eval ids and "
                   "frozen v3 pages are refused. The run's `split` is the file path, so a resume must name the same file")
    r.add_argument("--limit", type=int)
    r.add_argument("--ids", help="file of row ids (one per line, or JSON lines with an id), e.g. the abstention slice")
    r.add_argument("--strata", help="comma-separated strata")
    r.add_argument("--resume", help="run id to continue; finished rows are skipped")
    r.add_argument("--mode", choices=["benchmark", "chat"], default="benchmark")
    r.add_argument("--workers", type=int, default=1, help="questions in flight at once (threads)")
    r.add_argument("--pilot", action="store_true", help="the 20-row pilot: ids spread over the strata (roadmap 10.4)")
    r.add_argument("--agent", type=_json_arg, help="JSON merged over the pokesage-agent alias, e.g. "
                   "'{\"base\": \"pokesage-agent-vllm\", \"thinking\": false}'")
    r.add_argument("--retrieval-config", type=Path, help="retrieval yaml to use instead of configs/retrieval.yaml")
    r.add_argument("--max-error-share", type=float, help="exit 4 when more than this share of the run's rows errored "
                   "(bench.sh on the M7 box: a broken run must fail its step, not count as done)")
    r.add_argument("--no-grade", action="store_true", help="skip the judge; `eval grade RUN` fills it in later")
    g = sub.add_parser("grade")
    g.add_argument("run", type=Path)
    g.add_argument("--all", action="store_true", help="re-grade every judge row (a new judge was chosen)")
    g.add_argument("--workers", type=int, default=1, help="judge calls in flight at once")
    g.add_argument("--batch", action="store_true", help="judge through OpenRouter's Batch API, all rows in one batch "
                   "(the alias's `batch` block in configs/llm.yaml)")
    p = sub.add_parser("report")
    p.add_argument("run", type=Path)
    p.add_argument("--vs", type=Path)
    nd = sub.add_parser("nodes")
    nd.add_argument("run", type=Path)
    sub.add_parser("slice")
    r10p = sub.add_parser("r10", help="R10 write-up metrics: base vs fine-tuned on v3 dev (plan 53)")
    r10p.add_argument("--out", type=Path, default=Path("data/eval/v3/r10"))
    r10p.add_argument("--serve", choices=("fp8mtp", "fp8only", "bf16mtp"),
                      help="R13 (plan 57): add the serving setup the user picked as a third model")
    r12p = sub.add_parser("r12", help="R12 metrics: measured times, quantization, MTP, node thinking, cap, merge (plan 55)")
    r12p.add_argument("--phase", type=int, choices=(12, 13), default=12, help="13: R13's FP8+MTP stack (plan 57)")
    au = sub.add_parser("audit", help="R10 judge audits of saved answers (plan 53): costs money, asks first")
    au.add_argument("--kinds", default="taxonomy,faithfulness,think,pairwise")
    au.add_argument("--limit", type=int, help="the pilot: first N jobs per kind, spread over the cells")
    au.add_argument("--workers", type=int, default=16)
    au.add_argument("--ramp", help="worker levels to climb until the first 429, e.g. 16,32,64,128,256")
    au.add_argument("--serve", choices=("fp8mtp", "fp8only", "bf16mtp"),
                    help="R13 (plan 57): audit only the served model (pairwise vs base and vs R8) into data/eval/v3/r13_compare")
    j = sub.add_parser("judge-select")
    j.add_argument("--models", nargs="+", required=True)
    j.add_argument("--labels", type=Path)
    a = ap.parse_args()

    if a.cmd == "run":
        from pokesage.eval.runner import run
        from pokesage.eval.systems import SYSTEMS
        if a.system not in SYSTEMS:
            ap.error(f"unknown system {a.system!r}; systems: {', '.join(SYSTEMS)}")
        ids = set(data.pilot_ids(a.split)) if a.pilot and not a.dataset else _ids(a.ids)
        if a.agent:
            from pokesage.llm.client import set_agent_override
            set_agent_override(a.agent)
        if a.retrieval_config:   # before the system is built: knowledge.retriever() is cached per process
            from pokesage.retrieval import retriever
            retriever.CONFIG = a.retrieval_config.resolve()
        split = str(a.dataset) if a.dataset else a.split
        rdir = run(SYSTEMS[a.system](), split, grade=not a.no_grade, agent_override=a.agent,
                   retrieval_config=a.retrieval_config.resolve() if a.retrieval_config else None, limit=a.limit, ids=ids,
                   strata=set(a.strata.split(",")) if a.strata else None, run_id=a.resume, mode=a.mode,
                   workers=a.workers)
        print(rdir)
        t = json.loads((Path(rdir) / "manifest.json").read_text())["totals"] if a.max_error_share is not None else {}
        if t and t["errors"] > a.max_error_share * max(t["finished"], 1):
            print(f"{t['errors']}/{t['finished']} rows errored (> {a.max_error_share:.0%}): the run failed; "
                  f"server errors run again on --resume", file=sys.stderr)
            sys.exit(4)
    elif a.cmd == "grade":
        from pokesage.eval.runner import regrade
        if a.batch:
            from pokesage.llm.client import set_batch
            set_batch(True)
        # a batch leaves when the questions stop arriving, so every row waits at once (one idle thread each)
        print(regrade(a.run, all_judge_rows=a.all, workers=2000 if a.batch else a.workers))
    elif a.cmd == "report":
        from pokesage.eval.report import write_report
        print(write_report(a.run, a.vs))
    elif a.cmd == "nodes":
        from pokesage.eval.nodes import node_metrics, write_nodes
        res = node_metrics(a.run)
        if not res["spans"]:
            print(f"no node spans in {a.run}: not an S2 run, so there are no node cards")
        print(write_nodes(a.run, res))
    elif a.cmd == "r10":
        from pokesage.eval.r10 import write
        print(write(a.out, serve=a.serve))
    elif a.cmd == "r12":
        from pokesage.eval.r12 import write as write12
        print(write12(phase=a.phase))
    elif a.cmd == "audit":
        from pokesage.eval.audit import main as audit_main
        print(audit_main(a.kinds.split(","), a.limit, a.workers,
                         out_dir=Path("data/eval/v3/r13_compare" if a.serve else "data/eval/v3/r10"),
                         ramp=[int(x) for x in a.ramp.split(",")] if a.ramp else None, serve=a.serve))
    elif a.cmd == "slice":
        print(f"{len(data.make_abstention_slice())} ids -> {data.SLICE}")
    else:
        _judge_select(a)


def _judge_select(a) -> None:
    """LIVE (needs the user's go-ahead): every candidate grades every labelled answer twice (gold first, answer
    first) through the OpenRouter teacher backend; prints and saves kappa and swap agreement."""
    from pokesage import settings, tracing
    from pokesage.cache.base import JsonlCache
    from pokesage.eval.labels import LABELS, check_candidate, load_labels, select
    from pokesage.eval.runner import JUDGE_CACHE
    from pokesage.llm.client import get_client
    from pokesage.settings import Alias
    for m in a.models:
        check_candidate(m)
    labels = load_labels(a.labels or LABELS)
    rows = {r["id"]: r for s in ("dev", "test") for r in data.rows(s)}
    cfg = settings.load("llm")
    clients = {}
    for m in a.models:
        cfg.aliases["pokesage-judge"] = Alias(backend="openrouter-teacher", model=m)
        clients[m] = get_client("pokesage-judge", cfg)
    run = tracing.start_run("judge-select")
    try:
        out = select(labels, rows, clients, JsonlCache(JUDGE_CACHE))
    finally:
        tracing.end_run()
    (run.dir / "judge_select.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for m, x in out.items():
        print(f"{m:40} n={x['n']} kappa={x['kappa']:.3f} swap_agreement={x['swap_agreement']:.3f}")


if __name__ == "__main__":
    main()

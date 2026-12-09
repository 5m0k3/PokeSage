"""R4 Task 9 (plans 37, 38): C5 rows from teacher-run agents. `eval run --dataset data/synth/c/c5_seeds.jsonl --agent
'{"base": "teacher-agent"}'` runs S2a/S2 with the teacher; this turns each kept run's LLM calls into training rows.

The trace keeps each call's messages and output but not the tool specs, the schema or the system note, so the request is
rebuilt by the vLLM agent client's own `_body` from today's code, and the export refuses a run whose tools, contract or
client code changed since it ran (git diff against the manifest's sha). Every assistant turn goes through `qwen_format`;
the teacher's raw text is never copied.

Kept runs: verdict correct, every tool call ran clean, no budget hit, citations valid, no tool outside the node's set, every
turn's think inside its node band and clean of unseen names/numbers, instruction talk and CJK. Rows: S2a turn 0, one middle
turn, the final turn (80% of runs) or one thinking-off multi-turn row (20%); S2 node calls; then node quotas (S2a 40 /
composer 15 / critic 15 / planner 10 / specialists 15 / router 5%; the planner never limits the total) and the "sources
don't cover it" cap. Every row is GLM-screened (the think,
or a thinking-off row's answer) and a failing row is dropped.

    python -m pokesage.eval.export OUT.jsonl RUN_DIR [RUN_DIR ...] [--not-covered-cap 0.2] [--batch]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from pokesage import settings
from pokesage.agents.contract import Answer
from pokesage.agents.graph.critic import CriticVerdict
from pokesage.agents.graph.specialists import FORCE as SPEC_FORCE, SPECIALISTS
from pokesage.agents.graph.state import Plan, Route, SpecialistReport
from pokesage.agents.react import FORCE as REACT_FORCE, spec
from pokesage.finetune import qwen_format
from pokesage.llm.client import strict_schema
from pokesage.synth import context, screen, validate

ROOT = Path(__file__).resolve().parents[2]
CODE = ["pokesage/tools", "pokesage/agents/contract.py", "pokesage/llm/client.py", "pokesage/agents/react.py",
        "pokesage/agents/graph/specialists.py"]   # what the rebuilt request depends on besides the traced messages
OUTPUT = {"s2a": Answer, "composer": Answer, "critic": CriticVerdict, "planner": Plan, "router": Route,
          **{k: SpecialistReport for k in SPECIALISTS}}
GROUP = {**{k: "specialist" for k in SPECIALISTS}, "s2a": "s2a", "composer": "composer", "critic": "critic", "planner": "planner",
         "router": "router"}
QUOTA = {"s2a": 0.40, "composer": 0.15, "critic": 0.15, "planner": 0.10, "specialist": 0.15, "router": 0.05}
BAND = {"composer": (300, 3000), "critic": (500, 3000), "planner": (200, 1500), "router": (100, 1000)}   # FT roadmap §3
NOT_COVERED = re.compile(r"\b(?:do(?:es)? not (?:cover|mention|say|state)|don't (?:cover|mention|say)|not covered|no source)", re.I)
HOLD_GAMES = {"legends-za", "mega-dimension", "pokemon-champions"}
SCREEN_NOTES_CHARS = 80000


def _held_out_seed(row: dict) -> bool:
    """True for seeds tied exclusively to held-out games (Z-A, Mega Dimension, Champions)."""
    gs = {g.lower().replace(" ", "-").replace(":", "") for g in (row.get("games") or [])}
    rx = context.holdout()
    return (bool(gs) and gs <= HOLD_GAMES) or bool(rx.search(row.get("question") or "")) or bool(rx.search(" ".join(row.get("games") or [])))


def _band(node: str, tool_turn: bool) -> tuple[int, int]:
    if node in BAND:
        return BAND[node]
    if tool_turn:
        return 50, 1200
    return (50, 2000) if node == "s2a" else (50, 1000)


def code_changed(sha: str) -> bool:
    """True when the request-shaping code differs between the run's commit and the working tree."""
    return subprocess.run(["git", "diff", "--quiet", sha, "--", *CODE], cwd=ROOT).returncode != 0


def _spans(run_dir: Path) -> list[dict]:
    f, g = run_dir / "trace.jsonl", run_dir / "trace.jsonl.gz"
    lines = f.open(encoding="utf-8") if f.exists() else gzip.open(g, "rt", encoding="utf-8")
    spans = [s for s in map(json.loads, lines) if s["name"].startswith("llm ")]
    # a killed run leaves a question's half-asked attempt in the trace, and the resume asks it again: only the latest
    # attempt may train. Agent calls decide it (judge calls come later, under their own trace_id) and are the ones cut.
    latest = {s["attrs"].get("question_id"): s["trace_id"] for s in spans if s["attrs"].get("node") in OUTPUT}
    return [s["attrs"] for s in spans
            if s["attrs"].get("node") not in OUTPUT or s["trace_id"] == latest[s["attrs"].get("question_id")]]


def body(messages: list[dict], node: str, thinking: bool, forced: bool) -> dict:
    """The request the vLLM agent client sends for this node call (system note, the node's tools, thinking switch)."""
    from pokesage.llm.client import get_client
    from pokesage.tools.registry import all_tools
    os.environ.setdefault("VLLM_API_KEY", "unused")   # building a body sends nothing; the client only insists a key exists
    tools = all_tools()
    names = list(tools) if node == "s2a" else SPECIALISTS[node][1] if node in SPECIALISTS else []
    return get_client("pokesage-agent-vllm")._body(messages, [spec(tools[n]) for n in names], strict_schema(OUTPUT[node]), thinking,
                                                     {"tool_choice": "none"} if forced and names else {})


def _forced(messages: list[dict], node: str) -> bool:
    if messages and messages[-1]["role"] == "user" and messages[-1]["content"] in (REACT_FORCE, SPEC_FORCE):
        return True
    turns = settings.load("agents").budgets.specialist_turns
    return node in SPECIALISTS and sum(m["role"] == "assistant" for m in messages) == turns - 1


def turn_of(a: dict) -> dict:
    """The target assistant turn of one traced call, normalised (tool calls -> validated dict args; JSON -> the node's model)."""
    out = a["langfuse.observation.output"]
    if out.get("tool_calls"):
        calls = [qwen_format.normalize_tool_call(t["name"], t["arguments"] or t["raw"], t["id"]) for t in out["tool_calls"]]
        return qwen_format.assistant_turn(out.get("reasoning") or "", calls)
    return qwen_format.assistant_turn(out.get("reasoning") or "", None, qwen_format.normalize_output(out["text"], OUTPUT[a["node"]]))


def _answer_code_problems(text: str) -> list[str]:
    """Structural, holdout, and leak checks applied to every final answer (both thinking-on finals and agent_off)."""
    if probs := validate.answer_truncation_problems(text):
        return probs
    for tag, rx in (("cjk", validate.CJK), ("self-id", validate.SELF_ID),
                    ("answer talk", validate.ANSWER_TALK), ("held-out", context.holdout())):
        if rx.search(text):
            return [f"{tag}"]
    return []


def _final_problems(content: str) -> list[str]:
    """_answer_code_problems on the answer text, plus held-out names anywhere in the answer JSON the model learns to
    write (a Q2 row listed "Legends: Z-A" under game_assumed, 2026-11-28)."""
    ans = Answer.model_validate_json(content)
    if probs := _answer_code_problems(ans.answer):
        return probs
    return ["held-out"] if context.holdout().search(json.dumps(ans.model_dump(), ensure_ascii=False)) else []


def _run_bundle(results: dict, spans: list[dict], qid: str, rng: random.Random) -> tuple[dict | None, str]:
    """Validate one run's agent turns cleanly and prepare both its thinking-on rows and optional `s2a` `agent_off` row."""
    from pokesage.tools.registry import all_tools
    calls = [a for a in spans if a.get("question_id") == qid and a.get("node") in OUTPUT]
    if not calls:
        return None, "no trace"
    question, cands = results["question"], []
    last_composer_k = max((k for k, a in enumerate(calls) if a["node"] == "composer"), default=None)
    for k, a in enumerate(calls):
        node, msgs = a["node"], a["langfuse.observation.input"]
        # Exclude Critic-rejected intermediate composer drafts so only the final accepted draft trains.
        if node == "composer" and k != last_composer_k:
            continue
        allowed = set(all_tools()) if node == "s2a" else set(SPECIALISTS[node][1]) if node in SPECIALISTS else set()
        if any(t["name"] not in allowed for t in a["langfuse.observation.output"].get("tool_calls") or []):
            return None, "tool outside the node's set"
        try:
            turn = turn_of(a)
        except ValueError:
            return None, "turn does not normalise"
        think = turn.get("reasoning_content", "")
        seen = [m.get("content") or "" for m in msgs]
        is_tool = bool(turn.get("tool_calls"))
        allow_names = node not in ("composer", "critic") and not any(m.get("role") == "tool" for m in msgs)
        if probs := validate.turn_think_problems(think, seen, question, 0, 10**9, allow_names=allow_names):
            return None, f"think: {re.sub(r'[:0-9].*', '', probs[0]).strip()}"
        if node in ("s2a", "composer") and not is_tool:
            if aprobs := _final_problems(turn["content"]):
                return None, f"answer: {aprobs[0]}"
        tok = context.tokens(think)
        lo, hi = _band(node, is_tool)
        cands.append({"node": node, "group": GROUP.get(node, node), "k": k, "msgs": msgs, "turn": turn,
                      "forced": _forced(msgs, node), "thinking": a.get("thinking", True), "tok": tok, "in_band": lo <= tok <= hi})

    to_row = lambda c: {
        "group": c["group"],
        "row": qwen_format.row_from_request(
            body(c["msgs"], c["node"], c["thinking"], c["forced"]), c["turn"],
            rid=f"c5/{qid}/{c['node']}/{c['k']}", part="C5",
            shape=f"{c['node']}_{'tool' if c['turn'].get('tool_calls') else 'final'}",
        ),
    }
    def _clean(item: dict) -> tuple[bool, str]:
        probs = [p for p in qwen_format.check_row(item["row"], qwen_format.ADDED_VOCAB) if p != "heading_in_answer"]
        return (not probs), (probs[0] if probs else "")

    format_fail = ""
    s2a = [c for c in cands if c["node"] == "s2a"]
    s2a_on = [c for c in s2a if c["in_band"]]
    if len(s2a_on) > 2:   # turn 0, one middle turn, the final turn
        s2a_on = [s2a_on[0], rng.choice(s2a_on[1:-1]), s2a_on[-1]]
    on_rows = []
    for c in s2a_on + [c for c in cands if c["node"] != "s2a" and c["in_band"]]:
        item = to_row(c)
        ok, err = _clean(item)
        if ok:
            on_rows.append(item)
        elif not format_fail:
            format_fail = err

    off_cand = None
    if s2a:
        last = s2a[-1]
        t = {k: v for k, v in last["turn"].items() if k != "reasoning_content"}
        if not t.get("tool_calls"):
            if not _final_problems(t["content"]):
                cand = {"group": "s2a", "row": qwen_format.row_from_request(body(last["msgs"], "s2a", False, last["forced"]), t,
                                                                             rid=f"c5/{qid}/off", part="C5", shape="agent_off")}
                ok, err = _clean(cand)
                if ok:
                    off_cand = cand
                elif not format_fail:
                    format_fail = err
    if not on_rows and off_cand is None:
        return None, (f"format: {format_fail}" if format_fail else "think: length")
    return {"final_tok": s2a[-1]["tok"] if s2a else 0, "multi": len(s2a) >= 3, "on": on_rows, "off": off_cand}, ""


def run_rows(results: dict, spans: list[dict], qid: str, rng: random.Random, off: bool) -> tuple[list[dict], str]:
    """(candidate rows, "") for one kept question, or ([], why it was dropped)."""
    b, why = _run_bundle(results, spans, qid, rng)
    if b is None:
        return [], why
    if off and b["off"] is not None:
        return [b["off"]], ""
    return (b["on"], "") if b["on"] else ([], "think: length")


def _select_s2a_off(s2a_bundles: list[dict], off_share: float, rng: random.Random) -> set[int]:
    """Allocate C5's `agent_off` quota: reserve ~28% for stripped harder multi-turn runs, route clean `<50` runs next,
    then pull `50-199` (and `>=200` fallback) only as needed to hit `off_share`."""
    if not s2a_bundles or off_share <= 0:
        return set()
    if off_share >= 1.0:
        return {id(b) for b in s2a_bundles}
    target = round(off_share * len(s2a_bundles))
    if target <= 0:
        return set()

    picked: set[int] = set()
    # 1. Reserve ~25-30% of off slots for randomly stripped harder multi-turn runs (matching C2's off_stripped rule).
    n_strip = round(0.28 * target)
    hard_multi = [b for b in s2a_bundles if b["multi"] and b["final_tok"] >= 200]
    if len(hard_multi) < n_strip:
        hard_multi += [b for b in s2a_bundles if b["multi"] and 50 <= b["final_tok"] < 200 and id(b) not in {id(x) for x in hard_multi}]
    for b in rng.sample(hard_multi, min(n_strip, len(hard_multi))):
        picked.add(id(b))

    # 2. Priority fill: `<50` first -> `50-199` -> `>=200` remaining.
    tiers = (
        [b for b in s2a_bundles if id(b) not in picked and b["final_tok"] < 50],
        [b for b in s2a_bundles if id(b) not in picked and 50 <= b["final_tok"] < 200],
        [b for b in s2a_bundles if id(b) not in picked and b["final_tok"] >= 200],
    )
    for pool in tiers:
        need = target - len(picked)
        if need <= 0:
            break
        for b in rng.sample(pool, min(need, len(pool))):
            picked.add(id(b))
    return picked


def kept_run(r: dict) -> str:
    """'' when a run may train, else why not (recovered tool errors & critic loops allowed if verdict == 'correct')."""
    meta, ans = r.get("meta") or {}, r.get("answer") or {}
    if r.get("error") or r.get("verdict") != "correct":
        return "not correct"
    if "budget_hit" in (ans.get("flags") or []) or meta.get("budget"):
        return "budget hit"
    if meta.get("citations_valid") is False:
        return "invalid citation"
    return ""


def _not_covered(row: dict) -> bool:
    t = row["messages"][-1]
    if t.get("tool_calls"):
        return False
    try:
        a = json.loads(t["content"])
    except ValueError:
        return False
    return bool(NOT_COVERED.search(str(a.get("answer", "")) + " ".join(a.get("assumptions") or [])))


def quota(cands: list[dict], rng: random.Random, shares: dict = QUOTA) -> list[dict]:
    """Sample each group to its share of the largest total every present group can fill (a missing group is reported, not
    padded). The planner does not set that total (user, 2026-11-30): it gives its share, or all it has if that is less."""
    by = defaultdict(list)
    for c in cands:
        by[c["group"]].append(c)
    present = {g: s for g, s in shares.items() if by[g]}
    total = min((len(by[g]) / s for g, s in present.items() if g != "planner"), default=0)
    out = []
    for g in present:
        k = min(len(by[g]), round(total * shares[g]))
        out += by[g] if k == len(by[g]) else rng.sample(by[g], k)
    return out


def _screen_item(row: dict, question: str) -> dict:
    notes = "\n\n".join(m.get("content") or "" for m in row["messages"][:-1] if m["role"] != "system")[:SCREEN_NOTES_CHARS]
    ans = row["messages"][-1].get("content") or json.dumps(row["messages"][-1].get("tool_calls"), ensure_ascii=False)
    return {"id": row["id"], "notes": notes, "question": question[:2000], "answer": ans,
            "think": row["messages"][-1].get("reasoning_content") or ""}


def _judge_item(row: dict, seed_q: dict[str, str]) -> dict:
    """The GLM screen's item for one row (seed_q: question id -> the seed's question)."""
    qid = row["id"].split("/", 1)[1].rsplit("/", 1 if row.get("shape") == "agent_off" else 2)[0]
    item = _screen_item(row, seed_q.get(qid) or next((m["content"] for m in row["messages"] if m["role"] == "user"), ""))
    item["think"] = item["think"] or json.loads(item["answer"])["answer"]
    return item


def export(run_dirs: list[Path], *, off_share: float = 0.2, not_covered_cap: float | None = None, seed: int = 7,
           screen_fn: Callable = screen.screen, smogon_fn: Callable = screen.screen_smogon,
           changed: Callable[[str], bool] = code_changed, keep: Callable[[dict], str] = kept_run) -> tuple[list[dict], dict]:
    """Rows from every kept run in run_dirs, screened & Smogon-audited before node quotas and not-covered cap. -> (rows, report)."""
    from pokesage.eval.data import eval_ids, rows as data_rows
    rng, why, bundles, cands, seed_q = random.Random(seed), Counter(), [], [], {}
    for d in run_dirs:
        man = json.loads((d / "manifest.json").read_text())
        if changed(man["git"]["sha"]):
            raise RuntimeError(f"{d}: the tool/contract/client code changed since this run ({man['git']['sha'][:8]}); "
                               "its requests cannot be rebuilt exactly. Re-run it on the current code.")
        rows = [json.loads(line) for line in (d / "results.jsonl").open(encoding="utf-8")]
        if bad := [r["id"] for r in rows if r["id"] in eval_ids()]:
            raise RuntimeError(f"{d}: eval ids in a training export ({bad[0]}): refusing")
        spans = _spans(d)
        seed_map = {q["id"]: q for q in data_rows(man["split"])}   # the run's own dataset file
        for r in rows:
            srow = seed_map.get(r["id"]) or {}
            if _held_out_seed(srow):
                why["held out (Z-A)"] += 1
                continue
            q = srow.get("question", "")
            seed_q[r["id"]] = q
            if w := keep(r):
                why[w] += 1
                continue
            # its own rng: which turns a run offers must not depend on which other runs are kept, or a batch queued
            # before grading would screen other turns than the export asks about
            b, w = _run_bundle({**r, "question": q}, spans, r["id"], random.Random(f"{seed}:{r['id']}"))
            if b is None:
                why[w] += 1
            else:
                bundles.append(b)
    off_ids = _select_s2a_off([b for b in bundles if b["off"] is not None], off_share, rng)
    for b in bundles:
        if id(b) in off_ids:
            why["kept"] += 1
            cands.append(b["off"])
        elif b["on"]:
            why["kept"] += 1
            cands.extend(b["on"])
        else:
            why["think: length"] += 1

    # 1. Screen EVERY candidate (user rule: no generated text trains unjudged) BEFORE quota(), so post-quota drops do not
    # distort node/turn shares. A thinking-off row has no think: its teacher-written answer is judged, as C4's off skill runs are.
    items = [_judge_item(c["row"], seed_q) for c in cands]
    verdicts = screen_fn(items, run_dirs[0]) if items else {}
    cands = [c for c in cands if verdicts.get(c["row"]["id"], {}).get("verdict", "pass") == "pass"]

    # 2. Smogon strategy audit on surviving Smogon finals & agent_off rows BEFORE quota().
    sm_items = []
    for c in cands:
        row = c["row"]
        if "strategy/smogon/" not in row["id"] or row.get("shape") not in ("s2a_final", "agent_off", "composer_final"):
            continue
        qid = row["id"].split("/", 1)[1].rsplit("/", 1 if row.get("shape") == "agent_off" else 2)[0]
        sm_items.append(_screen_item(row, seed_q.get(qid) or next((m["content"] for m in row["messages"] if m["role"] == "user"), "")))
    sm_verdicts = smogon_fn(sm_items, run_dirs[0]) if sm_items else {}
    failed_sm_qids = {
        k.split("/", 1)[1].rsplit("/", 2)[0]
        for k, v in sm_verdicts.items()
        if v.get("verdict") == "fail" and k.endswith(("/composer/",)) is False and not k.endswith("/off") and "/composer/" in k
    }
    cands = [
        c for c in cands
        if sm_verdicts.get(c["row"]["id"], {}).get("verdict", "pass") == "pass"
        and not (c["group"] == "critic" and c["row"]["id"].split("/", 1)[1].rsplit("/", 2)[0] in failed_sm_qids)
    ]

    pre_quota = dict(Counter(c["group"] for c in cands))
    picked = quota(cands, rng)
    if not_covered_cap is not None:
        finals = [c for c in picked if _not_covered(c["row"])]
        allowed = int(not_covered_cap * sum(not c["row"]["messages"][-1].get("tool_calls") for c in picked))
        drop = {id(c) for c in rng.sample(finals, max(0, len(finals) - allowed))}
        picked = [c for c in picked if id(c) not in drop]
    rows = [{**c["row"], "index": "pplx", "node_group": c["group"]} for c in picked]
    return rows, {"runs": dict(why), "candidates": len(cands),
                  "screen": dict(Counter(v["verdict"] for v in verdicts.values())),
                  "smogon_screen": dict(Counter(v["verdict"] for v in sm_verdicts.values())),
                  "pre_quota_by_group": pre_quota, "after_quota": len(picked), "rows": len(rows),
                  "by_group": dict(Counter(r["node_group"] for r in rows)),
                  "thinking_off": sum(not r["thinking"] for r in rows)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--not-covered-cap", type=float)
    ap.add_argument("--batch", action="store_true", help="GLM think screen through OpenRouter's Batch API")
    a = ap.parse_args()
    if a.batch:
        from pokesage.llm.client import set_batch
        set_batch(True)
    rows, rep = export(a.runs, not_covered_cap=a.not_covered_cap)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(rep))

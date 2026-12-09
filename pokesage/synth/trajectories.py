"""R4 Task 8 (plans 37, 38): C4 rows, S2a agent runs built by code. Tool calls are scripted and run for real (the M1 Runner,
search on the precomputed Qwen index), formatted exactly as `react.py` formats them; the teacher only writes the hindsight
think for each turn (think-on runs) and, for skill runs, the final answer, which the code grader must pass. Every request is
rebuilt by the vLLM client's own `_body` (system note, tool specs, thinking switch), so a row is what the box serves.

Run kinds: "two_hop" (a data lookup on a Pokémon or move the question names, then one search; C2's answer, citations remapped
to the search's evidence id), "one_search" (the search only), "skill" (one calculator/data call from the R1 train skill rows,
topped up by the skill generators). Mix (plan 37): 750 think-on runs (500 two-hop + 250 skill) -> one row per turn; 750
think-off runs (500 one-search + 250 skill) -> one multi-turn row each.

    python -m pokesage.synth.trajectories pilot   # 30 runs (10 two-hop, 10 skill on; 5 one-search, 5 skill off) -> c4_pilot_<teacher>
    python -m pokesage.synth.trajectories full    # the plan 37 mix -> c4_<teacher>
    python -m pokesage.synth.trajectories finish DIR   # code checks, grader, GLM screen -> DIR/c4.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from pydantic import BaseModel, ValidationError

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.agents.react import run_tool, spec
from pokesage.cache.base import NullCache
from pokesage.finetune import qwen_format
from pokesage.llm.client import strict_schema
from pokesage.synth import context, screen, skills, teacher, validate

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "data" / "synth" / "c"
V3 = ROOT / "data" / "synth" / "eval_v3"
SYSTEM = (Path(__file__).parent / "prompts" / "turn_think.md").read_text(encoding="utf-8")
TOOL_BAND, FINAL_BAND = (50, 800), (100, 1000)   # think tokens per turn (FT roadmap §3 bands)
MIX = {"full": {"two_hop": 500, "skill_on": 250, "one_search": 500, "skill_off": 250},
       "pilot": {"two_hop": 10, "skill_on": 10, "one_search": 5, "skill_off": 5}}
EID = re.compile(r"\bE\d+\b")


class ThinkOut(BaseModel):
    turn_thinks: list[str]
    final: Answer | None = None


def tools() -> dict:
    """The M1 tools, with search_knowledge on the precomputed Qwen index (the Colab vectors; a miss raises, never pplx)."""
    from pokesage.retrieval import retriever as R
    from pokesage.synth import retrieved
    from pokesage.tools.registry import all_tools
    R.CONFIG = retrieved.CONFIG   # before the shared Retriever is built, as `eval run --retrieval-config` does
    return all_tools()


def body(messages: list[dict], thinking: bool) -> dict:
    """The request the vLLM agent client would send for these messages (system note, tools, chat_template_kwargs)."""
    from pokesage.llm.client import get_client
    from pokesage.tools.registry import all_tools
    os.environ.setdefault("VLLM_API_KEY", "unused")   # building a body sends nothing; the client only insists a key exists
    c = get_client("pokesage-agent-vllm")
    return c._body(messages, [spec(t) for t in all_tools().values()], strict_schema(Answer), thinking, {})


def start(question: str) -> list[dict]:
    p = prompts.load("react_agent", pinned=settings.load("agents").prompts)
    return [{"role": "system", "content": p.render()}, {"role": "user", "content": question}]


def step(msgs: list[dict], runner, calls: list[tuple[str, dict]], n0: int, qid: str) -> list[str]:
    """One assistant tool turn + its tool messages appended to msgs, exactly as react.py writes them; -> the tool contents.
    Evidence ids continue from n0 (E{n0+1}...)."""
    cap = settings.agents_for(True, "vllm").budgets.tool_result_chars
    tcs, outs = [], []
    for k, (name, args) in enumerate(calls):
        c = SimpleNamespace(id=f"call_{n0 + k}", name=name, arguments=args, raw=json.dumps(args, ensure_ascii=False), error=None)
        content, res, _ = run_tool(c, runner, f"E{n0 + k + 1}", cap, NullCache(), qid)
        if not res.ok:
            raise ValueError(f"{name} failed: {res.error} {res.message}")
        tcs.append(qwen_format.normalize_tool_call(name, args, c.id))
        outs.append(content)
    msgs.append(qwen_format.assistant_turn("", tcs))
    msgs += [{"role": "tool", "tool_call_id": tc["id"], "content": o} for tc, o in zip(tcs, outs)]
    return outs


def first_entity(question: str, analyser) -> tuple[str, dict] | None:
    """The data lookup a careful agent makes first: get_pokemon / get_move on the first Pokémon or move the question names."""
    from pokesage.agents.graph.composer import _entities
    from pokesage.retrieval.query import plain
    kinds = _entities()[1]
    for name in sorted(analyser(question).entities):
        kind, display = kinds.get(plain(name), (None, None))
        if kind in ("pokemon", "move"):
            return ("get_pokemon" if kind == "pokemon" else "get_move"), {"name": display}
    return None


def remap(answer: Answer, eid: str) -> Answer:
    """Every evidence id in the answer text and citations -> the one search's id (one search = one evidence id in S2a)."""
    text = EID.sub(eid, answer.answer)
    text = re.sub(rf"(\[{eid}\])(?:\s*,?\s*\[{eid}\])+", r"\1", text)   # "[E2], [E2]" after the remap -> "[E2]"
    return answer.model_copy(update={"answer": text, "citations": [eid] if answer.citations else []})


def knowledge_run(c2_row: dict, games: list[str], runner, hops: int, analyser) -> dict | None:
    """A one- or two-hop S2a run whose final answer is C2's (remapped); None if a tool fails or the answer is not grounded
    in what the tools returned (the search parents differ from NaiveRAG's 7)."""
    q, sid = c2_row["question"], c2_row["id"].split("/", 1)[1]
    msgs, outs, n = start(q), [], 0
    try:
        if hops == 2 and (hop := first_entity(q, analyser)):
            outs.append(step(msgs, runner, [hop], n, sid)); n += 1
        outs.append(step(msgs, runner, [("search_knowledge", {"query": q, **({"games": games} if games else {})})], n, sid)); n += 1
    except ValueError:
        return None
    ans = remap(Answer.model_validate_json(c2_row["messages"][-1]["content"]), f"E{n}")
    seen = [o for turn in outs for o in turn]
    if validate.grounded_problems(ans.model_dump(), "", [{"header": "", "root": "", "text": o} for o in seen], q):
        return None
    return {"id": f"c4/{'two_hop' if len(outs) == 2 else 'one_search'}/{sid}", "kind": "two_hop" if len(outs) == 2 else "one_search",
            "question": q, "messages": msgs, "outputs": outs, "final": ans.model_dump_json()}


_ROMAN_GEN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}
_ASKED_GEN = re.compile(r"\bgen(?:eration)?\s*(IX|IV|VI{0,3}|I{1,3}|V|[1-9])\b", re.I)


def _skill_args(row: dict, gold: dict) -> dict:
    args = dict(gold["args"])
    if row.get("stratum") == "skill_table_fact" and gold["tool"] in ("get_pokemon", "get_move") and args.get("gen") != "all":
        if m := _ASKED_GEN.search(row["question"]):
            tok = m.group(1).upper()
            args["gen"] = int(tok) if tok.isdigit() else _ROMAN_GEN[tok]
    return args


def skill_run(row: dict, gold: dict, runner) -> dict | None:
    """One scripted call (the tool and arguments R1 computed the gold with); the final answer comes from the teacher."""
    try:
        msgs = start(row["question"])
        outs = [step(msgs, runner, [(gold["tool"], _skill_args(row, gold))], 0, row["id"])]
    except (ValueError, KeyError):   # an unknown tool name ("evolutions" is not an agent tool) or a failed call
        return None
    return {"id": f"c4/skill/{row['id']}", "kind": "skill", "question": row["question"], "messages": msgs, "outputs": outs,
            "final": None, "row": row, "gold": gold["gold"]}


def skill_rows(n: int, seed: int = 13) -> list[tuple[dict, dict]]:
    """Train skill rows with a tool gold: R1's (data/synth/eval_v3) first, then fresh rows from the skill generators,
    never about a dev/test entity (skills.clash). -> [(row, {tool, args, gold})]."""
    from pokesage.tools.registry import all_tools
    split = lambda s: [json.loads(line) for line in (V3 / f"skills-{s}.jsonl").open(encoding="utf-8")]   # noqa: E731
    gold = {g["id"]: g for g in map(json.loads, (V3 / "gold_tools.jsonl").open(encoding="utf-8")) if g["split"] == "train"}
    T = all_tools()
    out = [(r, gold[r["id"]]) for r in split("train") if r["id"] in gold and gold[r["id"]]["tool"] in T]
    banned = {k for s in ("dev", "test") for r in split(s) for k in skills.entities(r)}
    taken = {r["id"] for s in ("train", "dev", "test") for r in split(s)}
    spec_ = importlib.util.spec_from_file_location("fill_tool_gold", ROOT / "scripts" / "fill_tool_gold.py")
    ftg = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(ftg)   # the integral script that computed R1's gold
    rng = random.Random(seed)
    fresh = [r for gen in (skills.damage, skills.stat, skills.turn_order, skills.catch) for grp in gen(rng) for r in grp]
    rng.shuffle(fresh)
    for r in fresh:
        if len(out) >= n:
            break
        if r["id"] in taken or skills.clash(skills.entities(r), banned):
            continue
        try:
            tool, args, g = ftg.run(r, T)
        except (RuntimeError, ValueError, AssertionError):
            continue
        taken.add(r["id"])
        out.append(({**r, "split": "train"}, {"tool": tool, "args": args, "gold": g}))
    return out[:n]


def think_job(run: dict, on: bool) -> dict:
    """The teacher job for a run: every think (on runs) and the final answer (skill runs). Off knowledge runs need none."""
    steps, turns = [], [m for m in run["messages"] if m["role"] == "assistant"]
    for i, (outs, turn) in enumerate(zip(run["outputs"], turns), 1):
        calls = turn["tool_calls"]
        steps.append(f"Step {i}: called " + "; ".join(f"{c['function']['name']}({json.dumps(c['function']['arguments'], ensure_ascii=False)})" for c in calls)
                     + "\nReturned:\n" + "\n".join(o[:30000] for o in outs))
    final = f"Final answer: {Answer.model_validate_json(run['final']).answer}" if run["final"] else "Final answer: not shown; write it."
    return {"id": run["id"], "on": on, "messages": [{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": f"Question: {run['question']}\n\n" + "\n\n".join(steps) + f"\n\n{final}"}]}


def build(job: dict) -> dict:
    return {"messages": job["messages"], "schema": strict_schema(ThinkOut), "max_tokens": 8000}


def check(run: dict, res: dict | None) -> tuple[dict | None, list[str]]:
    """Parse the teacher reply, check every think against what was seen by then and grade a skill run's final answer.
    -> (run with thinks and final filled, []) or (None, problems)."""
    if run["kind"] != "skill" and not run["on"]:
        return {**run, "thinks": []}, []   # off knowledge run: nothing generated
    if not res or not res.get("ok"):
        return None, ["no result"]
    try:
        out = ThinkOut.model_validate_json(qwen_format.normalize_output(res["content"], ThinkOut))
    except (ValueError, ValidationError) as e:
        return None, [f"schema: {str(e)[:80]}"]
    final = run["final"] or (out.final.model_dump_json() if out.final else None)
    if final is None:
        return None, ["no final answer"]
    probs = []
    if run["on"]:
        turns = len(run["outputs"]) + 1
        if len(out.turn_thinks) != turns:
            return None, [f"{len(out.turn_thinks)} thinks for {turns} turns"]
        for i, t in enumerate(out.turn_thinks):
            seen = [o for outs in run["outputs"][:i] for o in outs]
            lo, hi = FINAL_BAND if i == turns - 1 else TOOL_BAND
            probs += [f"turn {i}: {p}" for p in validate.turn_think_problems(t, seen, run["question"], lo, hi)]
    if run["kind"] == "skill":
        from pokesage.eval.graders import grade
        ans = Answer.model_validate_json(final)
        if not grade(run["row"], ans, run["gold"]).strict:
            probs.append("skill answer graded incorrect")
        elif validate.grounded_problems(ans.model_dump(), "", [{"header": "", "root": "", "text": o} for outs in run["outputs"] for o in outs],
                                        run["question"]):
            probs.append("skill answer not grounded in the tool output")
    return (None, probs) if probs else ({**run, "final": final, "thinks": out.turn_thinks if run["on"] else []}, [])


def rows(run: dict) -> list[dict]:
    """Training rows: think-on -> one row per assistant turn (history without reasoning); off -> one multi-turn row."""
    assistants = [i for i, m in enumerate(run["messages"]) if m["role"] == "assistant"]
    final = qwen_format.assistant_turn(run["thinks"][-1] if run["on"] else "", None, run["final"])
    if not run["on"]:
        return [qwen_format.row_from_request(body(run["messages"], False), final, rid=run["id"], part="C4", shape="agent_off")]
    out = []
    for k, i in enumerate(assistants):
        turn = qwen_format.assistant_turn(run["thinks"][k], run["messages"][i]["tool_calls"])
        out.append(qwen_format.row_from_request(body(run["messages"][:i], True), turn, rid=f"{run['id']}/t{k}", part="C4", shape="tool_turn"))
    out.append(qwen_format.row_from_request(body(run["messages"], True), final, rid=f"{run['id']}/t{len(assistants)}", part="C4", shape="final"))
    return out


def plan_runs(mix: dict, seed: int = 7) -> list[dict]:
    """The runs for a mix: knowledge runs from kept C2 rows (C2's teacher dir), skill runs from skill_rows."""
    from pokesage.tools.knowledge import retriever
    from pokesage.tools.registry import Runner
    T, rng = tools(), random.Random(seed)
    analyser = retriever().analyse
    c2 = [json.loads(line) for line in (C / f"c2_{teacher.teacher('c2')[0]}" / "c2.jsonl").open(encoding="utf-8")]
    games = {s["id"]: [g for g in s.get("games") or [] if g != "all"] for s in map(json.loads, (C / "seeds.jsonl").open(encoding="utf-8"))}
    rng.shuffle(c2)
    out, it = [], iter(c2)
    for kind, hops, on in (("two_hop", 2, True), ("one_search", 1, False)):
        got = 0
        for r in it:
            if got == mix[kind]:
                break
            run = knowledge_run(r, games.get(r["id"].split("/", 1)[1], []), Runner(T), hops, analyser)
            if run and run["kind"] == kind:
                out.append({**run, "on": on}); got += 1
    sk = skill_rows(mix["skill_on"] + mix["skill_off"])
    rng.shuffle(sk)
    for j, (row, gold) in enumerate(sk):
        run = skill_run(row, gold, Runner(T))
        if run:
            out.append({**run, "id": run["id"] + ("" if j < mix["skill_on"] else "#off"), "on": j < mix["skill_on"]})
    return out


def finish(run_dir: Path, screen_fn: Callable = screen.screen) -> dict:
    """Code checks + grader, then the GLM screen of every kept think (one item per run) -> run_dir/c4.jsonl and the report."""
    runs = {r["id"]: r for r in map(json.loads, (run_dir / "runs.jsonl").open(encoding="utf-8"))}
    res, why, ok = teacher.read(run_dir), Counter(), []
    for i, r in runs.items():
        run, probs = check(r, res.get(i))
        if run:
            ok.append(run)
        else:
            why[re.sub(r"^turn \d+: |[:\d].*", "", probs[0]).strip() or probs[0][:40]] += 1
    # every generated text is screened (user rule): an on run's thinks, and an off skill run's teacher-written answer
    items = [{"id": r["id"], "notes": "\n\n".join(o for outs in r["outputs"] for o in outs)[:35000], "question": r["question"],
              "answer": Answer.model_validate_json(r["final"]).answer,
              "think": "\n\n".join(f"Before step {k + 1}: {t}" for k, t in enumerate(r["thinks"])) if r["on"]
              else Answer.model_validate_json(r["final"]).answer} for r in ok if r["on"] or r["kind"] == "skill"]
    verdicts = screen_fn(items, run_dir) if items else {}
    kept = [r for r in ok if verdicts.get(r["id"], {}).get("verdict", "pass") == "pass"]
    out, fmt_bad, head_n = [], Counter(), 0
    for r in kept:
        r_rows = rows(r)
        probs = [p for row in r_rows for p in qwen_format.check_row(row)]
        non_head = [p for p in probs if p != "heading_in_answer"]
        if non_head:
            fmt_bad[non_head[0]] += 1
            continue
        head_n += sum("heading_in_answer" in qwen_format.check_row(row) for row in r_rows)
        out.extend(r_rows)
    (run_dir / "c4.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    toks = [context.tokens(t) for r in kept for t in r["thinks"]]
    spent = sum(json.loads(line)["cost_usd"] or 0 for line in (run_dir / "ledger.jsonl").open(encoding="utf-8")) if (run_dir / "ledger.jsonl").exists() else 0.0
    glm = sum(json.loads(line)["cost_usd"] or 0 for line in (run_dir / "judge" / "ledger.jsonl").open(encoding="utf-8")) if (run_dir / "judge" / "ledger.jsonl").exists() else 0.0
    return {"runs": len(runs), "checked_ok": len(ok), "rejected_by": dict(why), "qwen_format_rejected": dict(fmt_bad),
            "heading_in_answer_deferred_r5": head_n, "screen": dict(Counter(v["verdict"] for v in verdicts.values())),
            "kept_runs": dict(Counter(f"{r['kind']}_{'on' if r['on'] else 'off'}" for r in kept)),
            "rows": len(out), "median_think_tokens": statistics.median(toks) if toks else 0,
            "teacher_usd": round(spent, 4), "glm_usd": round(glm, 4)}


def _run(mix: dict, d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    runs = plan_runs(mix)
    (d / "runs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in runs), encoding="utf-8")
    js = [think_job(r, r["on"]) for r in runs if r["on"] or r["kind"] == "skill"]
    (d / "jobs.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in js), encoding="utf-8")
    return {"runs": dict(Counter(f"{r['kind']}_{'on' if r['on'] else 'off'}" for r in runs)), **teacher.run(js, d, build, part="c4")}


if __name__ == "__main__":
    cmd, name = sys.argv[1], teacher.teacher("c4")[0]
    if cmd in ("pilot", "full"):
        d = C / (f"c4_pilot_{name}" if cmd == "pilot" else f"c4_{name}")
        print(json.dumps(_run(MIX[cmd], d)))
        print(json.dumps(finish(d)))
    else:
        print(json.dumps(finish(Path(sys.argv[2]))))

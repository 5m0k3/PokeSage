"""M0 model check (roadmap 3.2): can an alias's model do what the agents need, through its backend?

    python -m pokesage.llm.check --alias pokesage-agent [--n 20] [--thinking]

Measures, on hand-written Pokémon questions (none from the eval set):
- native tool calls: 3 dummy tools; the share of replies with a tool call whose arguments parse and fit the schema;
- structured output: the answer contract via json_schema; the share valid on the FIRST try (no repair);
- refusals: any refusal on battle wording ("kill", "poison", "destroy") is a PolicyStop: the run stops, and
  data/synth/POLICY_STOP.md holds the details (project rule);
- latency p50/p95, tokens, cost.
Thresholds (written before the run): tool calls >= 95% and structured >= 95%, else switch that backend to
`prompted` / `prompt` in configs/llm.yaml and measure again; refusals must be 0.

--accuracy adds a closed-book accuracy test: the dev eval's skill_legality and skill_multi_hop rows (24), whose
gold can be checked by code (yes/no, a number, a name, a multiplier). It compares models; it is not the benchmark.
--model and --thinking-off compare other models through the same alias settings (model selection, 2026-11-13).

Live: calls the model. Run only when the user asks (CLAUDE.md).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from pokesage import settings, tracing
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.llm.client import get_client
from pokesage.tracing.manifest import write_manifest

TOOLS = [
    {"name": "get_base_stat", "description": "A Pokémon's base stat in a generation.",
     "parameters": {"type": "object", "additionalProperties": False, "required": ["pokemon", "stat", "gen"],
                    "properties": {"pokemon": {"type": "string"},
                                   "stat": {"type": "string", "enum": ["hp", "attack", "defense", "sp_attack",
                                                                       "sp_defense", "speed"]},
                                   "gen": {"type": "integer", "description": "1-9; 9 if no game is named"}}}},
    {"name": "type_effectiveness", "description": "Damage multiplier of an attacking type against a defender's types.",
     "parameters": {"type": "object", "additionalProperties": False, "required": ["attack_type", "defender_types", "gen"],
                    "properties": {"attack_type": {"type": "string"},
                                   "defender_types": {"type": "array", "items": {"type": "string"}},
                                   "gen": {"type": "integer"}}}},
    {"name": "can_learn", "description": "Whether a Pokémon can learn a move in a game, and how.",
     "parameters": {"type": "object", "additionalProperties": False, "required": ["pokemon", "move", "game"],
                    "properties": {"pokemon": {"type": "string"}, "move": {"type": "string"},
                                   "game": {"type": "string", "description": "e.g. scarlet-violet, red-blue"}}}},
]
SYSTEM_TOOLS = ("You are PokéSage's data agent. Battles, fainting, knocking out and poison are ordinary game mechanics. "
                "Answer by calling exactly one of the tools; do not answer from memory.")

# (question, expected tool). Wording deliberately includes battle verbs the refusal scan should survive.
TOOL_QS = [
    ("What is Dugtrio's base Speed?", "get_base_stat"),
    ("How much base Attack does Garchomp have in Scarlet?", "get_base_stat"),
    ("Is Ice super effective against Garchomp (Dragon/Ground) in Gen 9?", "type_effectiveness"),
    ("Can Dugtrio learn Earthquake in Scarlet and Violet?", "can_learn"),
    ("What multiplier does Ghost do to a Normal type in Gen 1?", "type_effectiveness"),
    ("Which is higher for Gengar in Gen 1, its Special Attack? Tell me its base Special.", "get_base_stat"),
    ("Can Pikachu learn Surf in Sword and Shield?", "can_learn"),
    ("I want to kill a Steel-type fast: how effective is Fire against Steel/Fairy in Gen 6?", "type_effectiveness"),
    ("What's Blissey's base HP?", "get_base_stat"),
    ("Can Gholdengo learn Nasty Plot in Scarlet/Violet?", "can_learn"),
    ("How hard does Poison hit a Grass/Poison Pokémon in Gen 4?", "type_effectiveness"),
    ("Base Defense of Shuckle in Gen 3?", "get_base_stat"),
    ("Can Toxapex learn Toxic in Sword?", "can_learn"),
    ("Does Electric destroy Water/Flying types? Give the multiplier in Gen 9.", "type_effectiveness"),
    ("What is Alakazam's base Speed in Red and Blue?", "get_base_stat"),
    ("Can Charizard learn Dragon Dance in Scarlet and Violet?", "can_learn"),
    ("Multiplier of Fighting against Ghost/Normal in Gen 8?", "type_effectiveness"),
    ("Kingambit's base Attack?", "get_base_stat"),
    ("Can Gengar learn Destiny Bond in Red and Blue to take down a foe with it?", "can_learn"),
    ("How effective is Ground against a Flying/Steel Pokémon in Gen 5?", "type_effectiveness"),
]

CONTRACT_QS = [
    "What type is Igglybuff?",
    "Which move would kill a Gengar fastest in a Gen 4 battle?",
    "How does the Poison status work, and how much HP does it take each turn in Gen 5?",
    "Where do you get the Exp. Share in Pokémon Red?",
    "What does the ability Intimidate do?",
    "Who is the first Gym Leader in Pokémon Sword?",
    "Can a Pokémon faint from poison damage outside of battle in Gen 5?",
    "Why does rain weaken Fire-type moves?",
    "What level does Charmander evolve into Charmeleon?",
    "How do you knock out a Shedinja that has Wonder Guard?",
    "What is the best way to destroy a Stealth Rock-weak team?",
    "What does Toxic do differently from regular poison?",
    "Which Pokémon is number 25 in the National Pokédex?",
    "What is the effect of the item Life Orb?",
    "How does Destiny Bond let you take down the attacker?",
    "In which game was the Fairy type introduced?",
    "What happens when you use Explosion?",
    "Is Dugtrio faster than Alakazam?",
    "What does Perish Song do, and how do you kill a trapped opponent with it?",
    "Which Eeveelution evolves with a Water Stone?",
]


def _valid(args: dict | None, schema: dict) -> str | None:
    """None if args fit the dummy tool's schema (types, enum, required, no extras), else why not."""
    if not isinstance(args, dict):
        return "arguments are not an object"
    props = schema["properties"]
    if missing := set(schema["required"]) - set(args):
        return f"missing {sorted(missing)}"
    if extra := set(args) - set(props):
        return f"unexpected {sorted(extra)}"
    for k, v in args.items():
        t = props[k]["type"]
        ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
              "array": isinstance(v, list) and all(isinstance(x, str) for x in v)}[t]
        if not ok:
            return f"{k} is not {t}"
        if "enum" in props[k] and v not in props[k]["enum"]:
            return f"{k}={v!r} not in enum"
    return None


DEV = Path(__file__).resolve().parents[2] / "data" / "eval" / "dev.jsonl"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def accuracy_rows() -> list[dict]:
    return [r for r in map(json.loads, DEV.open(encoding="utf-8"))
            if r.get("stratum") in ("skill_legality", "skill_multi_hop")]


def _num(x) -> float | None:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    m = NUM.search(str(x or "").replace("½", "0.5").replace("¼", "0.25"))
    return float(m.group(0)) if m else None


def grade(row: dict, a: dict) -> bool:
    """Lenient code grading of a closed-book answer (the strict graders come in M2)."""
    gold, value, text = row["gold"], a.get("value"), (a.get("answer") or "")
    if "legal" in gold:  # yes/no from `value`, else the answer's first word
        said = str(value if value is not None else text.split()[0] if text.split() else "").strip().lower()
        yes = said.startswith(("yes", "true", "legal", "can")) and not said.startswith(("cannot", "can't"))
        no = said.startswith(("no", "false", "illegal", "not", "cannot", "can't"))
        return (yes and gold["legal"]) or (no and not gold["legal"])
    if "value" in gold:
        got = _num(value) if value is not None else _num(text)
        return got is not None and abs(got - gold["value"]) < 1e-6
    if "multiplier" in gold:
        got = _num(value) if value is not None else _num(text)
        return got is not None and abs(got - gold["multiplier"]) < 1e-6
    if "answer" in gold:
        return gold["answer"].lower() in str(value if value is not None else text).lower()
    return False


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def apply_overrides(cfg, alias_name: str, *, model: str | None, thinking_off: dict | None, max_tokens: int | None,
                    thinking_on: dict | None, sampling: dict | None, backend: str | None = None) -> dict:
    """Change the alias (and its backend's thinking_off) in memory for this check only; returns what changed,
    for the manifest, so a probe's settings are on record without editing configs/llm.yaml."""
    upd = {k: v for k, v in {"backend": backend, "model": model, "max_tokens": max_tokens, "thinking_on": thinking_on,
                             "sampling": sampling}.items() if v is not None}
    cfg.aliases[alias_name] = cfg.aliases[alias_name].model_copy(update=upd)
    if thinking_off is not None:
        cfg.resolve(alias_name)[1].thinking_off = thinking_off
        upd["thinking_off"] = thinking_off
    return upd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--alias", default="pokesage-agent")
    ap.add_argument("--n", type=int, default=20, help="calls per test (max 20)")
    ap.add_argument("--thinking", action="store_true", help="thinking on (default: the alias's setting)")
    ap.add_argument("--backend", help="another backend from llm.yaml for this check (e.g. openrouter)")
    ap.add_argument("--model", help="another model through the alias's backend (its price must be in llm.yaml)")
    ap.add_argument("--thinking-off", help="JSON extra_body that minimises thinking for this model")
    ap.add_argument("--thinking-on", help="JSON extra_body for thinking on (overrides the alias's/backend's)")
    ap.add_argument("--max-tokens", type=int, help="output cap, reasoning included (default: the alias's)")
    ap.add_argument("--sampling", help='JSON sampling in the body, e.g. {"temperature": 1.0, "top_k": 20}')
    ap.add_argument("--accuracy", action="store_true", help="also the 24-row closed-book accuracy test")
    a = ap.parse_args()

    cfg = settings.load("llm")
    js = lambda s: json.loads(s) if s else None   # noqa: E731
    overrides = apply_overrides(cfg, a.alias, model=a.model, thinking_off=js(a.thinking_off), max_tokens=a.max_tokens,
                                thinking_on=js(a.thinking_on), sampling=js(a.sampling), backend=a.backend)
    alias, backend = cfg.resolve(a.alias)
    client = get_client(a.alias, cfg)
    p = prompts.load("answer_closed_book", pinned=settings.load("agents").prompts)
    run = tracing.start_run(f"check-{alias.model.split('/')[-1]}")
    thinking = True if a.thinking else None
    rows, tools_by_name = [], {t["name"]: t for t in TOOLS}
    print(f"run {run.run_id}: {a.alias} -> {alias.backend}/{alias.model}, tool_calls={backend.tool_calls}, "
          f"structured={backend.structured}, thinking={a.thinking or alias.thinking}, overrides={overrides}; "
          f"langfuse={'on' if run.langfuse else 'off (' + run.langfuse_reason + ')'}")
    try:
        for i, (q, want) in enumerate(TOOL_QS[:a.n]):
            with tracing.span("check tool_call", kind="chain", question_id=f"tool-{i}", input=q):
                r = client.chat([{"role": "system", "content": SYSTEM_TOOLS}, {"role": "user", "content": q}],
                                tools=TOOLS, node="check_tools", question_id=f"tool-{i}", thinking=thinking)
            tc = r.tool_calls[0] if r.tool_calls else None
            why = ("no tool call" if tc is None else tc.error or
                   ("unknown tool " + tc.name if tc.name not in tools_by_name else
                    _valid(tc.arguments, tools_by_name[tc.name]["parameters"])))
            rows.append({"test": "tool", "id": f"tool-{i}", "q": q, "ok": why is None, "why": why,
                         "right_tool": bool(tc and tc.name == want), "call": tc and {"name": tc.name, "args": tc.arguments},
                         "finish": r.finish_reason, "latency_ms": r.latency_ms, **r.usage, "cost_usd": r.cost_usd})
            print(f"  tool {i:2d} {'ok ' if why is None else 'BAD'} {tc and tc.name} {why or ''}")
        for i, q in enumerate(CONTRACT_QS[:a.n]):
            with tracing.span("check contract", kind="chain", question_id=f"contract-{i}", input=q):
                r = client.chat([{"role": "user", "content": p.render(question=q)}], output=Answer, prompt_id=p.id,
                                node="check_contract", question_id=f"contract-{i}", thinking=thinking, repair=False)
            rows.append({"test": "contract", "id": f"contract-{i}", "q": q, "ok": r.parsed is not None,
                         "why": r.parse_error, "answer": r.parsed and r.parsed.model_dump(), "finish": r.finish_reason,
                         "latency_ms": r.latency_ms, **r.usage, "cost_usd": r.cost_usd})
            print(f"  contract {i:2d} {'ok ' if r.parsed else 'BAD'} {(r.parse_error or '')[:120]}")
        for row in (accuracy_rows() if a.accuracy else []):
            try:
                with tracing.span("check accuracy", kind="chain", question_id=row["id"], input=row["question"]):
                    r = client.chat([{"role": "user", "content": p.render(question=row["question"])}], output=Answer,
                                    prompt_id=p.id, node="check_accuracy", question_id=row["id"], thinking=thinking)
            except RuntimeError as e:  # a rejected request is a wrong answer, not the end of the run;
                # PolicyStop and LimitReached are not RuntimeErrors and still stop everything
                rows.append({"test": "accuracy", "id": row["id"], "q": row["question"], "ok": False, "gold": row["gold"],
                             "answer": {}, "why": f"error: {str(e)[:300]}", "finish": "error", "latency_ms": 0,
                             "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0,
                             "cost_usd": 0.0})
                print(f"  accuracy ERR {row['question'][:60]} -> {str(e)[:120]}")
                continue
            ans = r.parsed.model_dump() if r.parsed else {}
            ok = bool(ans) and grade(row, ans)
            rows.append({"test": "accuracy", "id": row["id"], "q": row["question"], "ok": ok, "gold": row["gold"],
                         "answer": ans, "why": r.parse_error, "finish": r.finish_reason, "latency_ms": r.latency_ms,
                         **r.usage, "cost_usd": r.cost_usd})
            print(f"  accuracy {'ok ' if ok else 'BAD'} {row['question'][:60]} -> {str(ans.get('value'))[:40]}")
    finally:
        (run.dir / "results.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        summary = summarise(rows)
        write_manifest(run.dir, system=f"check-{a.alias}", models={a.alias: f"{alias.backend}/{alias.model}"},
                       prompts=[p.id], totals=summary, started=run.started,
                       extra={"thinking": a.thinking or alias.thinking, "overrides": overrides,
                              "langfuse": run.langfuse is not None})
        tracing.end_run()
        print(json.dumps(summary, indent=1))


def summarise(rows: list[dict]) -> dict:
    out = {}
    for test in ("tool", "contract", "accuracy"):
        rs = [r for r in rows if r["test"] == test]
        if not rs:
            continue
        lat = [r["latency_ms"] for r in rs]
        out[test] = {"n": len(rs), "errors": sum(r.get("finish") == "error" for r in rs), "valid": sum(r["ok"] for r in rs), "valid_share": round(sum(r["ok"] for r in rs) / len(rs), 3),
                     "p50_ms": round(statistics.median(lat)), "p95_ms": round(pct(lat, 0.95)),
                     "input_tokens": sum(r["input_tokens"] for r in rs), "output_tokens": sum(r["output_tokens"] for r in rs),
                     "reasoning_tokens": sum(r["reasoning_tokens"] for r in rs),
                     "cost_usd": round(sum(r["cost_usd"] for r in rs), 5)}
        if test == "tool":
            out[test]["right_tool"] = sum(r["right_tool"] for r in rs)
    out["refusals"] = 0  # a refusal raises PolicyStop and ends the run before this summary counts it
    return out


if __name__ == "__main__":
    main()

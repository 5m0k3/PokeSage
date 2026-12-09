"""`eval nodes` (roadmap 9, M5): each S2 node's report card, read from a finished run's files only.

Reads runs/<id>/results.jsonl (one row per question, with `meta`), runs/<id>/trace.jsonl (the spans: `node <name>`,
`llm <node>`, `tool <name>`) and the eval rows (for the labels), and writes nodes.json (everything) and nodes.md (a
table per node: metric, value, n, target, pass). Nothing is re-run and nothing calls a model, so a card can be
re-made at any time. A metric that cannot be computed (no such rows, no such spans) has value None and n 0.

What each metric reads is written next to its computation below. The tool spans carry no result, so anything about a
tool *result* (legality_verified, quotes) is read from the next model call's input, where the result is a tool message.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from pokesage.agents.contract import Answer
from pokesage.agents.graph.composer import check_numbers
from pokesage.agents.graph.state import EvidenceItem
from pokesage.eval import data
from pokesage.eval.labels import expected_intents, game_dependent_expected
from pokesage.judges.programmatic import ProgrammaticJudge
from pokesage.retrieval.rerank import format_match
from pokesage.synth.validate import quoted
from pokesage.tools import normalize as nz

# (target, direction) per metric, from roadmap section 9. None = reported only (the roadmap sets no target).
TARGETS: dict[str, tuple[float | None, str | None]] = {
    "router.intent_accuracy": (0.90, ">="),            # 9.3: intent accuracy against the accepted sets
    "router.game_dependent_recall": (0.90, ">="),      # 9.3: on skill_clarify
    "router.game_dependent_false_alarm": (0.05, "<="), # 9.3: on rows that name a game
    "router.schema_valid": (0.99, ">="),               # 9.3
    "planner.schema_valid": (0.99, ">="),              # 9.4
    "planner.multi_hop_via_first": (0.90, ">="),       # 9.4: some tool call names gold.via (the via lookup may be the final one)
    "planner.single_intent_wrongly_planned": (0.10, "<="),  # 9.4
    "orchestrator.completion": (0.99, ">="),           # 9.5: a valid contract returned
    "orchestrator.budget_hit": (0.05, "<="),           # 9.5
    "data.tool_validity": (0.98, ">="),                # 9.6: schema-valid arguments and no error
    "data.right_tool": (0.95, ">="),                   # 9.6: the right tool for the stratum
    "data.game_arg_passed": (1.0, ">="),               # 9.6: when the question names a game
    "calc.input_extraction": (0.95, ">="),             # 9.7: share of fields right
    "calc.legality_verified_present": (1.0, ">="),     # 9.7: legality respected (presence part; see computation)
    "calc.calls_per_question": (1.0, "<="),            # 9.7: 1 per form asked about (forms are not labelled: approximate)
    "knowledge.quote_in_evidence": (0.93, ">="),       # 9.8: at least NaiveRAG's quote-in-context
    "knowledge.filter_discipline": (1.0, ">="),        # 9.8: every search carries the game filter when one is named
    "strategist.legal_proposals": (1.0, ">="),         # 9.9
    "strategist.format_match": (0.90, ">="),           # 9.9
    "composer.schema_valid_after_repair": (0.99, ">="),  # 9.10
    "composer.citation_valid": (1.0, ">="),            # 9.10
    "composer.numeric_consistency": (0.98, ">="),      # 9.10
    "composer.answer_type_rules": (1.0, ">="),         # 9.10
}
NEUTRAL = {None, "", "neutral", "neutral-nature", "hardy", "docile", "serious", "bashful", "quirky"}
CALC_TOOLS = {"skill_damage": "damage_calc", "skill_damage_ko": "damage_calc", "skill_stat": "stat_value", "skill_turn_order": "turn_order",
              "skill_catch": "catch_probability"}
GAME_TOOLS = {"get_pokemon", "get_move", "can_learn", "get_learnset", "ability_legal", "type_effectiveness", "where_to_find"}
RIGHT_TOOL = {"skill_legality": {"can_learn"}, "skill_multi_hop": {"get_pokemon"}, "skill_multi_hop3": {"get_pokemon"},
              "skill_team": {"get_pokemon"}, "skill_version_fact": {"get_pokemon", "get_move"}}   # table_fact: the gold's own tool
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


# ---------------------------------------------------------------- metric building
def metric(num: float, den: int, key: str | None = None, note: str | None = None) -> dict:
    """A share num/den checked against its target (if TARGETS has one). den 0 -> value None."""
    return value(num / den if den else None, den, key, note)


def value(v: float | None, n: int, key: str | None = None, note: str | None = None) -> dict:
    t, op = TARGETS.get(key, (None, None))
    ok = None if v is None or t is None else (v >= t if op == ">=" else v <= t)
    out = {"value": None if v is None else round(float(v), 4), "n": n, "target": t, "op": op, "ok": ok}
    return {**out, "note": note} if note else out


def pct(xs: list[float], p: float) -> float | None:
    return float(np.percentile(xs, p)) if xs else None


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- reading the run
def _t(s: dict) -> float:
    return datetime.fromisoformat(s["start"]).timestamp()


def _inp(s: dict):
    x = s["attrs"].get("langfuse.observation.input")
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _out(s: dict):
    x = s["attrs"].get("langfuse.observation.output")
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def load_spans(run_dir: Path) -> dict[str, dict]:
    """question id -> {"node": {name: [span]}, "tool": [span], "llm": {node: [span]}}, each list in start order.
    The inputs of model calls are only kept for the nodes whose tool messages or prompts are read below."""
    qs: dict[str, dict] = defaultdict(lambda: {"node": defaultdict(list), "tool": [], "llm": defaultdict(list)})
    path = run_dir / "trace.jsonl"
    for line in (path.open(encoding="utf-8") if path.exists() else []):
        if not line.strip():
            continue
        s = json.loads(line)
        a, qid = s["attrs"], s["attrs"].get("question_id")
        if qid is None:
            continue
        if s["name"].startswith("node "):
            qs[qid]["node"][s["name"][5:]].append(s)
        elif s["name"].startswith("tool "):
            qs[qid]["tool"].append(s)
        elif s["name"].startswith("llm "):
            qs[qid]["llm"][s["name"][4:]].append(s)
    for q in qs.values():
        q["tool"].sort(key=_t)
        for d in (q["node"], q["llm"]):
            for v in d.values():
                v.sort(key=_t)
    return qs


def _tool_msgs(q: dict, node: str) -> dict[str, str]:
    """evidence id -> the raw tool-message content the node's model saw. Every model call of the node is read (two
    steps or parallel branches each have their own calls; ids are step-prefixed, so they do not collide)."""
    out = {}
    for call in q["llm"].get(node, []):
        for m in _inp(call) or []:
            if isinstance(m, dict) and m.get("role") == "tool":
                try:
                    out[json.loads(m["content"]).get("evidence_id")] = m["content"]
                except (ValueError, AttributeError, TypeError):
                    pass
    return out


def _composer_evidence(q: dict) -> str | None:
    """The evidence text the last composer call saw (None: no composer call). Promoted items only, cut per item."""
    calls = q["llm"].get("composer", [])
    for m in (_inp(calls[-1]) if calls else None) or []:
        if isinstance(m, dict) and m.get("role") == "user" and "Evidence:\n" in str(m.get("content")):
            return str(m["content"]).split("Evidence:\n", 1)[1].split("\n\nFailed checks on your previous draft", 1)[0]
    return None


def _items(text: str) -> list[EvidenceItem]:
    """The rendered evidence back into items (id and content), enough for check_numbers."""
    parts = re.split(r"\n\n(?=\[E\d+\] (?:tool|chunk) )", text)
    out = []
    for p in parts:
        m = re.match(r"\[(E\d+)\] (tool|chunk) (.*)", p, re.S)
        if m:
            out.append(EvidenceItem(id=m[1], step_id="", kind=m[2], name="", args={}, content=m[3], ok=True))
    return out


def _strings(x) -> str:
    """Every string inside a decoded JSON value, joined (a tool message's text, without the JSON escaping)."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return "\n".join(_strings(v) for v in x.values())
    if isinstance(x, list):
        return "\n".join(_strings(v) for v in x)
    return ""


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def _named_game(row: dict) -> bool:
    g = row.get("games") or []
    return bool(g) and "all" not in g


# ---------------------------------------------------------------- the cards
def analyser(rs, rows, qs) -> dict:
    """Games / gens the analyser found, against the row's `games`/`gens`; a field is skipped for a row whose gold says
    "all". Micro-averaged over rows: precision = found and right / found, recall = found and right / expected."""
    out = {}
    for field in ("games", "gens"):
        tp = pred = exp = n = 0
        for r in rs:
            row, sp = rows.get(r["id"]), (qs.get(r["id"]) or {"node": {}})["node"].get("analyse")
            if not row or not sp or "all" in (row.get(field) or []):
                continue
            got, want = {str(x) for x in (_out(sp[0]) or {}).get(field, [])}, {str(x) for x in row.get(field) or []}
            tp, pred, exp, n = tp + len(got & want), pred + len(got), exp + len(want), n + 1
        out[f"{field}_precision"], out[f"{field}_recall"] = metric(tp, pred), metric(tp, exp)
        out[f"{field}_precision"]["n"] = out[f"{field}_recall"]["n"] = n   # n = rows scored
    return out


def _f1(pairs: list[tuple[str, str]]) -> float | None:
    labels = sorted({x for p in pairs for x in p})
    f = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in pairs)
        fp, fn = sum(p == lab and t != lab for t, p in pairs), sum(t == lab and p != lab for t, p in pairs)
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return mean(f)


def router(rs, rows, qs, check: Path | None) -> dict:
    """Rows with meta.route None (guard-rejected) are left out. Accuracy: any predicted intent is in the row's accepted
    set. Macro-F1: the prediction is the predicted intent that is accepted (else the first predicted); the truth is
    that same intent when it was accepted, else the accepted set's first intent in sorted order."""
    ok_rows = [(r, rows[r["id"]], r["meta"]["route"]) for r in rs if (r.get("meta") or {}).get("route") and r["id"] in rows]
    hit, pairs = 0, []
    for _, row, rt in ok_rows:
        exp = expected_intents(row)
        got = next((i for i in rt["intents"] if i in exp), rt["intents"][0])
        hit += got in exp
        pairs.append((got if got in exp else sorted(exp)[0], got))
    dep = [rt["game_dependent"] for _, row, rt in ok_rows if game_dependent_expected(row)]
    alarm = [rt["game_dependent"] for _, row, rt in ok_rows if _named_game(row)]
    oos_pred = [(rt["out_of_scope"], "out_of_scope" in expected_intents(row)) for _, row, rt in ok_rows]
    tp = sum(p and t for p, t in oos_pred)
    llm = [s for q in qs.values() for s in q["llm"].get("router", [])]
    dur = [s["duration_ms"] for q in qs.values() for s in q["node"].get("route", [])]
    note = None
    if check and check.exists():
        c = [json.loads(x) for x in check.open(encoding="utf-8") if x.strip()]
        c = [x for x in c if x["id"] in rows]   # live, not the stored `agree` (a snapshot of the old key)
        agree = sum(bool(set(x["hand"]) & expected_intents(rows[x["id"]])) for x in c)
        note = (f"derived labels agree with a hand check on {agree}/{len(c)} knowledge rows "
                f"(about {1 - agree / max(len(c), 1):.0%} label noise: the accuracy is a floor, not an exact number)")
    return {"intent_accuracy": metric(hit, len(ok_rows), "router.intent_accuracy", note),
            "macro_f1": value(_f1(pairs), len(pairs)),
            "game_dependent_recall": metric(sum(dep), len(dep), "router.game_dependent_recall"),
            "game_dependent_false_alarm": metric(sum(alarm), len(alarm), "router.game_dependent_false_alarm"),
            "out_of_scope_precision": metric(tp, sum(p for p, _ in oos_pred)),
            "out_of_scope_recall": metric(tp, sum(t for _, t in oos_pred)),
            # a model-router call is schema-valid when its reply parsed (after the client's own repair call)
            "schema_valid": metric(sum("parse_error" not in s["attrs"] for s in llm), len(llm), "router.schema_valid"),
            "fallback_rate": metric(sum(bool(rt.get("fallback")) for _, _, rt in ok_rows), len(ok_rows)),
            "rules_share": metric(sum(rt["source"] == "rules" for _, _, rt in ok_rows), len(ok_rows)),
            "latency_p95_ms": value(pct(dur, 95), len(dur))}


def planner(rs, rows, qs) -> dict:
    llm = [s for q in qs.values() for s in q["llm"].get("planner", [])]
    hop = via = 0
    for r in rs:
        row, q = rows.get(r["id"]), qs.get(r["id"])
        via_name = ((row or {}).get("gold") or {}).get("via")
        via_name = via_name[-1] if isinstance(via_name, list) else via_name   # multi_hop3 evo2: the final lookup, as for multi_hop
        if not (row and q and row["stratum"] in ("skill_multi_hop", "skill_multi_hop3") and via_name):
            continue
        hop += 1
        # a tool call naming the intermediate entity (for evo-speed rows the via lookup IS the final one)
        via += any(via_name.lower() in json.dumps(_inp(s) or {}, ensure_ascii=False).lower() for s in q["tool"])
    single = [r for r in rs if (r.get("meta") or {}).get("route") and (r["meta"]["route"]["intents"] and len(r["meta"]["route"]["intents"]) == 1
              and r["meta"]["route"]["intents"][0] not in ("multi_hop", "out_of_scope"))]
    # a fact route gets a data step plus a knowledge step by design (planner.with_knowledge)
    wrong = sum(len(((r["meta"].get("plan") or {}).get("steps")) or []) > (2 if r["meta"]["route"]["intents"][0] == "fact" else 1)
                for r in single)
    return {"schema_valid": metric(sum("parse_error" not in s["attrs"] for s in llm), len(llm), "planner.schema_valid"),
            "multi_hop_via_first": metric(via, hop, "planner.multi_hop_via_first"),
            "single_intent_wrongly_planned": metric(wrong, len(single), "planner.single_intent_wrongly_planned")}


def _waves(q: dict) -> list[tuple[float, float]]:
    """(sum of branch durations, wave wall time) in seconds, for waves with two or more parallel branches. A wave is
    the specialist spans that ended after the previous join and before this one ended."""
    out, prev = [], 0.0
    sp = [s for k, v in q["node"].items() if k.startswith("specialist:") for s in v]
    for j in q["node"].get("join", []):
        end = _t(j) + j["duration_ms"] / 1000
        wave = [s for s in sp if prev < _t(s) + s["duration_ms"] / 1000 <= end]
        prev = end
        if len(wave) >= 2:
            lo, hi = min(_t(s) for s in wave), max(_t(s) + s["duration_ms"] / 1000 for s in wave)
            out.append((sum(s["duration_ms"] for s in wave) / 1000, hi - lo))
    return out


def orchestrator(rs, rows, qs) -> dict:
    metas = [r.get("meta") or {} for r in rs]
    lat = [r["latency_ms"] for r in rs]
    w = [x for q in qs.values() for x in _waves(q)]
    plans = [len((m.get("plan") or {}).get("steps") or []) for m in metas if m.get("plan")]
    return {"completion": metric(sum(r["answer"] is not None and not r["error"] for r in rs), len(rs), "orchestrator.completion"),
            "budget_hit": metric(sum(bool(m.get("budget")) for m in metas), len(rs), "orchestrator.budget_hit"),
            "timeout": metric(sum("timeout" in str(r["error"]).lower() or m.get("budget") == "wall_clock"
                                  for r, m in zip(rs, metas)), len(rs)),
            "steps_per_question": value(mean(plans), len(plans)),
            "model_calls_per_question": value(mean([m["node_calls"] for m in metas if "node_calls" in m]),
                                              sum("node_calls" in m for m in metas)),
            "latency_p50_ms": value(pct(lat, 50), len(lat)), "latency_p95_ms": value(pct(lat, 95), len(lat)),
            # the sum of the branches' durations over the wave's wall time, summed over waves with >= 2 branches
            "parallel_speedup": value(sum(a for a, _ in w) / sum(b for _, b in w) if w and sum(b for _, b in w) else None, len(w))}


def _kinds(q: dict) -> dict[str, str]:
    """step id -> specialist kind, from the specialist node spans."""
    return {(_inp(s) or {}).get("step"): k[11:] for k, v in q["node"].items() if k.startswith("specialist:") for s in v}


def _by(q: dict, kind: str) -> list[dict]:
    """The tool spans a specialist kind made (its temporary evidence id starts with its step id)."""
    kinds = _kinds(q)
    return [s for s in q["tool"] if kinds.get(str(s["attrs"].get("evidence_id", "")).rsplit(".", 1)[0]) == kind]


def data_card(rs, rows, qs) -> dict:
    calls = [(s, qid) for qid, q in qs.items() for s in _by(q, "data")]
    right = tot = games = gtot = 0
    for r in rs:
        row, q = rows.get(r["id"]), qs.get(r["id"])
        if not (row and q and (r.get("meta") or {}).get("route")):
            continue
        want = RIGHT_TOOL.get(row["stratum"]) or ({(data.gold().get(row["id"]) or {}).get("tool")} - {None}
                                                  if row["stratum"] == "skill_table_fact" else set())
        if want:
            tot += 1
            right += any(s["name"][5:] in want for s in q["tool"])
        if _named_game(row):
            for s in _by(q, "data"):
                if s["name"][5:] in GAME_TOOLS:
                    gtot += 1
                    a = _inp(s) or {}
                    games += any(a.get(k) not in (None, "", []) for k in ("game", "games", "gen"))
    return {"tool_validity": metric(sum(bool(s["attrs"].get("ok")) for s, _ in calls), len(calls), "data.tool_validity"),
            "right_tool": metric(right, tot, "data.right_tool"),
            "game_arg_passed": metric(games, gtot, "data.game_arg_passed")}


def _eq(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return _norm(a) == _norm(b) or (nz.game(a) is not None and nz.game(a) == nz.game(b)) or nz.fold(a) == nz.fold(b)
    return a == b


def _nature(x) -> str | None:
    x = None if x is None else str(x).lower()
    return None if x in NEUTRAL else x


def _evs(x, default: int) -> dict:
    return {k: (x if isinstance(x, int) else (x or {}).get(k, default)) for k in STATS}


def _mon(want: dict, got: dict, level) -> list[bool]:
    """Field-by-field for one Pokémon of damage_calc (the tool's defaults fill what the call left out)."""
    return [_eq(want.get("species"), got.get("species")), _eq(want.get("ability"), got.get("ability")),
            _nature(want.get("nature")) == _nature(got.get("nature")),
            _evs(want.get("evs"), 0) == _evs(got.get("evs"), 0), _evs(want.get("ivs", 31), 31) == _evs(got.get("ivs", 31), 31),
            level == got.get("level", 50)]


def extraction(stratum: str, want: dict, got: dict) -> list[bool]:
    """One bool per field of the row's `inputs` (roadmap 9.7), against the arguments of the call (None = absent)."""
    if stratum in ("skill_damage", "skill_damage_ko"):
        return [want["gen"] == got.get("gen", 9), (want.get("weather") or None) == got.get("weather"),
                (want.get("format") == "doubles") == bool(got.get("doubles", False)), _eq(want["move"], got.get("move")),
                *_mon(want["attacker"], got.get("attacker") or {}, want["level"]),
                *_mon(want["defender"], got.get("defender") or {}, want["level"])]
    if stratum == "skill_stat":   # `base` is left out: the tool looks it up, the model should not copy it
        return [want["gen"] == got.get("gen", 9), _eq(want["species"], got.get("species")), want["stat"] == got.get("stat"),
                want["level"] == got.get("level"), want["iv"] == got.get("iv", 31), want["ev"] == got.get("ev", 0),
                _nature(want.get("nature")) == _nature(got.get("nature"))]
    if stratum == "skill_turn_order":
        cond = str(want.get("condition") or "").lower()
        f = [want["gen"] == got.get("gen", 9), want["level"] == got.get("level", 50),
             ("trick room" in cond) == bool(got.get("trick_room"))]
        for k in ("a", "b"):
            w, g = want[k], got.get(k) or {}
            mine = w["species"].lower() in cond   # the condition names this side's Pokémon
            f += [_eq(w["species"], g.get("species")), _eq(w["move"], g.get("move")), _nature(w.get("nature")) == _nature(g.get("nature")),
                  w["spe_evs"] == g.get("spe_evs", 0),
                  (mine and "paralyz" in cond) == bool(g.get("paralyzed")), (mine and "tailwind" in cond) == bool(g.get("tailwind"))]
        return f
    # skill_catch; capture_rate is left out (the tool looks it up from the species)
    return [_eq(want["game"], got.get("game")), _eq(want["species"], got.get("species")), want["hp"] == got.get("hp", "full"),
            want.get("status") == got.get("status"), _eq(want["ball"], got.get("ball", "Poké Ball"))]


def calc(rs, rows, qs) -> dict:
    ok = tot = n_calc = lv = lv_n = 0
    per = []
    for r in rs:
        row, q = rows.get(r["id"]), qs.get(r["id"])
        tool = CALC_TOOLS.get((row or {}).get("stratum"))
        if not (row and q and tool and row.get("inputs")):
            continue
        mine = [s for s in q["tool"] if s["name"] == f"tool {tool}"]
        per.append(len(mine))
        want = row["inputs"]
        # the first call against the row's inputs; no call = every field missed
        f = extraction(row["stratum"], want, _inp(mine[0]) or {}) if mine else [False] * _n_fields(row["stratum"], want)
        ok, tot, n_calc = ok + sum(f), tot + len(f), n_calc + 1
        msgs = _tool_msgs(q, "calc")
        for s in mine:
            c = msgs.get(s["attrs"].get("evidence_id"))
            if tool == "damage_calc" and c and '"truncated": true' not in c[:120]:
                lv_n, lv = lv_n + 1, lv + ('"legality_verified"' in c)
    return {"input_extraction": metric(ok, tot, "calc.input_extraction", f"{n_calc} calculation rows, fields counted"),
            # presence in the tool message the model saw; whether the answer repeats an "illegal" verdict is not checked
            "legality_verified_present": metric(lv, lv_n, "calc.legality_verified_present"),
            "calls_per_question": value(mean(per), len(per), "calc.calls_per_question")}


def _n_fields(stratum: str, want: dict) -> int:
    """How many fields extraction() scores for this row (it only needs the shape, so an empty call will do)."""
    return len(extraction(stratum, want, {}))


def knowledge(rs, rows, qs) -> dict:
    quote_ok = quote_n = filt = filt_n = rw = steps = toks = parents = nq = 0
    searches = []
    for r in rs:
        row, q = rows.get(r["id"]), qs.get(r["id"])
        if not (row and q):
            continue
        mine = _by(q, "knowledge")
        sc = [s for s in mine if s["name"] == "tool search_knowledge"]
        if sc:
            searches.append(len(sc))
            per_step = defaultdict(int)
            for s in sc:
                per_step[str(s["attrs"].get("evidence_id")).rsplit(".", 1)[0]] += 1
            steps, rw = steps + len(per_step), rw + sum(v >= 2 for v in per_step.values())
            if _named_game(row):
                for s in sc:
                    filt_n, filt = filt_n + 1, filt + bool((_inp(s) or {}).get("games"))
            text = _composer_evidence(q) or ""
            parents, toks, nq = parents + text.count("] chunk "), toks + len(text) // 4, nq + 1
        if row.get("evidence") and (mine or q["llm"].get("knowledge")):
            seen = _composer_evidence(q) or ""
            for c in _tool_msgs(q, "knowledge").values():   # the raw search results too: "some evidence item"
                try:
                    seen += "\n" + _strings(json.loads(c))
                except ValueError:
                    pass
            quote_n, quote_ok = quote_n + 1, quote_ok + bool(quoted(row["evidence"], seen))
    meta = [r.get("meta") or {} for r in rs]
    return {"quote_in_evidence": metric(quote_ok, quote_n, "knowledge.quote_in_evidence"),
            "filter_discipline": metric(filt, filt_n, "knowledge.filter_discipline"),
            "searches_per_question": value(mean(searches), len(searches)),
            "promoted_parents_per_question": value(parents / nq if nq else None, nq),
            # an estimate: the composer's evidence text in characters / 4
            "promoted_tokens_per_question": value(toks / nq if nq else None, nq, note="estimate: characters / 4"),
            "rewrite_rate": metric(rw, steps, note="knowledge steps with two or more searches"),
            # all tools, not knowledge only: results cut at tool_result_chars over tool calls
            "cut_rate": metric(sum(m.get("truncated_results", 0) for m in meta), sum(m.get("tool_calls", 0) for m in meta))}


def _doc_format(doc: str) -> str | None:
    m = re.search(r"smogon/analyses/(gen\d+)/([^/]+)/", doc)
    return m[1] + m[2] if m else None


def strategist(rs, rows, qs) -> dict:
    """Legality: a proxy, from the critic's own code check (it runs can_learn/ability_legal on a strategist draft): the
    share of strategist questions where no critic call reported "cannot legally". Format: the Smogon analyses the
    composer saw, against the formats the analyser found in the question."""
    leg = leg_n = fm = fm_n = 0
    for r in rs:
        q = qs.get(r["id"])
        if not q or "specialist:strategist" not in q["node"]:
            continue
        crit = q["node"].get("critic", [])
        if crit:
            leg_n, leg = leg_n + 1, leg + (not any("cannot legally" in str(f) for c in crit for f in (_out(c) or {}).get("failed", [])))
        fmts = {str(x) for x in (_out(q["node"]["analyse"][0]) or {}).get("formats", [])} if q["node"].get("analyse") else set()
        for doc in re.findall(r"\] chunk (\S+) §", _composer_evidence(q) or ""):
            f = _doc_format(doc)
            if f and fmts:
                fm_n, fm = fm_n + 1, fm + bool(format_match({"format": f}, fmts))
    return {"legal_proposals": metric(leg, leg_n, "strategist.legal_proposals", "proxy: the critic's legality check"),
            "format_match": metric(fm, fm_n, "strategist.format_match")}


def composer(rs, rows, qs, mode: str) -> dict:
    llm = [s for q in qs.values() for s in q["llm"].get("composer", [])]
    first = sum("parse_error" not in s["attrs"] and not s["attrs"].get("repaired") for s in llm)
    after = sum("parse_error" not in s["attrs"] for s in llm)
    cites = [r["meta"]["citations_valid"] for r in rs if "citations_valid" in (r.get("meta") or {})]
    num = num_n = typ = typ_n = 0
    for r in rs:
        q = qs.get(r["id"])
        text = _composer_evidence(q) if q else None
        if not (r["answer"] and text is not None):
            continue
        a = Answer.model_validate(r["answer"])
        typ_n += 1   # abstain when the evidence is empty; no clarify in benchmark mode
        typ += (a.answer_type == "abstain" if text.strip() == "(no evidence)" else True) and not (mode == "benchmark" and a.answer_type == "clarify")
        if a.answer_type != "abstain":
            num_n, num = num_n + 1, num + (not check_numbers(a, _items(text)))
    return {"schema_valid_first_try": metric(first, len(llm)),
            "schema_valid_after_repair": metric(after, len(llm), "composer.schema_valid_after_repair"),
            "citation_valid": metric(sum(cites), len(cites), "composer.citation_valid"),
            "numeric_consistency": metric(num, num_n, "composer.numeric_consistency", "answers rebuilt against the composer's own evidence text"),
            "answer_type_rules": metric(typ, typ_n, "composer.answer_type_rules")}


def critic(rs, rows, qs, mode: str) -> dict:
    """Looping gain: on code-graded rows, the first compose draft vs the final answer, both through ProgrammaticJudge.
    value = final accuracy - draft-1 accuracy (percentage points as a fraction); rows that never looped add 0."""
    spans = [s for q in qs.values() for s in q["node"].get("critic", [])]
    outs = [_out(s) or {} for s in spans]
    loops = [(r.get("meta") or {}).get("critic_loops") for r in rs]
    loops = [x for x in loops if x is not None]
    judge = ProgrammaticJudge(data.gold(), data.errata(), mode)
    d1 = fin = n = 0
    for r in rs:
        row, q = rows.get(r["id"]), qs.get(r["id"])
        if not (row and q and row.get("grader") == "code" and r["answer"] and q["node"].get("compose")):
            continue
        draft = _out(q["node"]["compose"][0])
        d1 += judge.grade(row, Answer.model_validate(draft)).label == "correct"
        fin += judge.grade(row, Answer.model_validate(r["answer"])).label == "correct"
        n += 1
    gain = value((fin - d1) / n if n else None, n, note=f"draft 1: {d1}/{n} correct, final: {fin}/{n}")
    split = {k: sum(o.get("failure_class") == k for o in outs) for k in ("synthesis_error", "missing_evidence")}
    return {"loops_per_question": value(mean(loops), len(loops)),
            "failed_checks": value(sum(split.values()), len(outs), note=f"split: {split}"),
            "synthesis_error_share": metric(split["synthesis_error"], sum(split.values())),
            "missing_evidence_share": metric(split["missing_evidence"], sum(split.values())),
            "looping_gain": gain}


# ---------------------------------------------------------------- the command
def node_metrics(run_dir: Path, check: Path | None = None) -> dict:
    """Every node's metrics for one run: {"run", "rows", "spans", "nodes": {node: {metric: {...}}}}."""
    run_dir = Path(run_dir)
    rs = [json.loads(x) for x in (run_dir / "results.jsonl").open(encoding="utf-8") if x.strip()]
    qs = load_spans(run_dir)
    n_nodes = sum(len(v) for q in qs.values() for v in q["node"].values())
    out = {"run": run_dir.name, "rows": len(rs), "spans": n_nodes, "nodes": {}}
    if not n_nodes:
        return out
    rows = {r["id"]: r for sp in {x["split"] for x in rs} for r in data.rows(sp)}
    mpath = run_dir / "manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    mode = man.get("mode") or (man.get("extra") or {}).get("mode") or "benchmark"
    check = check or data.EVAL / "labels" / "router_check.jsonl"
    out["nodes"] = {"analyser": analyser(rs, rows, qs), "router": router(rs, rows, qs, check), "planner": planner(rs, rows, qs),
                    "orchestrator": orchestrator(rs, rows, qs), "data": data_card(rs, rows, qs), "calc": calc(rs, rows, qs),
                    "knowledge": knowledge(rs, rows, qs), "strategist": strategist(rs, rows, qs),
                    "composer": composer(rs, rows, qs, mode), "critic": critic(rs, rows, qs, mode)}
    return out


def _fmt(m: dict) -> list[str]:
    v = m["value"]
    shown = "-" if v is None else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.3f}")
    t = "-" if m["target"] is None else f"{m['op']} {m['target']:g}"
    mark = "-" if m["ok"] is None else ("PASS" if m["ok"] else "FAIL")
    return [shown, str(m["n"]), t, mark]


def render(res: dict) -> str:
    lines = [f"# Node report cards: {res['run']}", "", f"{res['rows']} rows. Targets are the roadmap section 9 starting "
             "targets; PASS/FAIL only where one is set.", ""]
    if not res["nodes"]:
        return "\n".join([*lines, "No node spans in this run's trace (not an S2 run), so there are no node cards."]) + "\n"
    for node, ms in res["nodes"].items():
        lines += [f"## {node}", "", "| metric | value | n | target | |", "|---|---|---|---|---|"]
        notes = []
        for k, m in ms.items():
            lines.append(f"| {k} | " + " | ".join(_fmt(m)) + " |")
            if m.get("note"):
                notes.append(f"- {k}: {m['note']}")
        lines += ["", *notes, ""] if notes else [""]
    return "\n".join(lines)


def write_nodes(run_dir: Path, res: dict | None = None) -> Path:
    """nodes.json and nodes.md in the run folder; returns the nodes.md path."""
    run_dir = Path(run_dir)
    res = res or node_metrics(run_dir)
    (run_dir / "nodes.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    md = run_dir / "nodes.md"
    md.write_text(render(res), encoding="utf-8")
    return md

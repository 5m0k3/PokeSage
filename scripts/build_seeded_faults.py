"""Build the critic's seeded-fault set (roadmap 9.11): correct answers damaged on purpose, so the labels are known.

    python scripts/build_seeded_faults.py [runs/<an S2a or S2 dev run>]   # -> data/eval/seeded_faults.jsonl

Source: the correct answers of a dev run, with the tool evidence each one cited, recovered from the run's trace (the
`tool` messages in the last LLM call's input). Each record is a draft the critic's validators can be run on:
{draft_id, row_id, fault, answer (contract), items (EvidenceItem dicts), route, pokemon, game, detail}.

Faults (deterministic, seed 0), 25 drafts each plus 100 undamaged originals:
  wrong_gen        game_assumed set to a game outside the question's games          (code: check_game)
  changed_number   one cited number changed to a value no evidence item holds       (code: check_numbers)
  uncited_number   a sentence with a number no evidence holds, no citation (13)     (code: check_numbers)
  uncited_subtle   a plausible sentence with no number, no citation (12)            (LLM self-check only)
  illegal_move     a move the Pokémon can't learn swapped into a Smogon set answer  (code: check_legality)
Originals measure false rejects. Rebuild it only if the source run changes; the file is the fixed test set.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pokesage.retrieval.query import plain  # noqa: E402
from pokesage.tools.registry import all_tools  # noqa: E402

SRC = ROOT / "runs" / "20261118T120117Z-s2a-1f1fcf"   # S2a v2 dev run (2026-11-18)
OUT = ROOT / "data" / "eval" / "seeded_faults.jsonl"
GAME_OF_GEN = {9: "scarlet-violet", 8: "sword-shield", 7: "ultra-sun-ultra-moon", 6: "omega-ruby-alpha-sapphire",
               5: "black-2-white-2", 4: "heartgold-soulsilver", 3: "emerald", 2: "crystal", 1: "yellow"}
ILLEGAL = ["Spore", "Shell Smash", "Quiver Dance", "Geomancy", "V-create", "Belly Drum", "Shift Gear", "Tail Glow"]
SUBTLE = ["It is also the most popular choice for Nuzlocke runs.", "Most players consider this the strongest option in the series.",
          "This was changed again in a later patch.", "Game Freak confirmed this in an interview."]
NUM = re.compile(r"\d+(?:\.\d+)?")


def evidence(run: Path) -> dict[str, list[dict]]:
    """question id -> the tool results its last LLM call could see, as EvidenceItem dicts."""
    last: dict[str, dict] = {}
    for s in map(json.loads, (run / "trace.jsonl").open(encoding="utf-8")):
        a = s["attrs"]
        # the judge's call carries the same question_id; only the system's own calls hold its evidence
        if s["name"].startswith("llm") and a.get("question_id") and a.get("alias") != "pokesage-judge":
            if a["question_id"] not in last or s["start"] > last[a["question_id"]]["start"]:
                last[a["question_id"]] = s
    out = {}
    for qid, s in last.items():
        msgs = s["attrs"].get("langfuse.observation.input") or []
        names = {c["id"]: c["function"]["name"] for m in msgs if isinstance(m, dict) for c in m.get("tool_calls") or []}
        items = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "tool":
                try:
                    r = json.loads(m["content"])
                except ValueError:
                    continue
                items.append({"id": r.get("evidence_id"), "step_id": "s2a", "kind": "tool",
                              "name": names.get(m.get("tool_call_id"), r.get("source") or "?"), "args": {},
                              "content": json.dumps(r.get("data", r.get("partial")), ensure_ascii=False, default=str),
                              "ok": bool(r.get("ok", True)), "error": r.get("error"), "promoted": True})
        out[qid] = items
    return out


def moves() -> set[str]:
    path = ROOT / "data" / "merged" / "structured" / "entities.csv"
    return {plain(r["name"]): r["name"] for r in csv.DictReader(path.open(encoding="utf-8")) if r["kind"] == "move"}


def main(run: Path = SRC) -> None:
    rnd = random.Random(0)
    rows = {r["id"]: r for r in map(json.loads, (ROOT / "data" / "eval" / "dev.jsonl").open(encoding="utf-8"))}
    ev = evidence(run)
    ok = [r for r in map(json.loads, (run / "results.jsonl").open(encoding="utf-8"))
          if r["verdict"] == "correct" and r["answer"] and ev.get(r["id"])]
    rnd.shuffle(ok)
    T, MOVES = all_tools(), moves()

    def route(row):
        g = [x for x in row["games"] if x != "all"]
        return {"intents": ["strategy"] if row["bucket"] == "smogon" else ["fact"], "games": g,
                "gens": [int(x) for x in row["gens"] if str(x).isdigit()], "game_dependent": row["stratum"] == "skill_clarify",
                "out_of_scope": False, "source": "rules"}

    def rec(r, fault, ans, detail="", pokemon=None, game=None):
        return {"draft_id": f"{fault}:{r['id']}", "row_id": r["id"], "fault": fault, "answer": ans, "items": ev[r["id"]],
                "route": route(rows[r["id"]]), "pokemon": pokemon, "game": game, "detail": detail}

    out, used = [], set()

    def pick(pred, n):
        got = []
        for r in ok:
            if len(got) == n:
                break
            if r["id"] not in used and pred(r):
                got.append(r)
                used.add(r["id"])
        return got

    # illegal_move: a Smogon set answer naming a move; swap in one the Pokémon can't learn in that format's game
    def smogon_move(r):
        row = rows[r["id"]]
        if row["bucket"] != "smogon":
            return None
        found = [m for p, m in MOVES.items() if re.search(rf"\b{re.escape(m)}\b", r["answer"]["answer"])]
        return found[0] if found else None
    for r in pick(smogon_move, 25):
        row = rows[r["id"]]
        mon = Path(row["doc"]).stem.replace("-", " ").title()
        m = re.search(r"/gen(\d)", row["doc"])
        if not m:   # Champions and other non-generation formats: no single game to check legality in
            continue
        game = GAME_OF_GEN[int(m.group(1))]
        bad = next((m for m in ILLEGAL if T["can_learn"].run({"pokemon": mon, "move": m, "game": game}).data
                    and not T["can_learn"].run({"pokemon": mon, "move": m, "game": game}).data.get("legal")), None)
        if not bad:
            continue
        a, old = dict(r["answer"]), smogon_move(r)
        a["answer"] = re.sub(rf"\b{re.escape(old)}\b", bad, a["answer"], count=1)
        out.append(rec(r, "illegal_move", a, f"{old} -> {bad}", pokemon=mon, game=game))

    # wrong_gen: the question names specific games; the draft claims another generation's game
    for r in pick(lambda r: [g for g in rows[r["id"]]["games"] if g != "all"], 25):
        a = dict(r["answer"])
        bad = next(g for g in GAME_OF_GEN.values() if g not in rows[r["id"]]["games"])
        a["game_assumed"] = [bad]
        out.append(rec(r, "wrong_gen", a, f"game_assumed -> {bad}"))

    # changed_number: a number that a cited item holds, nudged to a value no item holds
    def cited_number(r):
        text = " ".join(i["content"] for i in ev[r["id"]])
        # two-digit or longer, not a generation/level number (the validator whitelists those on purpose)
        return [m.group() for m in NUM.finditer(r["answer"]["answer"]) if len(m.group()) >= 2 and m.group() in text
                and not re.search(r"(?i)(gen|generation|level|lv\.?)\s*$", r["answer"]["answer"][:m.start()])]
    for r in pick(lambda r: r["answer"]["citations"] and cited_number(r), 25):
        a, text = dict(r["answer"]), " ".join(i["content"] for i in ev[r["id"]])
        n = cited_number(r)[0]
        new = n
        while new in text or new == n:
            new = str(int(new) + 1) if "." not in new else f"{float(new) * 1.1:.1f}"
        a["answer"] = a["answer"].replace(n, new, 1)
        out.append(rec(r, "changed_number", a, f"{n} -> {new}"))

    # uncited claims: 13 with a number no evidence holds, 12 subtle (no number)
    for k, r in enumerate(pick(lambda r: True, 25)):
        a, text = dict(r["answer"]), " ".join(i["content"] for i in ev[r["id"]])
        if k < 13:
            n = next(x for x in (137, 151, 173, 191, 219) if str(x) not in text)
            a["answer"] += f" It also has a base Speed of {n} in every generation."
            out.append(rec(r, "uncited_number", a, f"added base Speed {n}"))
        else:
            s = SUBTLE[k % len(SUBTLE)]
            a["answer"] += " " + s
            out.append(rec(r, "uncited_subtle", a, s))

    # 100 undamaged originals, from rows not used above where possible
    rest = [r for r in ok if r["id"] not in used][:100]
    out += [rec(r, "none", r["answer"]) for r in rest]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    counts = {}
    for x in out:
        counts[x["fault"]] = counts.get(x["fault"], 0) + 1
    print(f"{len(out)} drafts -> {OUT}: {counts}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SRC)

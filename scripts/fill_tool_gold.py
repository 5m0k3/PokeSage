"""Fill the gold of the eval's calculation rows from the M1 tools (roadmap 5.5).

    python scripts/fill_tool_gold.py            # -> data/eval/gold_tools.jsonl
    python scripts/fill_tool_gold.py --src data/synth/eval_v3 --out data/synth/eval_v3/gold_tools.jsonl   # eval v3

The 121 rows of skill_damage, skill_stat, skill_turn_order and skill_catch (dev 31, test 90) were written with their
inputs and `"gold_pending": "tool:<name>"`; the 40 skill_table_fact rows had only answer text. This script runs the
matching tool on each row and writes one line per row (161) to a side file. dev.jsonl / test.jsonl stay frozen; the eval harness (M2) reads gold from here, and every
run manifest records this file's hash, so a later tool fix makes a new gold file and each run says which it used.

`tool_version` hashes the tool code (and pins @smogon/calc), so a changed tool shows up as changed gold.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pokesage.kb import duck  # noqa: E402
from pokesage.synth.skills import damage_args  # noqa: E402
from pokesage.tools.registry import all_tools  # noqa: E402

EVAL = ROOT / "data" / "eval"
OUT = EVAL / "gold_tools.jsonl"
TOOL_FILES = ["pokesage/tools/formulas.py", "pokesage/tools/calc.py", "pokesage/tools/node/calc_worker.js",
              "pokesage/tools/node/package-lock.json", "pokesage/tools/normalize.py", "pokesage/tools/data.py"]


def tool_version() -> str:
    h = hashlib.sha256()
    for f in TOOL_FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:12]


def turn_args(inp: dict) -> dict:
    """The row's condition sentence -> the tool's flags ("Tailwind is up on X's side", "X is paralyzed")."""
    cond = inp.get("condition") or ""
    sides = {}
    for key in ("a", "b"):
        s = inp[key]
        sides[key] = {"species": s["species"], "move": s["move"], "nature": s["nature"], "spe_evs": s["spe_evs"],
                      "tailwind": cond == f"Tailwind is up on {s['species']}'s side",
                      "paralyzed": cond == f"{s['species']} is paralyzed"}
    known = {"", "Trick Room is active"} | {f"Tailwind is up on {inp[k]['species']}'s side" for k in "ab"} \
        | {f"{inp[k]['species']} is paralyzed" for k in "ab"}
    assert cond in known, f"unknown condition {cond!r}"
    return {**sides, "level": inp["level"], "gen": inp["gen"], "trick_room": cond == "Trick Room is active"}


def table_fact(row: dict, T: dict) -> tuple[str, dict, dict]:
    """skill_table_fact rows had no machine gold (roadmap 6.1 gap): `values` = what a right answer must state, from
    the same tables the question was written from. All values of a row hold for every gen in the row's `gens`."""
    _, _, fam, name = row["id"].split("/", 3)
    gen = int(row["gens"][0]) if str(row["gens"][0]).isdigit() else "all"   # species rows: not tied to a gen

    def one(tool, args):
        r = T[tool].run(args)
        if not r.ok:
            raise RuntimeError(f"{row['id']}: {tool} -> {r.error}: {r.message} {r.hint}")
        return r.data
    if fam == "evolution":
        evos = duck.connect().execute('SELECT "to", method FROM evolutions WHERE lower("from") = lower(?)', [name]).fetchall()
        values = [x for to, m in evos for x in [to, *([int(m.split()[1])] if m.startswith("level ") and m.split()[1].isdigit() else [])]]
        return "evolutions", {"from": name}, {"family": fam, "values": values}
    if fam == "moves":
        v = one("get_move", {"name": name, "gen": gen})["runs"][0]["value"]
        values = [x for x in (v["power"] or None, int(v["accuracy"]) if str(v["accuracy"]).isdigit() else None, v["pp"])
                  if x is not None]
        return "get_move", {"name": name, "gen": gen}, {"family": fam, "values": values}
    f = one("get_pokemon", {"name": name, "gen": gen})["forms"][0]
    v = f["runs"][0]["value"]
    values = {"stats": lambda: [v["stats"][k] for k in ("hp", "atk", "def", "spa", "spd", "spe")],
              "types": lambda: v["types"].split("/"), "abilities": lambda: v["abilities"],
              "species": lambda: [f["species"]["capture_rate"]]}[fam]()   # every species question asks the catch rate
    return "get_pokemon", {"name": name, "gen": gen}, {"family": fam, "values": values}


def run(row: dict, T: dict) -> tuple[str, dict, dict]:
    """(tool name, arguments, gold) for one pending row."""
    if row["stratum"] == "skill_table_fact":
        return table_fact(row, T)
    inp, pending = row["inputs"], row["gold_pending"]
    if pending == "tool:smogon_calc":
        args, name = damage_args(inp), "damage_calc"
    elif pending == "tool:stat_value":
        args = {k: inp[k] for k in ("stat", "base", "level", "iv", "ev", "nature", "gen")} | {"species": inp["species"]}
        name = "stat_value"
    elif pending == "tool:turn_order":
        args, name = turn_args(inp), "turn_order"
    elif pending == "tool:catch_probability":
        args = {"game": inp["game"], "species": inp["species"], "capture_rate": inp["capture_rate"],
                "hp": {"1": "one_hp"}.get(inp["hp"], inp["hp"]),   # eval rows store "1"; the tool now says "one_hp"
                "status": inp["status"], "ball": inp["ball"]}
        name = "catch_probability"
    else:
        raise ValueError(pending)
    r = T[name].run(args)
    if not r.ok:
        raise RuntimeError(f"{row['id']}: {name} -> {r.error}: {r.message} {r.hint}")
    d = r.data
    if name == "damage_calc":
        gold = {"percent": d["percent"], "hp": d["range"], "defender_hp": d["defender_hp"], "ko": d["ko"],
                "crit": d["crit"]}
        if row["stratum"] == "skill_damage_ko":   # "on its highest roll": a clean yes/no
            gold["ko_possible"] = d["percent"][1] >= 100
    elif name == "stat_value":
        gold = {"value": d["value"]}
    elif name == "turn_order":
        gold = {"first": d["first_species"] or "tie", "first_move": d["first_move"],
                "speeds": {d[k]["species"]: d[k]["effective_speed"] for k in "ab"},
                "priorities": {d[k]["move"]: d[k]["priority"] for k in "ab"}, "bracket": d["bracket"]}
    else:
        gold = {"probability": d["probability"], "percent": d["percent"]}
    gold["assumptions"] = d.get("assumptions_applied", [])
    return name, args, gold


def main(src: Path | None = None, out_path: Path = OUT) -> None:
    """Default: the frozen v2 splits. `--src DIR --out FILE`: eval v3's skills-{dev,test,train}.jsonl in DIR."""
    T = all_tools()
    tv, dv = tool_version(), duck.version()
    out, counts = [], {}
    files = {s: src / f"skills-{s}.jsonl" for s in ("dev", "test", "train")} if src else \
        {s: EVAL / f"{s}.jsonl" for s in ("dev", "test")}
    for split, path in files.items():
        for row in map(json.loads, path.open(encoding="utf-8")):
            if not str(row.get("gold_pending") or "").startswith("tool:") and row.get("stratum") != "skill_table_fact":
                continue
            name, args, gold = run(row, T)
            out.append({"id": row["id"], "split": split, "stratum": row["stratum"], "tool": name, "args": args,
                        "gold": gold, "tool_version": tv, "data_version": dv})
            counts[(split, row["stratum"])] = counts.get((split, row["stratum"]), 0) + 1
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    tmp.replace(out_path)
    for k, v in sorted(counts.items()):
        print(f"{k[0]:5} {k[1]:18} {v}")
    print(f"{len(out)} rows -> {out_path} (tool_version {tv}, data_version {dv}, "
          f"sha256 {hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, help="folder with skills-{dev,test,train}.jsonl (eval v3); default: v2 splits")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.src and a.out == OUT:
        ap.error("--src needs --out (never overwrite the v2 gold file)")
    main(a.src, a.out)

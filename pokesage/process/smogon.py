"""Smogon (pkmn/smogon export) -> one strategy document per Pokémon per format, plus sets, usage and team tables.

The per-generation files (analyses/gen9.json, sets/gen9.json, champions.json) hold every format
for that generation, keyed Pokémon -> format -> data, so they are the input; the per-format files
(gen9ou.json) are the same data split up.

Each document puts a set's build (moves with "pick one of" options, item, nature, EVs, Tera
types) right above that set's write-up, so a reader or a retrieved chunk sees both together.
Analysis credits are left out. Usage stats are the latest month in the snapshot; tables have a
`month` column (from stats/state.json) so history can be added later without changing the schema.

Output: data/processed/smogon/analyses/<gen>/<format>/<pokemon>.md, teams/<format>.md, *.csv.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

from pokesage.kb.numbers import standardize_numbers

from .common import MERGED, audit, finish, fresh_dir, latest_snapshot, log, slug, write_csv, write_doc
from .htmlmd import to_markdown

TOP = 20  # entries kept per usage list; Smogon's long tail is mostly under 1% (decision D7)
STAT_LABEL = {"hp": "HP", "atk": "Atk", "def": "Def", "spa": "SpA", "spd": "SpD", "spe": "Spe"}


def alt(v) -> str:
    """Smogon writes "pick one of these" as a list: ["Life Orb", "Expert Belt"] -> "Life Orb / Expert Belt"."""
    return " / ".join(map(str, v)) if isinstance(v, list) else str(v)


def spread(v) -> str:
    evs = v if isinstance(v, list) else [v]
    return " or ".join(" / ".join(f"{n} {STAT_LABEL.get(k, k)}" for k, n in e.items()) for e in evs if e)


def build_lines(st: dict) -> list[str]:
    moves = st.get("moves", [])
    lines = [f"- **Moves:** " + " · ".join(alt(m) for m in moves)] if moves else []
    for key, label in (("ability", "Ability"), ("item", "Item"), ("nature", "Nature"), ("teratypes", "Tera type")):
        if st.get(key):
            lines.append(f"- **{label}:** {alt(st[key])}")
    if st.get("evs"):
        lines.append(f"- **EVs:** {spread(st['evs'])}")
    if st.get("ivs"):
        lines.append(f"- **IVs:** {spread(st['ivs'])}")
    if st.get("level"):
        lines.append(f"- **Level:** {st['level']}")
    return lines


# Site navigation (R6): "For more information on viability rankings, check out the full rankings here."
SITE_NAV = re.compile(r"(?im)^\W*for more information\b.*\b(?:here|page|check out|visit|vist)\b.*$\n?")


def md(html: str, base: int) -> str:
    return SITE_NAV.sub("", standardize_numbers(to_markdown(html, base_heading=base)))


def format_label(gen: str, fmt: str, names: dict[str, str]) -> str:
    g = "Champions" if gen == "champions" else f"Gen {gen[3:]}"
    return f"{g} {names.get(fmt, fmt.upper())}"


def build(out: Path, raw: Path, docs: Path) -> dict:
    names: dict[str, str] = json.loads((raw / "formats" / "index.json").read_text())
    stats: Counter = Counter()
    gens = [f"gen{g}" for g in range(1, 10)] + ["champions"]
    set_rows: list[list] = []
    used: set[Path] = set()
    for gen in gens:
        analyses = json.loads((raw / "analyses" / f"{gen}.json").read_text()) if (raw / "analyses" / f"{gen}.json").exists() else {}
        sets = json.loads((raw / "sets" / f"{gen}.json").read_text()) if (raw / "sets" / f"{gen}.json").exists() else {}
        for mon in sorted(set(analyses) | set(sets)):
            fmts = set(analyses.get(mon, {})) | set(sets.get(mon, {}))
            for fmt in sorted(fmts):
                a = analyses.get(mon, {}).get(fmt, {})
                s = sets.get(mon, {}).get(fmt, {})
                label = format_label(gen, fmt, names)
                body = [f"# {mon}: {label} (Smogon)", ""]
                if a.get("overview"):
                    body += ["## Overview", "", md(a["overview"], 3), ""]
                set_names = list(dict.fromkeys(list(a.get("sets", {})) + list(s)))
                if set_names:
                    body += ["## Sets", ""]
                for name in set_names:
                    body += [f"### {name}", ""]
                    if name in s:
                        body += build_lines(s[name]) + [""]
                        st = s[name]
                        set_rows.append([gen, fmt, label, mon, name, " · ".join(alt(m) for m in st.get("moves", [])),
                                         alt(st.get("ability", "")), alt(st.get("item", "")), alt(st.get("nature", "")),
                                         spread(st.get("evs", {})), spread(st.get("ivs", {})), alt(st.get("teratypes", ""))])
                    desc = a.get("sets", {}).get(name, {}).get("description", "")
                    if desc:
                        body += [md(desc, 4), ""]
                if a.get("comments"):
                    body += [md(a["comments"], 0), ""]  # its <h3>s ("Other Options", "Checks and Counters") become ##
                text = "\n".join(body)
                if len(text) < 80:
                    continue
                path = docs / "analyses" / gen / fmt / f"{slug(mon)}.md"
                if path in used:
                    path = path.with_name(f"{slug(mon)}-{len(used)}.md")
                used.add(path)
                stats["tokens"] += write_doc(path, {"source": "smogon", "pokemon": mon, "format": f"{gen}{fmt}" if gen != "champions" else f"champions{fmt}",
                                                    "format_name": label, "outdated": bool(a.get("outdated")) or None,
                                                    "has_analysis": bool(a.get("overview") or a.get("sets")),
                                                    "snapshot": raw.name}, text)
                stats["docs"] += 1
                stats["docs_with_analysis"] += bool(a.get("overview") or any(x.get("description") for x in a.get("sets", {}).values()))
    stats["sets"] = write_csv(out / "sets.csv", ["gen", "format", "format_name", "pokemon", "set", "moves", "ability", "item",
                                                 "nature", "evs", "ivs", "tera_types"], set_rows)
    return dict(stats)


def usage(out: Path, raw: Path) -> dict:
    """stats/<format>.json -> usage.csv (one row per Pokémon) and usage_details.csv (top items, moves, teammates, ...)."""
    state = raw / "stats" / "state.json"
    month = json.loads(state.read_text()).get("last", raw.name) if state.exists() else raw.name  # e.g. "2026-09"
    names: dict[str, str] = json.loads((raw / "formats" / "index.json").read_text())
    main_rows, detail_rows, meta_rows = [], [], []
    for f in sorted((raw / "stats").glob("*.json")):
        if f.stem in ("index", "state"):
            continue
        fmt = f.stem
        g = re.match(r"gen(\d)", fmt)
        label = f"Gen {g.group(1)} {names.get(fmt[4:], fmt[4:].upper())}" if g else names.get(fmt, fmt)
        data = json.loads(f.read_text())
        ranked = sorted(data["pokemon"].items(), key=lambda kv: -kv[1]["usage"]["weighted"])
        for rank, (mon, p) in enumerate(ranked, 1):
            u = p["usage"]
            main_rows.append([fmt, label, month, data.get("battles", ""), rank, mon, round(u["weighted"] * 100, 2),
                              round(u["raw"] * 100, 2), p.get("count", "")])
            for kind in ("abilities", "items", "moves", "teraTypes", "spreads", "teammates"):
                for value, share in list((p.get(kind) or {}).items())[:TOP]:
                    detail_rows.append([fmt, mon, kind, value, round(share * 100, 2), "", ""])
            # counters: [score, share of meetings where the counter KOs it, share where it forces a switch]
            for value, (score, ko, switch) in list((p.get("counters") or {}).items())[:TOP]:
                detail_rows.append([fmt, mon, "counters", value, round(score, 1), round(ko * 100, 1), round(switch * 100, 1)])
        for tag, share in (data.get("metagame", {}).get("tags") or {}).items():
            meta_rows.append([fmt, label, month, tag, round(share * 100, 2)])
    return {"usage": write_csv(out / "usage.csv", ["format", "format_name", "month", "battles", "rank", "pokemon",
                                                   "usage_weighted_pct", "usage_raw_pct", "count"], main_rows),
            "usage_details": write_csv(out / "usage_details.csv", ["format", "pokemon", "kind", "value", "share_pct_or_score",
                                                                   "ko_pct", "switch_pct"], detail_rows),
            "metagame": write_csv(out / "metagame_styles.csv", ["format", "format_name", "month", "style", "share_pct"], meta_rows)}


def teams(docs: Path, raw: Path) -> dict:
    """teams/<format>.json -> Showdown's import text, the format players paste, one document per format."""
    n = 0
    for f in sorted((raw / "teams").glob("*.json")):
        if f.stem == "index":  # a size index, not teams
            continue
        blocks = []
        for team in json.loads(f.read_text()):
            lines = [f"## {team.get('name', 'Team')}" + (f" (by {team['author']})" if team.get("author") else ""), ""]
            for m in team.get("data", []):
                lines.append(f"{m['species']}" + (f" @ {m['item']}" if m.get("item") else ""))
                if m.get("ability"):
                    lines.append(f"Ability: {m['ability']}")
                if m.get("teraType"):
                    lines.append(f"Tera Type: {m['teraType']}")
                if m.get("evs"):
                    lines.append("EVs: " + " / ".join(f"{v} {STAT_LABEL.get(k, k)}" for k, v in m["evs"].items()))
                if m.get("nature"):
                    lines.append(f"{m['nature']} Nature")
                if m.get("ivs"):
                    lines.append("IVs: " + " / ".join(f"{v} {STAT_LABEL.get(k, k)}" for k, v in m["ivs"].items()))
                lines += [f"- {mv}" for mv in m.get("moves", [])] + [""]
            blocks.append("\n".join(lines))
            n += 1
        write_doc(docs / "teams" / f"{f.stem}.md", {"source": "smogon", "format": f.stem, "snapshot": raw.name},
                  f"# Sample teams: {f.stem}\n\n" + "\n".join(blocks))
    return {"teams": n}


def main() -> dict:
    raw = latest_snapshot("smogon")
    out = fresh_dir("smogon")  # the tables; the structured merge reads them from here
    docs = MERGED / "unstructured" / "strategy" / "smogon"  # analyses and teams go straight into the merged corpus
    for sub in ("analyses", "teams"):
        shutil.rmtree(docs / sub, ignore_errors=True)
    stats = {**build(out, raw, docs), **usage(out, raw), **teams(docs, raw)}
    stats["audit"] = audit(docs / "analyses")
    log.info("smogon: %s", {k: v for k, v in stats.items() if k != "audit"})
    finish(out, "smogon", raw, stats)
    return stats

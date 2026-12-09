"""The structured store (roadmap 5.1): the merged CSV tables loaded into one DuckDB file, which the M1 tools query.

    python -m pokesage.kb.duck build        # data/merged/structured/*.csv -> data/kb/pokesage.duckdb (~1 min)

Why DuckDB: the tables are 1.5M+ rows (learnsets, encounters); a CSV re-read per tool call would take seconds, a DuckDB
query takes milliseconds. It runs inside the Python process (no server), like LanceDB for the index.

`data_version` is the first 12 hex chars of the SHA-256 of `data/merged/structured/manifest.json`, written into a `meta`
table. Every tool result carries it, so an answer can be traced to the exact data it came from; rebuilding the merged
tables changes it.
"""

from __future__ import annotations

import argparse
import hashlib
import time
import threading
from functools import cache
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
STRUCTURED = ROOT / "data" / "merged" / "structured"


def _db_path() -> Path:
    from pokesage import settings
    return ROOT / settings.load("tools").duckdb_path


DB = _db_path()

# table name -> CSV under data/merged/structured. Only what the tools read; usage_details (1.5M rows) is left out
# until a tool needs teammates/counters.
TABLES = {
    "pokemon": "pokemon/pokemon_by_gen.csv",
    "species": "pokemon/species.csv",
    "evolutions": "pokemon/evolutions.csv",
    "learnsets": "pokemon/learnsets.csv",
    "learnsets_by_game": "pokemon/learnsets_by_game.csv",
    "encounters": "pokemon/encounters.csv",
    "moves": "battle/moves_by_gen.csv",
    "moves_by_game": "battle/moves_by_game.csv",
    "abilities": "battle/abilities_by_gen.csv",
    "type_chart": "battle/type_chart_by_gen.csv",
    "natures": "battle/natures.csv",
    "entities": "entities.csv",
    "aliases": "aliases.csv",
    "usage": "competitive/usage.csv",
    "sets": "competitive/sets.csv",
}


def data_version(structured: Path = STRUCTURED) -> str:
    return hashlib.sha256((structured / "manifest.json").read_bytes()).hexdigest()[:12]


def build(db: Path = DB, structured: Path = STRUCTURED) -> dict[str, int]:
    """(Re)build the database from the CSVs. Written to a temp file and renamed, so a failed build never leaves a
    half-filled database behind for the tools to read."""
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    counts = {}
    with duckdb.connect(str(tmp)) as con:
        for name, rel in TABLES.items():
            # all_varchar=false lets DuckDB type the columns (gen as int); sample the whole file so a late odd value
            # can't break the type guess
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_csv(?, header=true, sample_size=-1)",
                        [str(structured / rel)])
            counts[name] = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        con.execute("CREATE TABLE meta AS SELECT ? AS data_version, now() AS built_at", [data_version(structured)])
    tmp.replace(db)
    return counts


@cache
def _base(db: Path = DB) -> duckdb.DuckDBPyConnection:
    """One read-only connection per process. Raises if the database was never built."""
    if not db.exists():
        raise FileNotFoundError(f"{db} missing: run `python -m pokesage.kb.duck build`")
    return duckdb.connect(str(db), read_only=True)


_local = threading.local()


def connect(db: Path = DB) -> duckdb.DuckDBPyConnection:
    """This thread's cursor on the shared connection. A DuckDB connection is not safe to use from several threads at
    once (`eval run --workers 8`: 26 of 40 parallel calls failed with "connection is busy" or half-read rows), and a
    cursor is DuckDB's per-thread handle."""
    cursors = _local.__dict__.setdefault("cursors", {})
    if db not in cursors:
        cursors[db] = _base(db).cursor()
    return cursors[db]


def version(con: duckdb.DuckDBPyConnection | None = None) -> str:
    return (con or connect()).execute("SELECT data_version FROM meta").fetchone()[0]


def gen_runs(pairs: list[tuple[int, object]]) -> list[dict]:
    """[(gen, value)] -> runs of consecutive-in-the-list gens with an equal value, in gen order:
    Igglybuff's types -> [{"gens": [2, 3, 4, 5], "value": "Normal"}, {"gens": [6, 7, 8, 9], "value": "Normal/Fairy"}].
    A gap (absent in a gen) does not split a run, matching the eval gold (synth/skills.py `merged`)."""
    out: list[dict] = []
    for g, v in sorted(pairs, key=lambda p: p[0]):
        if out and out[-1]["value"] == v:
            out[-1]["gens"].append(g)
        else:
            out.append({"gens": [g], "value": v})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args()
    t0 = time.time()
    counts = build()
    for k, v in counts.items():
        print(f"{k:20} {v:>9,}")
    print(f"built {DB} (data_version {data_version()}) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

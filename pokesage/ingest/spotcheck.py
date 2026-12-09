"""Print N random records from a raw snapshot so a human can eyeball them.

    python -m pokesage.ingest.spotcheck fandom            # 20 random wiki pages
    python -m pokesage.ingest.spotcheck pokeapi -n 5 --seed 1

The plan asks for "20 random items per source, checked by hand". Automated
checks catch crashes; only eyes catch "every page is a disambiguation stub"
or "the Gen 1 file actually holds Gen 9 numbers". A fixed --seed makes the
sample reproducible, so a write-up can say which items were checked.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from .common import RAW_DIR


def latest_snapshot(source: str) -> Path:
    snaps = sorted(p for p in (RAW_DIR / source).iterdir() if (p / "manifest.json").exists())
    if not snaps:
        raise SystemExit(f"no complete snapshot for {source} under {RAW_DIR / source}")
    return snaps[-1]


def sample(snap: Path, n: int, rng: random.Random) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    pages = snap / "pages.jsonl"
    if pages.exists():  # wiki: one page = one item; show the first 600 chars of wikitext
        lines = pages.read_text(encoding="utf-8").splitlines()
        for line in rng.sample(lines, min(n, len(lines))):
            r = json.loads(line)
            out.append((f"{r['title']}  groups={r['groups']} games={r['games']}  {r['url']}", r["wikitext"][:600]))
        return out
    files = [p for p in snap.rglob("*") if p.suffix in (".csv", ".json") and p.name not in ("manifest.json", "summary.json")]
    for _ in range(n):  # structured: random file, then a random row/key inside it
        f = rng.choice(files)
        if f.suffix == ".csv":
            with open(f, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                out.append((str(f.relative_to(snap)), json.dumps(rng.choice(rows), ensure_ascii=False)))
        else:
            obj = json.loads(f.read_text(encoding="utf-8"))
            item = rng.choice(obj) if isinstance(obj, list) else obj[rng.choice(list(obj))] if obj else None
            out.append((str(f.relative_to(snap)), json.dumps(item, ensure_ascii=False)[:600]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    snap = latest_snapshot(args.source)
    print(f"# {args.source} @ {snap.name}\n")
    for i, (where, body) in enumerate(sample(snap, args.n, random.Random(args.seed)), 1):
        print(f"--- [{i}] {where}\n{body}\n")


if __name__ == "__main__":
    main()

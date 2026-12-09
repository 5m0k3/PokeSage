"""Smogon strategy data (pkmn/smogon repo) -> data/raw/smogon/<snapshot>/<kind>/*.json

What each kind contains (one JSON file per generation or per format):
  analyses/  written strategy analyses per Pokémon: overview, sets, checks & counters
             gen9.json = all gen-9 formats; gen9ou.json = just OU
  sets/      recommended movesets (moves, item, ability, EVs, nature)
  stats/     usage stats for the latest month (how often each Pokémon / move / item
             / teammate is used on the ladder). Public domain.
  teams/     sample teams
  formats/   format metadata

This is the same data data.pkmn.cc serves; taking it from git gets us a
commit SHA as the version, plus every file in one go.
"""

from __future__ import annotations

import re
import shutil
from collections import Counter

from .common import is_complete, log, snapshot_dir, write_manifest
from .config import GitSourceConfig
from .git_source import sparse_checkout

SOURCE = "smogon"
GEN_RE = re.compile(r"^gen(\d)")  # "gen9ou.json" -> 9 ; formats/ files have no gen prefix


def run(cfg: GitSourceConfig, snapshot: str, force: bool = False) -> None:
    out = snapshot_dir(SOURCE, snapshot)
    if is_complete(out) and not force:
        log.info("%s: snapshot %s already complete, skipping", SOURCE, snapshot)
        return

    work, commit = sparse_checkout(cfg.repo, cfg.ref, [f"data/{k}" for k in cfg.kinds])
    counts: Counter[str] = Counter()
    try:
        if out.exists():
            shutil.rmtree(out)
        for kind in cfg.kinds:
            (out / kind).mkdir(parents=True)
            for f in sorted((work / "data" / kind).glob("*.json")):
                m = GEN_RE.match(f.name)
                if m and int(m.group(1)) not in cfg.gens:
                    continue  # generation filter from the config
                shutil.copy2(f, out / kind / f.name)
                counts[kind] += 1
        commit_date = (work / ".commit_date").read_text()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log.info("%s: copied %s", SOURCE, dict(counts))

    write_manifest(
        out,
        source=SOURCE,
        snapshot=snapshot,
        licence=cfg.licence,
        upstream={"repo": cfg.repo, "ref": cfg.ref, "commit": commit, "commit_date": commit_date},
        config=cfg.model_dump(),
        stats={"files_per_kind": dict(counts)},
    )

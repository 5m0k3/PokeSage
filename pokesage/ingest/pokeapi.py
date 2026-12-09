"""PokeAPI CSVs -> data/raw/pokeapi/<snapshot>/csv/*.csv

These ~180 CSVs are a normalised relational database dump (think: one table
per concept, joined by integer ids: pokemon.csv, pokemon_stats.csv,
pokemon_moves.csv, encounters.csv, ...). Phase 2 loads them into DuckDB.
We copy them byte-for-byte; no cleaning happens in Phase 1 ("raw" means raw).
"""

from __future__ import annotations

import shutil

from .common import is_complete, log, snapshot_dir, write_manifest
from .config import GitSourceConfig
from .git_source import sparse_checkout

SOURCE = "pokeapi"


def run(cfg: GitSourceConfig, snapshot: str, force: bool = False) -> None:
    out = snapshot_dir(SOURCE, snapshot)
    if is_complete(out) and not force:
        log.info("%s: snapshot %s already complete, skipping (use --force to redo)", SOURCE, snapshot)
        return

    work, commit = sparse_checkout(cfg.repo, cfg.ref, cfg.paths)
    try:
        if out.exists():
            shutil.rmtree(out)  # a half-finished snapshot is thrown away and redone
        dest = out / "csv"
        dest.mkdir(parents=True)
        n = 0
        for path in cfg.paths:
            for f in sorted((work / path).glob("*.csv")):
                shutil.copy2(f, dest / f.name)
                n += 1
        log.info("%s: copied %d CSV files", SOURCE, n)
        commit_date = (work / ".commit_date").read_text()
    finally:
        shutil.rmtree(work, ignore_errors=True)

    write_manifest(
        out,
        source=SOURCE,
        snapshot=snapshot,
        licence=cfg.licence,
        upstream={"repo": cfg.repo, "ref": cfg.ref, "commit": commit, "commit_date": commit_date},
        config=cfg.model_dump(),
        stats={"csv_files": n},
    )

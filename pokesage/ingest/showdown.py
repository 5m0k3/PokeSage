"""Showdown data (@pkmn/dex) -> data/raw/showdown/<snapshot>/gen<N>/*.json

Python just orchestrates: make sure the pinned npm packages are installed,
run the Node exporter, record the exact package versions in the manifest.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .common import is_complete, log, snapshot_dir, write_manifest
from .config import ShowdownConfig

SOURCE = "showdown"
NODE_DIR = Path(__file__).parent / "node"


def _installed_versions() -> dict[str, str]:
    # package-lock.json is npm's record of exactly which versions got installed;
    # that's the "upstream version" for this source.
    lock = json.loads((NODE_DIR / "package-lock.json").read_text())
    pkgs = lock.get("packages", {})
    return {name.removeprefix("node_modules/"): meta["version"] for name, meta in pkgs.items() if name.startswith("node_modules/@pkmn/")}


def run(cfg: ShowdownConfig, snapshot: str, force: bool = False) -> None:
    out = snapshot_dir(SOURCE, snapshot)
    if is_complete(out) and not force:
        log.info("%s: snapshot %s already complete, skipping", SOURCE, snapshot)
        return
    if not shutil.which("node"):
        raise RuntimeError("Node.js is required for the showdown source (brew install node)")

    if not (NODE_DIR / "node_modules").exists():
        # `npm ci` installs exactly what package-lock.json says: reproducible,
        # unlike `npm install`, which may pick newer versions.
        subprocess.run(["npm", "ci", "--silent"], cwd=NODE_DIR, check=True)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    subprocess.run(
        ["node", "export_showdown.mjs", str(out), *map(str, cfg.gens)],
        cwd=NODE_DIR,
        check=True,
    )
    summary = json.loads((out / "summary.json").read_text())
    node_version = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()

    write_manifest(
        out,
        source=SOURCE,
        snapshot=snapshot,
        licence=cfg.licence,
        upstream={"npm_packages": _installed_versions(), "node": node_version},
        config=cfg.model_dump(),
        stats=summary,
    )

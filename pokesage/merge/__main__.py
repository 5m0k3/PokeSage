"""python -m pokesage.merge [structured] [unstructured]  (default: both)"""

from __future__ import annotations

import argparse
import json

from pokesage.ingest.common import setup_logging, write_manifest

from . import metadata, readme, structured, unstructured

# Unstructured first: its review step (merge/review.py) writes structured/reference/, which the structured
# part keeps and its manifest then lists. The metadata pass runs last, on both: it reads the structured tables
# to tag the dossiers, and rewrites document front matter, so READMEs and manifests are written after it.
PARTS = {"unstructured": unstructured, "structured": structured}


def _old_stats(mod) -> dict:
    m = mod.OUT / "manifest.json"
    return json.loads(m.read_text(encoding="utf-8")).get("stats", {}) if m.exists() else {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokesage.merge", description=__doc__)
    ap.add_argument("parts", nargs="*", help="unstructured, structured (default: both)")
    args = ap.parse_args(argv)
    if bad := set(args.parts) - set(PARTS):
        ap.error(f"unknown parts {sorted(bad)}")
    setup_logging()
    stats = {name: _old_stats(mod) for name, mod in PARTS.items()}  # a part not rebuilt keeps its last numbers
    for name in args.parts or list(PARTS):
        stats[name] = PARTS[name].build()
    meta = metadata.build()
    tags = ("use:", "use_by_folder:", "rag_as:", "unknown_", "all_", "dlc:")  # the pass recounts these
    stats["unstructured"] = {k: v for k, v in stats["unstructured"].items() if not k.startswith(tags)}
    stats["unstructured"].update({k: v for k, v in meta.items() if k != "catalog"})
    stats["structured"]["catalog"] = meta["catalog"]
    for name, mod in PARTS.items():
        readme.write(name, stats[name])  # before the manifest, so the manifest lists it
        write_manifest(mod.OUT, source=f"merged/{name}", snapshot="", licence="see each source's manifest",
                       upstream={"inputs": "data/processed/* and the dossiers/Smogon folders inside data/merged"},
                       config={}, stats={k: v for k, v in stats[name].items() if k != "catalog"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

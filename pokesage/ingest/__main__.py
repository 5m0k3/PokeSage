"""Command line entry point:  python -m pokesage.ingest [sources...] [options]

Examples
    python -m pokesage.ingest                      # every enabled source
    python -m pokesage.ingest pokeapi smogon       # just these two
    python -m pokesage.ingest fandom --snapshot 2026-10-20   # resume a snapshot
    python -m pokesage.ingest --force pokeapi      # redo a completed snapshot

`python -m package` runs package/__main__.py; this is the standard way to
give a Python package a CLI without installing a separate script.

Each source runs independently: if one fails (say, a wiki is down), the
others still finish, and the summary at the end says what failed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from . import mediawiki, pokeapi, serebii, showdown, smogon
from .common import PROJECT_ROOT, BlockedError, setup_logging, today
from .config import load_config

log = logging.getLogger("pokesage.ingest")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokesage.ingest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", help="sources to run (default: all enabled)")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ingest.yaml"))
    ap.add_argument("--snapshot", help="snapshot name, default: config value or today's date")
    ap.add_argument("--max-priority", choices=["P0", "P1", "P2", "P3"])
    ap.add_argument("--force", action="store_true", help="redo snapshots that are already complete")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.verbose)

    cfg = load_config(args.config)
    snapshot = args.snapshot or cfg.snapshot or today()
    max_prio = args.max_priority or cfg.max_priority
    src = cfg.sources

    # name -> (enabled?, zero-arg function that runs it). Lambdas defer the work
    # until we decide to run it.
    jobs = {
        "pokeapi": (src.pokeapi.enabled, lambda: pokeapi.run(src.pokeapi, snapshot, args.force)),
        "showdown": (src.showdown.enabled, lambda: showdown.run(src.showdown, snapshot, args.force)),
        "smogon": (src.smogon.enabled, lambda: smogon.run(src.smogon, snapshot, args.force)),
        "serebii": (src.serebii.enabled, lambda: serebii.SerebiiIngest(src.serebii, snapshot, max_prio).run(args.force)),
    }
    for name, wcfg in src.wikis.items():
        # `name=name, wcfg=wcfg` binds the loop variables now; without it every
        # lambda would see the *last* wiki (a classic Python closure gotcha).
        jobs[name] = (wcfg.enabled, lambda name=name, wcfg=wcfg:
                      mediawiki.MediaWikiIngest(name, wcfg, snapshot, max_prio).run(args.force))

    unknown = set(args.sources) - set(jobs)
    if unknown:
        ap.error(f"unknown sources {sorted(unknown)}; choose from {sorted(jobs)}")
    # Named explicitly on the command line = run it even if disabled in config.
    selected = args.sources or [n for n, (enabled, _) in jobs.items() if enabled]

    log.info("snapshot=%s  max_priority=%s  sources=%s", snapshot, max_prio, selected)
    results: dict[str, str] = {}
    for name in selected:
        t0 = time.time()
        try:
            jobs[name][1]()
            results[name] = f"ok ({time.time() - t0:.0f}s)"
        except BlockedError as e:
            results[name] = f"BLOCKED: {e}"
            log.error("%s blocked: %s", name, e)
        except Exception as e:  # keep going; report at the end
            results[name] = f"FAILED: {type(e).__name__}: {e}"
            log.exception("%s failed", name)

    print("\n=== ingest summary ===")
    for name, status in results.items():
        print(f"  {name:14s} {status}")
    return 0 if all(s.startswith("ok") for s in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

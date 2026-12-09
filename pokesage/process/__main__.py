"""python -m pokesage.process [source ...]: run the processors (default: all, in dependency order)."""

from __future__ import annotations

import argparse
import importlib
import time

from pokesage.ingest.common import log, setup_logging

# Order matters only for convenience: later steps read nothing from earlier ones except
# pokeapi (Pokémon numbers -> names) which every module loads from raw itself.
SOURCES = ["pokeapi", "showdown", "smogon", "bulbapedia", "strategywiki", "serebii", "fandom"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokesage.process", description=__doc__)
    ap.add_argument("sources", nargs="*", help=f"any of {', '.join(SOURCES)} (default: all)")
    args = ap.parse_args(argv)
    if bad := set(args.sources) - set(SOURCES):
        ap.error(f"unknown sources {sorted(bad)}")
    setup_logging()
    for src in args.sources or SOURCES:
        t = time.time()
        importlib.import_module(f"pokesage.process.{src}").main()
        log.info("process: %s done in %.0f s", src, time.time() - t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

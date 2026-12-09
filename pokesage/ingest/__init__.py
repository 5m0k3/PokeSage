"""Phase 1: download every source into versioned raw snapshots under data/raw/.

One module per source (pokeapi, showdown, smogon, mediawiki). Each is
idempotent (running twice changes nothing) and resumable (a killed run picks
up where it stopped). Run with: python -m pokesage.ingest
"""

"""Raw snapshots -> clean processed data, one module per source (mirrors pokesage/ingest/).

    python -m pokesage.process pokeapi showdown ...   # or no names for every source

Each source writes to data/processed/<source>/ with its own manifest.json. Nothing
is merged across sources here (that's the next step); the dossiers are the exception.
See docs/processing-plan.md.
"""

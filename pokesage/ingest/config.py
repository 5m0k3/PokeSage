"""Typed config for Phase 1 ingest, loaded from configs/ingest.yaml.

Why pydantic instead of just `yaml.safe_load()` and a dict?
  - A dict lets `cfg["sources"]["pokeapi"]["reff"]` fail far from the typo, or
    worse, `.get("reff", "master")` silently use a default. Pydantic validates
    the whole file up front and points at the bad line.
  - The models double as documentation: you can read this file to see every
    knob the ingest supports and its type.
  - `extra="forbid"` turns unknown keys into errors (catches typos).

Later phases (models, judges, caches) will use the same pattern; that's
principle #2 from the plan ("interfaces before implementations"), applied to config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

Priority = Literal["P0", "P1", "P2", "P3"]


class _Strict(BaseModel):
    # Reject keys the model doesn't declare, so typos in YAML fail fast.
    model_config = ConfigDict(extra="forbid")


class GitSourceConfig(_Strict):
    """A source we pull with `git` (PokeAPI, pkmn/smogon)."""

    enabled: bool = True
    repo: str
    ref: str = "main"  # branch name or full commit SHA
    paths: list[str] = []
    licence: str
    # Smogon-only filters (ignored by PokeAPI):
    kinds: list[str] = []
    gens: list[int] = []


class ShowdownConfig(_Strict):
    enabled: bool = True
    gens: list[int]
    licence: str


class WikiSeed(_Strict):
    """One way of finding pages on a wiki. See the comments in ingest.yaml."""

    kind: Literal["category", "prefix", "titles"]
    value: str | list[str]
    depth: int = 0  # only for kind=category: how many sub-category levels to follow
    namespaces: list[int] = [0]  # only for kind=category: 0 = articles, 10 = templates (e.g. move navboxes)
    group: str  # walkthrough / mechanics / location / item / species ...
    game: str | None = None
    gen: int | None = None
    priority: Priority = "P0"


class WikiConfig(_Strict):
    enabled: bool = True
    api_url: str
    page_url: str
    licence: str
    exclude_patterns: list[str] = []
    seeds: list[WikiSeed]


class SerebiiHub(_Strict):
    """One game's hub folder on Serebii, e.g. /platinum/, tagged like a wiki seed."""

    path: str
    game: str
    gen: int
    priority: Priority = "P1"


class SerebiiConfig(_Strict):
    enabled: bool = True
    base_url: str
    min_interval: float = 2.0  # small independent site: slower than the wikis
    skip_patterns: list[str] = []  # regexes on the page path; skips are logged
    hubs: list[SerebiiHub]


class Sources(_Strict):
    pokeapi: GitSourceConfig
    showdown: ShowdownConfig
    smogon: GitSourceConfig
    wikis: dict[str, WikiConfig]
    serebii: SerebiiConfig


class IngestConfig(_Strict):
    snapshot: str | None = None
    max_priority: Priority = "P1"
    sources: Sources


def load_config(path: str | Path) -> IngestConfig:
    with open(path, encoding="utf-8") as f:
        return IngestConfig.model_validate(yaml.safe_load(f))

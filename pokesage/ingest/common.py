"""Shared helpers for every ingest module: paths, manifests, polite HTTP.

The contract every source follows (from the plan, Phase 1):

    data/raw/<source>/<snapshot>/
        ...raw files exactly as downloaded (never edited by hand)...
        manifest.json      <- written LAST, so its presence means "complete"

`manifest.json` records counts, sha256 hashes, the upstream version (git
commit, npm version, wiki revision ids), the licence and the config used.
Phase 2 reads these files; it never reaches out to the internet itself.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import platform
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------------------------------------------------------------------
# Paths. Everything is relative to the repo root, so the project can be cloned
# anywhere. `parents[2]` = pokesage/ingest/common.py -> pokesage/ingest -> pokesage -> repo
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"  # scratch space: HTTP cache, temp git clones. Safe to delete.

USER_AGENT = "PokeSage/0.1 (personal research project; MediaWiki API client)"

log = logging.getLogger("pokesage.ingest")


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def today() -> str:
    return date.today().isoformat()


def snapshot_dir(source: str, snapshot: str) -> Path:
    return RAW_DIR / source / snapshot


def is_complete(path: Path) -> bool:
    """A snapshot is complete only once its manifest exists (it's written last)."""
    return (path / "manifest.json").exists()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    # Read in 1 MB chunks so a 100 MB file doesn't have to fit in memory.
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_records(path: Path) -> int | None:
    """Best-effort record count, so the manifest says '1025 species', not just '2 MB'."""
    try:
        if path.suffix == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                return max(sum(1 for _ in csv.reader(f)) - 1, 0)  # minus header row
        if path.suffix == ".jsonl":
            with open(path, encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())
        if path.suffix == ".json":
            with open(path, encoding="utf-8") as f:
                obj = json.load(f)
            return len(obj) if isinstance(obj, (list, dict)) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return None


def write_manifest(
    out_dir: Path,
    *,
    source: str,
    snapshot: str,
    licence: str,
    upstream: dict[str, Any],
    config: dict[str, Any],
    stats: dict[str, Any] | None = None,
) -> Path:
    files = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files.append(
                {
                    "path": str(p.relative_to(out_dir)),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                    "records": count_records(p),
                }
            )
    manifest = {
        "source": source,
        "snapshot": snapshot,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": licence,
        "upstream": upstream,  # what version of the source we got
        "config": config,  # the exact config block that produced this snapshot
        "stats": stats or {},
        "totals": {"files": len(files), "bytes": sum(f["bytes"] for f in files)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "files": files,
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("%s: wrote manifest (%d files, %.1f MB)", source, len(files), manifest["totals"]["bytes"] / 1e6)
    return path


# ---------------------------------------------------------------------------
# Polite HTTP client
# ---------------------------------------------------------------------------
class BlockedError(RuntimeError):
    """The server answered with a bot check / HTML page instead of data."""


class PoliteSession:
    """A `requests.Session` that is nice to volunteer-run wikis.

    - Rate limit: at most one request every `min_interval` seconds (plan: 1 req/s).
    - Retries: on 429/5xx it backs off exponentially (1s, 2s, 4s, ...).
    - Disk cache: every JSON response is stored under `cache_dir`, keyed by a
      hash of the URL + params, so re-running a script never re-fetches a page.
      That's what makes ingest *resumable*: kill it halfway, run again, and it
      fast-forwards through the cached part.
    """

    def __init__(self, cache_dir: Path | None, min_interval: float = 1.0, user_agent: str = USER_AGENT):
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last = 0.0
        self.http = requests.Session()
        self.http.headers["User-Agent"] = user_agent
        retry = Retry(total=5, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504], respect_retry_after_header=True)
        self.http.mount("https://", HTTPAdapter(max_retries=retry))
        self.network_requests = 0
        self.cache_hits = 0

    def _cache_path(self, url: str, params: dict[str, Any]) -> Path | None:
        if not self.cache_dir:
            return None
        key = json.dumps([url, sorted(params.items())], ensure_ascii=False)
        return self.cache_dir / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".json")

    def _load(self, cache: Path | None) -> Any:
        if cache and cache.exists():
            self.cache_hits += 1
            return json.loads(cache.read_text(encoding="utf-8"))
        return None

    def _save(self, cache: Path | None, data: Any) -> None:
        if cache:
            # Write-then-rename: a Ctrl-C mid-write leaves a .tmp, never a half
            # cache file that would crash every later run.
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache)

    def _request(self, url: str, params: dict[str, Any]) -> requests.Response:
        wait = self.min_interval - (time.monotonic() - self._last)  # rate limit
        if wait > 0:
            time.sleep(wait)
        resp = self.http.get(url, params=params, timeout=60)
        self._last = time.monotonic()
        self.network_requests += 1
        return resp

    def get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        cache = self._cache_path(url, params)
        if (data := self._load(cache)) is not None:
            return data

        for attempt in range(5):
            resp = self._request(url, params)
            ctype = resp.headers.get("content-type", "")
            if resp.status_code in (403, 503) or "json" not in ctype:
                # Cloudflare's "Just a moment..." page lands here. We stop rather
                # than try to evade it: bypassing bot checks is against the site's wishes.
                raise BlockedError(f"{url} returned HTTP {resp.status_code} ({ctype}); looks like a bot check, not JSON")
            resp.raise_for_status()
            data = resp.json()
            # `maxlag` is MediaWiki's way of saying "the database is busy, come
            # back later". Polite clients wait and retry instead of hammering.
            if data.get("error", {}).get("code") == "maxlag":
                delay = int(resp.headers.get("Retry-After", 5)) * (attempt + 1)
                log.warning("server lagged, sleeping %ss", delay)
                time.sleep(delay)
                continue
            break
        if "error" in data:
            raise RuntimeError(f"API error from {url}: {data['error']}")
        self._save(cache, data)
        return data

    def get_page(self, url: str) -> dict[str, Any]:
        """HTML mode, for sites without an API (Serebii).

        Returns {"url": final URL after redirects, "status": HTTP code, "text": decoded HTML}.
        A 404 is cached and returned (the caller records it as missing); a bot-check
        page raises BlockedError, exactly like the JSON mode.
        """
        cache = self._cache_path(url, {})
        if (page := self._load(cache)) is not None:
            return page
        resp = self._request(url, {})
        if resp.status_code in (403, 503) or "Just a moment..." in resp.text[:2000]:
            raise BlockedError(f"{url} returned HTTP {resp.status_code}; looks like a bot check")
        if resp.status_code != 404:
            resp.raise_for_status()
        # The charset comes from the Content-Type header (Serebii: ISO-8859-1).
        # Without one, requests would guess; Latin-1 never fails to decode.
        resp.encoding = resp.encoding or "iso-8859-1"
        page = {"url": resp.url, "status": resp.status_code, "text": resp.text}
        self._save(cache, page)
        return page

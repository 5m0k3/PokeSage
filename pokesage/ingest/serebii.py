"""Serebii.net game hubs -> data/raw/serebii/<snapshot>/pages.jsonl

Serebii has no API, so this is a small, polite crawler instead of an API client.
Each game has a hub folder (serebii.net/platinum/) whose index page links to
about 30-60 reference pages for that game: TM locations, in-game trades,
legendaries, useful NPCs, raids, the game's own mechanics. We take the hub page
plus every page it links to *inside its own folder*, one level deep.

Same contract and lessons as the wiki ingest (mediawiki.py):
  - discover first, then fetch; pages written once at the end, manifest last
  - dedupe by the final URL after redirects, merging tags (a redirect once
    cost 4 wiki pages their game tag)
  - every skipped link is logged to excluded.json (a silent filter once
    dropped 497 good pages)
  - a bot-check page raises BlockedError instead of being saved as data
  - per-snapshot HTTP cache makes a killed run resumable; deleted when complete

What's different from a wiki: no revision ids, and Serebii sends no
Last-Modified header, so each page is pinned by the sha256 of its HTML plus the
snapshot date. And it's HTML: we keep the raw page (navigation and all); Phase 2
extracts the content tables.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
from collections import Counter
from typing import Any
from urllib.parse import urljoin, urlsplit

from .common import CACHE_DIR, PoliteSession, is_complete, log, snapshot_dir, write_manifest
from .config import SerebiiConfig
from .mediawiki import PRIORITY_ORDER

SOURCE = "serebii"
HREF_RE = re.compile(r'href\s*=\s*["\']([^"\']+)["\']', re.I)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.I | re.S)


def hub_links(hub_url: str, hub_path: str, page_html: str) -> set[str]:
    """Absolute URLs of .shtml pages inside the hub's own folder (relative links resolved)."""
    host = urlsplit(hub_url).netloc
    out = set()
    for href in HREF_RE.findall(page_html):
        u = urlsplit(urljoin(hub_url, href.strip()))
        if u.netloc == host and u.path.startswith(hub_path) and u.path.endswith(".shtml"):
            out.add(f"https://{host}{u.path}")  # drops #anchors and ?queries
    return out


class SerebiiIngest:
    def __init__(self, cfg: SerebiiConfig, snapshot: str, max_priority: str = "P1"):
        self.cfg = cfg
        self.snapshot = snapshot
        self.max_priority = max_priority
        self.out = snapshot_dir(SOURCE, snapshot)
        self.http = PoliteSession(CACHE_DIR / "http" / SOURCE / snapshot, min_interval=cfg.min_interval)
        self.skip = [re.compile(p) for p in cfg.skip_patterns]

    def discover(self) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, str]]]:
        """URL -> seed tags, plus the list of links we chose to skip (with the reason)."""
        wanted: dict[str, list[dict[str, Any]]] = {}
        skipped: list[dict[str, str]] = []
        for hub in self.cfg.hubs:
            if PRIORITY_ORDER[hub.priority] > PRIORITY_ORDER[self.max_priority]:
                continue
            hub_url = self.cfg.base_url.rstrip("/") + hub.path
            page = self.http.get_page(hub_url)
            tag = {"game": hub.game, "gen": hub.gen, "priority": hub.priority, "seed": f"hub:{hub.path}"}
            wanted.setdefault(page["url"], []).append({**tag, "group": "game_overview"})
            links = hub_links(page["url"], hub.path, page["text"]) - {page["url"]}
            kept = 0
            for url in sorted(links):
                if reason := next((rx.pattern for rx in self.skip if rx.search(urlsplit(url).path)), None):
                    skipped.append({"url": url, "reason": reason})
                    continue
                wanted.setdefault(url, []).append({**tag, "group": "reference"})
                kept += 1
            log.info("%s: hub %-32s -> %3d pages (%d skipped)", SOURCE, hub.path, kept, len(links) - kept)
        return wanted, skipped

    def run(self, force: bool = False) -> None:
        if is_complete(self.out) and not force:
            log.info("%s: snapshot %s already complete, skipping", SOURCE, self.snapshot)
            return
        (self.out / "manifest.json").unlink(missing_ok=True)

        wanted, skipped = self.discover()
        urls = sorted(wanted)
        log.info("%s: %d pages to fetch (~%d min at %.0fs/request)", SOURCE, len(urls),
                 len(urls) * self.cfg.min_interval / 60, self.cfg.min_interval)

        # Collect by final URL: two links can redirect to one page, and both tag sets must survive.
        pages: dict[str, dict[str, Any]] = {}
        tags: dict[str, list[dict[str, Any]]] = {}
        missing: list[str] = []
        for i, url in enumerate(urls):
            page = self.http.get_page(url)
            if page["status"] == 404:
                missing.append(url)
                continue
            final = page["url"]
            tags.setdefault(final, []).extend(wanted[url])
            pages.setdefault(final, page)
            if i % 100 == 0:
                log.info("%s: %d/%d pages (net=%d, cache=%d)", SOURCE, i, len(urls),
                         self.http.network_requests, self.http.cache_hits)

        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / "pages.jsonl.tmp"
        stats: Counter[str] = Counter()
        with open(tmp, "w", encoding="utf-8") as fh:
            for url, page in pages.items():
                t = tags[url]
                m = TITLE_RE.search(page["text"])
                record = {
                    "source": SOURCE,
                    "url": url,
                    "path": urlsplit(url).path,
                    "title": html.unescape(m.group(1)).strip() if m else "",
                    "groups": sorted({x["group"] for x in t}),
                    "games": sorted({x["game"] for x in t}),
                    "gens": sorted({x["gen"] for x in t}),
                    "seeds": sorted({x["seed"] for x in t}),
                    "sha256": hashlib.sha256(page["text"].encode()).hexdigest(),  # stands in for a revision id
                    "html": page["text"],
                }
                for g in record["games"]:
                    stats[f"game:{g}"] += 1
                for g in record["groups"]:
                    stats[f"group:{g}"] += 1
                stats["pages"] += 1
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        tmp.replace(self.out / "pages.jsonl")
        (self.out / "excluded.json").write_text(json.dumps(skipped, indent=1, ensure_ascii=False), encoding="utf-8")

        write_manifest(
            self.out,
            source=SOURCE,
            snapshot=self.snapshot,
            licence="",
            upstream={"base_url": self.cfg.base_url, "fetched_on": self.snapshot,
                      "note": "no revision ids or Last-Modified; each record carries the sha256 of its HTML"},
            config={**self.cfg.model_dump(), "max_priority": self.max_priority},
            stats={**dict(stats), "missing": len(missing), "missing_urls": missing[:200], "skipped": len(skipped),
                   "http_requests": self.http.network_requests, "http_cache_hits": self.http.cache_hits},
        )
        if self.http.cache_dir:  # only needed to resume an unfinished run
            shutil.rmtree(self.http.cache_dir, ignore_errors=True)

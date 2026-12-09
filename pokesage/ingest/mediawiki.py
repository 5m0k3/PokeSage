"""Wiki pages (MediaWiki API) -> data/raw/<wiki>/<snapshot>/pages.jsonl

Bulbapedia, StrategyWiki and Fandom all run MediaWiki, the software behind
Wikipedia, so one client serves all three; only the config differs. This is
the "interfaces before implementations" idea from the plan, on a small scale.

Why the API and not HTML scraping?
  - The API returns *wikitext*, the page's source markup, with sections,
    templates and links still marked up. Phase 2 parses it with mwparserfromhell
    and chunks by section heading, which is much cleaner than guessing from HTML.
  - It returns revision ids, so every page in the snapshot is pinned to an
    exact version.
  - It's the access path wikis *want* bots to use; it's cheaper for them.

Two steps:
  1. ENUMERATE: turn the config's seeds (categories / title prefixes / explicit
     titles) into a set of page titles, each tagged with group/game/gen.
  2. FETCH: download wikitext 50 titles per request (the API's limit for
     anonymous clients), at most 1 request per second.

Output format, JSON Lines (.jsonl): one JSON object per line, one line per
page. Why not one big JSON array? You can stream it line by line (no need to
load 100 MB into memory), append to it, and `wc -l` counts the pages.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from typing import Any, Iterator

from .common import CACHE_DIR, PoliteSession, is_complete, log, snapshot_dir, write_manifest
from .config import WikiConfig, WikiSeed

BATCH = 50  # MediaWiki's max titles per request for non-bot accounts
PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}


class MediaWikiIngest:
    def __init__(self, name: str, cfg: WikiConfig, snapshot: str, max_priority: str = "P1"):
        self.name = name
        self.cfg = cfg
        self.snapshot = snapshot
        self.max_priority = max_priority
        self.out = snapshot_dir(name, snapshot)
        # The HTTP cache is per snapshot: a new snapshot date must re-download
        # (that's the point of a new snapshot), but re-running the same one is free.
        self.http = PoliteSession(CACHE_DIR / "http" / name / snapshot, min_interval=1.0)
        self.exclude = [re.compile(p) for p in cfg.exclude_patterns]
        self.namespaces: dict[str, int] = {}  # filled from siteinfo at the start of run()

    # ------------------------------------------------------------------ utils
    def _api(self, **params: Any) -> dict[str, Any]:
        # formatversion=2 gives cleaner JSON (lists instead of id-keyed dicts);
        # maxlag=5 asks the server to refuse us when it's under load (polite bots do this).
        base = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5"}
        return self.http.get_json(self.cfg.api_url, {**base, **params})

    def _query_all(self, list_key: str, **params: Any) -> Iterator[dict[str, Any]]:
        """Follow MediaWiki's `continue` tokens until a list is exhausted (pagination)."""
        cont: dict[str, Any] = {}
        while True:
            data = self._api(**params, **cont)
            yield from data.get("query", {}).get(list_key, [])
            if "continue" not in data:
                return
            cont = data["continue"]

    def _excluded(self, text: str) -> str | None:
        for rx in self.exclude:
            if rx.search(text):
                return rx.pattern
        return None

    # -------------------------------------------------------------- enumerate
    def _seed_titles(self, seed: WikiSeed) -> set[str]:
        if seed.kind == "titles":
            return set(seed.value if isinstance(seed.value, list) else [seed.value])
        if seed.kind == "prefix":
            # "Appendix:Emerald walkthrough" on Bulbapedia means namespace "Appendix",
            # prefix "Emerald walkthrough". Namespaces are separate sections of a wiki
            # (Category:, Talk:, ...); allpages searches one at a time, by numeric id.
            ns, prefix = 0, seed.value
            head, _, rest = seed.value.partition(":")
            if rest and head in self.namespaces:
                ns, prefix = self.namespaces[head], rest
            return {
                p["title"]
                for p in self._query_all(
                    # No apfilterredir=nonredirects here: Bulbapedia returns nothing with
                    # it. Redirects are harmless anyway; the fetch step follows them and
                    # dedupes by page id.
                    "allpages", list="allpages", apprefix=prefix, apnamespace=ns, aplimit="max",
                )
            }
        # kind == "category": breadth-first walk down sub-categories up to `depth`.
        titles: set[str] = set()
        frontier, seen = [(f"Category:{seed.value}", 0)], set()
        while frontier:
            cat, d = frontier.pop()
            if cat in seen:
                continue
            seen.add(cat)
            for m in self._query_all(
                "categorymembers", list="categorymembers", cmtitle=cat,
                cmnamespace="|".join(map(str, sorted(set(seed.namespaces) | {14}))), cmtype="page|subcat", cmlimit="max",
            ):
                if m["ns"] == 14:  # namespace 14 = Category
                    if d < seed.depth and not self._excluded(m["title"]):
                        frontier.append((m["title"], d + 1))
                elif m["ns"] in seed.namespaces:  # 0 = ordinary article, 10 = template
                    titles.add(m["title"])
        return titles

    def enumerate(self) -> dict[str, list[dict[str, Any]]]:
        """title -> list of seed tags. A page found by two seeds keeps both tags."""
        found: dict[str, list[dict[str, Any]]] = {}
        for seed in self.cfg.seeds:
            if PRIORITY_ORDER[seed.priority] > PRIORITY_ORDER[self.max_priority]:
                log.info("%s: skip seed %r (%s > max %s)", self.name, seed.value, seed.priority, self.max_priority)
                continue
            titles = self._seed_titles(seed)
            tag = {"group": seed.group, "game": seed.game, "gen": seed.gen, "priority": seed.priority,
                   "seed": f"{seed.kind}:{seed.value if isinstance(seed.value, str) else '+'.join(seed.value)}"}
            kept = 0
            for t in titles:
                if self._excluded(t):
                    continue
                found.setdefault(t, []).append(tag)
                kept += 1
            log.info("%s: seed %-55s -> %4d pages (%d excluded by title)", self.name, tag["seed"][:55], kept, len(titles) - kept)
        return found

    # ------------------------------------------------------------------ fetch
    def _fetch_batch(self, titles: list[str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Fetch up to 50 pages. Returns (pages, alias map requested-title -> final-title)."""
        pages: dict[int | str, dict[str, Any]] = {}
        aliases: dict[str, str] = {}
        cont: dict[str, Any] = {}
        while True:  # a batch can come back in several parts (too much text, many categories)
            data = self._api(
                prop="revisions|categories|info", rvprop="ids|timestamp|content", rvslots="main",
                cllimit="max", clshow="!hidden", inprop="url", redirects="1",
                titles="|".join(titles), **cont,
            )
            q = data.get("query", {})
            # The API tells us when it rewrote a title: "normalized" (case/underscores)
            # and "redirects" (page moved). Keep the mapping so seed tags follow the page.
            for r in q.get("normalized", []) + q.get("redirects", []):
                aliases[r["from"]] = r["to"]
            for p in q.get("pages", []):
                key = p.get("pageid") or p["title"]
                cur = pages.setdefault(key, p)
                if cur is not p:  # follow-up part: merge what it adds, including page text
                    for k in ("categories", "revisions"):
                        cur.setdefault(k, []).extend(p.get(k, []))
            if "continue" not in data:
                break
            cont = data["continue"]
        return list(pages.values()), aliases

    def run(self, force: bool = False) -> None:
        if is_complete(self.out) and not force:
            log.info("%s: snapshot %s already complete, skipping", self.name, self.snapshot)
            return
        # A redo must not leave the old manifest vouching for new files if it crashes.
        (self.out / "manifest.json").unlink(missing_ok=True)

        # Preflight: one cheap call that also records the wiki's software version.
        # If the site sits behind a bot check, this raises BlockedError right here.
        site = self._api(meta="siteinfo", siprop="general|statistics|namespaces")["query"]
        self.namespaces = {n["name"]: n["id"] for n in site["namespaces"].values() if n.get("name")}

        wanted = self.enumerate()
        titles = sorted(wanted)  # sorted => identical batches on re-run => HTTP cache hits
        log.info("%s: %d unique pages to fetch in %d requests", self.name, len(titles), -(-len(titles) // BATCH))

        # Collect first, write once at the end: the same page can come back in two
        # batches (its own title + a redirect to it), and both sets of seed tags must
        # survive. Fits in memory easily (the largest wiki is ~75 MB of text).
        pages_by_id: dict[int, dict[str, Any]] = {}
        tags_by_id: dict[int, list[dict[str, Any]]] = {}
        missing: set[str] = set()
        excluded: dict[int, dict[str, str]] = {}
        for i in range(0, len(titles), BATCH):
            batch = titles[i : i + BATCH]
            pages, aliases = self._fetch_batch(batch)
            # Invert alias map: final title -> the requested titles that led there.
            back: dict[str, list[str]] = {}
            for t in batch:
                final = aliases.get(t, t)  # first the normalised title...
                final = aliases.get(final, final)  # ...then follow a redirect, if any
                back.setdefault(final, []).append(t)
            for p in pages:
                if p.get("missing") or p.get("invalid"):
                    missing.add(p["title"])
                    continue
                pid = p["pageid"]
                tags_by_id.setdefault(pid, []).extend(
                    tag for t in back.get(p["title"], [p["title"]]) for tag in wanted.get(t, []))
                if pid in pages_by_id or pid in excluded:
                    continue
                cats = [c["title"].removeprefix("Category:") for c in p.get("categories", [])]
                # Drop a page only if ALL its categories are off-topic. "Any" is too
                # greedy: Fandom files real game towns under "Manga locations" too
                # (that rule once dropped 497 good pages, see docs/phase1).
                hits = [f"{c} ~ {r}" for c in cats if (r := self._excluded(c))]
                # Only articles are judged by category: a template a seed asked for (namespace 10, e.g. the
                # move navboxes, all in "Move navigation templates") would otherwise be thrown away.
                if cats and len(hits) == len(cats) and p.get("ns", 0) == 0:
                    # Keep an audit trail: a too-greedy pattern silently drops good pages.
                    excluded[pid] = {"title": p["title"], "reason": "; ".join(hits)}
                    continue
                p["categories"] = cats
                pages_by_id[pid] = p
            if (i // BATCH) % 10 == 0:
                log.info("%s: %d/%d titles (net=%d, cache=%d)", self.name, min(i + BATCH, len(titles)),
                         len(titles), self.http.network_requests, self.http.cache_hits)

        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / "pages.jsonl.tmp"
        stats: Counter[str] = Counter()
        max_revid = 0
        with open(tmp, "w", encoding="utf-8") as fh:
            for pid, p in pages_by_id.items():
                rev = p["revisions"][0]
                tags = tags_by_id[pid]
                record = {
                    "source": self.name,
                    "pageid": pid,
                    "title": p["title"],
                    "url": p.get("fullurl") or self.cfg.page_url + p["title"].replace(" ", "_"),
                    "revid": rev["revid"],
                    "timestamp": rev["timestamp"],
                    "groups": sorted({t["group"] for t in tags}),
                    "games": sorted({t["game"] for t in tags if t["game"]}),
                    "gens": sorted({t["gen"] for t in tags if t["gen"]}),
                    "seeds": sorted({t["seed"] for t in tags}),
                    "categories": p["categories"],
                    "licence": self.cfg.licence,
                    "wikitext": rev["slots"]["main"]["content"],
                }
                max_revid = max(max_revid, rev["revid"])
                for g in record["groups"]:
                    stats[f"group:{g}"] += 1
                stats["pages"] += 1
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        tmp.replace(self.out / "pages.jsonl")  # atomic rename: no half-written pages.jsonl

        stats["missing"] = len(missing)
        stats["excluded_by_category"] = len(excluded)
        (self.out / "excluded.json").write_text(
            json.dumps(list(excluded.values()), indent=1, ensure_ascii=False), encoding="utf-8")
        write_manifest(
            self.out,
            source=self.name,
            snapshot=self.snapshot,
            licence=self.cfg.licence,
            upstream={
                "api_url": self.cfg.api_url,
                "generator": site["general"].get("generator"),
                "max_revid": max_revid,  # pins the snapshot: every page is at or below this revision
                "site_articles": site.get("statistics", {}).get("articles"),
            },
            config={**self.cfg.model_dump(), "max_priority": self.max_priority},
            stats={**dict(stats), "missing_titles": sorted(missing)[:200],
                   "http_requests": self.http.network_requests, "http_cache_hits": self.http.cache_hits},
        )
        # The cache only exists to resume an unfinished run; once the manifest is
        # written it's ~100 MB of duplicate text per wiki, so drop it.
        if self.http.cache_dir:
            shutil.rmtree(self.http.cache_dir, ignore_errors=True)

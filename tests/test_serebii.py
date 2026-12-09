"""Offline test of the Serebii crawler: a fake site stands in for serebii.net.

Covers the same traps as the wiki ingest:
  - relative links resolve; links outside the hub folder and #anchors are dropped
  - two links that redirect to one page are stored once, with both tag sets
  - skipped links (media pages) and 404s are recorded, not silently lost
  - a bot-check page raises BlockedError instead of being saved as data
"""

import json

import pytest

from pokesage.ingest import serebii
from pokesage.ingest.common import BlockedError, PoliteSession
from pokesage.ingest.config import SerebiiConfig

HUB = """<html><head><title>Pok&eacute;mon Platinum</title></head><body>
<a href="gyms.shtml">relative</a> <a href="/platinum/tmhm.shtml#tm01">anchor</a>
<a href="/platinum/oldtrades.shtml">redirects</a> <a href="/platinum/trades.shtml">direct</a>
<a href="/platinum/pics.shtml">media</a> <a href="/platinum/gone.shtml">404</a>
<a href="/anime/">other folder</a> <a href="https://elsewhere.example/platinum/x.shtml">other host</a>
</body></html>"""

SITE = {  # requested URL -> (final URL, status, html)
    "/platinum/": ("/platinum/", 200, HUB),
    "/platinum/gyms.shtml": ("/platinum/gyms.shtml", 200, "<title>Gyms</title>Roark ..."),
    "/platinum/tmhm.shtml": ("/platinum/tmhm.shtml", 200, "<title>TMs</title>TM01 ..."),
    "/platinum/oldtrades.shtml": ("/platinum/trades.shtml", 200, "<title>Trades</title>Abra ..."),
    "/platinum/trades.shtml": ("/platinum/trades.shtml", 200, "<title>Trades</title>Abra ..."),
    "/platinum/gone.shtml": ("/platinum/gone.shtml", 404, "not found"),
}
BASE = "https://www.serebii.net"


def fake_get_page(url):
    final, status, text = SITE[url.removeprefix(BASE)]
    return {"url": BASE + final, "status": status, "text": text}


def test_crawl_dedupes_redirects_and_logs_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(serebii, "CACHE_DIR", tmp_path / "cache")
    cfg = SerebiiConfig(base_url=BASE, skip_patterns=[r"/pics\.shtml$"],
                        hubs=[{"path": "/platinum/", "game": "platinum", "gen": 4}])
    w = serebii.SerebiiIngest(cfg, "snap")
    w.out = tmp_path / "out"
    w.http.get_page = fake_get_page
    w.run()

    records = {r["path"]: r for r in map(json.loads, (w.out / "pages.jsonl").read_text().splitlines())}
    assert set(records) == {"/platinum/", "/platinum/gyms.shtml", "/platinum/tmhm.shtml", "/platinum/trades.shtml"}
    assert records["/platinum/"]["title"] == "Pokémon Platinum"  # HTML entities decoded
    assert records["/platinum/"]["groups"] == ["game_overview"]
    assert records["/platinum/trades.shtml"]["games"] == ["platinum"] and len(records["/platinum/trades.shtml"]["seeds"]) == 1
    manifest = json.loads((w.out / "manifest.json").read_text())
    assert manifest["stats"]["missing_urls"] == [BASE + "/platinum/gone.shtml"]
    assert [s["url"] for s in json.loads((w.out / "excluded.json").read_text())] == [BASE + "/platinum/pics.shtml"]
    assert not w.http.cache_dir.exists()


class FakeResponse:
    def __init__(self, status, text):
        self.status_code, self.text, self.url, self.encoding = status, text, "https://x/", None

    def raise_for_status(self):
        pass


def test_get_page_stops_on_bot_check(monkeypatch):
    s = PoliteSession(None)
    monkeypatch.setattr(s, "_request", lambda url, params: FakeResponse(200, "<title>Just a moment...</title>"))
    with pytest.raises(BlockedError):
        s.get_page("https://x/")

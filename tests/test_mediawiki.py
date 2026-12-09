"""Offline test of the wiki ingest: a fake API stands in for the real wiki.

Covers the places that have already had bugs:
  - the same page reached twice in different batches (own title, then a redirect)
    keeps BOTH seeds' tags
  - page text that arrives in a follow-up ("continue") response is not lost
  - a page is dropped only if ALL its categories are off-topic
  - "Appendix:..." prefixes search the Appendix namespace
  - the HTTP cache is deleted once the snapshot is complete
"""

import json

from pokesage.ingest import mediawiki
from pokesage.ingest.config import WikiConfig, WikiSeed


def page(pid, title, cats=(), text=None):
    p = {"pageid": pid, "title": title, "fullurl": f"https://wiki/{title}"}
    if cats:
        p["categories"] = [{"title": f"Category:{c}"} for c in cats]
    if text is not None:
        p["revisions"] = [{"revid": pid * 10, "timestamp": "2026-01-01T00:00:00Z", "slots": {"main": {"content": text}}}]
    return p


def fake_api(**params):
    if params.get("meta") == "siteinfo":
        return {"query": {"general": {"generator": "MediaWiki test"}, "statistics": {"articles": 3},
                          "namespaces": {"0": {"id": 0, "name": ""}, "106": {"id": 106, "name": "Appendix"}}}}
    if params.get("list") == "allpages":
        assert (params["apnamespace"], params["apprefix"]) == (106, "Emerald ")
        return {"query": {"allpages": [{"title": "Appendix:Emerald walk"}]}}
    titles = params["titles"].split("|")
    if titles == ["A walk", "B walk"]:  # batch 1
        if "rvcontinue" not in params:  # too much text: B walk's revision is deferred
            return {"continue": {"rvcontinue": "2|20", "continue": "||"},
                    "query": {"pages": [page(1, "A walk", ["Hoenn"], "a text"),
                                        page(2, "B walk", ["Manga locations", "Kanto"])]}}
        return {"query": {"pages": [page(1, "A walk"), page(2, "B walk", text="b text")]}}
    if titles == ["C old", "Town"]:  # batch 2: C old redirects to A walk from batch 1
        return {"query": {"redirects": [{"from": "C old", "to": "A walk"}],
                          "pages": [page(1, "A walk", ["Hoenn"], "a text"),
                                    page(3, "Town", ["Manga locations"], "manga only")]}}
    raise AssertionError(f"unexpected request {params}")


def tag(game, seed):
    return {"group": "walkthrough", "game": game, "gen": None, "priority": "P0", "seed": seed}


def test_run_merges_tags_follows_continuation_and_filters(tmp_path, monkeypatch):
    monkeypatch.setattr(mediawiki, "BATCH", 2)
    monkeypatch.setattr(mediawiki, "CACHE_DIR", tmp_path / "cache")
    cfg = WikiConfig(api_url="https://wiki/api.php", page_url="https://wiki/", licence="test",
                     exclude_patterns=["(?i)manga"], seeds=[])
    w = mediawiki.MediaWikiIngest("testwiki", cfg, "snap")
    w.out, w._api = tmp_path / "out", fake_api
    w.enumerate = lambda: {  # title -> tags, as enumerate() would return
        "A walk": [tag("emerald", "prefix:A")],
        "B walk": [tag("red-blue", "prefix:B")],
        "C old": [tag("ruby-sapphire", "prefix:C")],
        "Town": [tag(None, "titles:Town")],
    }
    w.run()

    out = tmp_path / "out"
    records = {r["pageid"]: r for r in map(json.loads, (out / "pages.jsonl").read_text().splitlines())}
    assert set(records) == {1, 2}  # Town dropped: its only category is off-topic
    assert records[1]["games"] == ["emerald", "ruby-sapphire"]  # own title + redirect from a later batch
    assert records[2]["wikitext"] == "b text"  # text from the follow-up response
    assert records[2]["categories"] == ["Manga locations", "Kanto"]  # kept: Kanto is on-topic
    assert [e["title"] for e in json.loads((out / "excluded.json").read_text())] == ["Town"]
    assert json.loads((out / "manifest.json").read_text())["stats"]["pages"] == 2
    assert not w.http.cache_dir.exists()  # cache only lives until the snapshot is complete


def test_prefix_seed_uses_namespace(tmp_path, monkeypatch):
    monkeypatch.setattr(mediawiki, "CACHE_DIR", tmp_path)
    w = mediawiki.MediaWikiIngest("testwiki", WikiConfig(api_url="x", page_url="x", licence="x", seeds=[]), "snap")
    w._api, w.namespaces = fake_api, {"Appendix": 106}
    seed = WikiSeed(kind="prefix", value="Appendix:Emerald ", group="walkthrough")
    assert w._seed_titles(seed) == {"Appendix:Emerald walk"}


def test_requested_templates_survive_category_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(mediawiki, "CACHE_DIR", tmp_path / "cache")
    def api(**params):
        if params.get("meta") == "siteinfo":
            return {"query": {"general": {}, "statistics": {}, "namespaces": {"10": {"id": 10, "name": "Template"}}}}
        return {"query": {"pages": [{**page(9, "Template:Hyper Beam", ["Move navigation templates"], "{{Variations}}"), "ns": 10}]}}
    cfg = WikiConfig(api_url="x", page_url="x", licence="x", exclude_patterns=["(?i)navigation templates"], seeds=[])
    w = mediawiki.MediaWikiIngest("t", cfg, "snap")
    w.out, w._api = tmp_path / "out", api
    w.enumerate = lambda: {"Template:Hyper Beam": [tag(None, "category:Move navigation templates")]}
    w.run()
    assert "Template:Hyper Beam" in (w.out / "pages.jsonl").read_text()

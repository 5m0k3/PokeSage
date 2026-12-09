"""Tests for pokesage/retrieval: no model, no network. Three levels:
  unit         tokenizer, fusion, each reranker rule
  integration  a tiny real LanceDB table built by build.py in a temporary folder, searched end to end
  safety       a failed build leaves the previous index in use; a bad config key is refused
"""

import hashlib
import json

import numpy as np
import pytest

from pokesage.retrieval import query as Q
from pokesage.retrieval import rerank as R
from pokesage.retrieval.retriever import Config, Retriever, load_config, rrf
from pokesage.retrieval.sparse import tokenize
from pokesage.retrieval.store import Hit, LanceStore, where


# ------------------------------------------------------------------ unit: tokenizer
@pytest.mark.parametrize("text, want", [
    ("Ho-Oh", ["hooh", "ho", "oh"]),                       # both spellings of a hyphenated name
    ("Farfetch'd", ["farfetchd", "farfetch"]),             # the lone "d" is dropped
    ("Pokémon", ["pokemon"]),                              # accents folded
    ("TM32 at Lv.50", ["tm32", "lv50", "lv", "50"]),       # codes stay whole; "at" is a stop word
    ("deals 1.5x damage", ["deal", "1.5x", "damage"]),     # a number is not split at its dot; plural s stripped
    ("[Surf](https://example.org/Surf_(move)) moves", ["surf", "move"]),  # link targets are not words
    ("Arceus and Bonus", ["arceus", "bonus"]),             # -us is not a plural
    ("Generation III", ["gen3"]),                          # a generation is one word, however it is written
    ("since gen 3", ["since", "gen3"]),
    ("Generation IV to VI", ["gen4", "gen5", "gen6"]),
    ("Gen 8 onward", ["gen8", "gen9"]),
    ("a gentle 3 general", ["gentle", "3", "general"]),    # "gen" inside a word is not a generation
])
def test_tokenize(text, want):
    assert tokenize(text) == want


# ------------------------------------------------------------------ unit: query expansion and its scope rule
SYNONYMS = [["EV", "EVs", "effort value", "effort values"], ["LC", "little cup"]]


def added(question, **kw):
    return set(Q.Analyser(kw.get("entities"), SYNONYMS)(question).added)


def test_a_game_adds_its_tag_generation_and_region_and_never_a_sibling_game():
    got = added("Where is the Move Deleter in Pokémon Emerald?")
    assert got == {"game_emerald", "gen3", "hoenn"}
    # The scope rule: nothing of Ruby/Sapphire, FireRed/LeafGreen or Platinum, and not "rse" (which covers them).
    assert not any(w in " ".join(got) for w in ("ruby", "sapphire", "firered", "platinum", "rse", "gen4"))


def test_a_generation_adds_every_game_of_it_and_no_other_generation():
    assert added("What changed in Generation III?") == {"game_ruby-sapphire", "game_emerald", "game_firered-leafgreen"}
    assert added("What changed in gen 4?") == {"game_diamond-pearl", "game_platinum", "game_heartgold-soulsilver"}


def test_abbreviations_expand_both_ways_only_when_they_cover_the_same_games():
    assert added("How do EVs work in FRLG?") >= {"game_firered-leafgreen", "gen3", "kanto"}
    got = added("Does the Move Deleter charge in Pokémon Omega Ruby and Alpha Sapphire?")
    assert got == {"game_omega-ruby-alpha-sapphire", "gen6", "hoenn", "oras"}
    assert "dppt" not in added("Where is the Move Deleter in Pokémon Platinum?")   # DPPt also means Diamond and Pearl


def test_dlc_adds_its_parent_game_and_not_the_other_dlc():
    got = added("Where do I find Kubfu in the Isle of Armor?")
    assert {"game_sword-shield", "gen8"} <= got and not any("tundra" in w or "scarlet" in w for w in got)


def test_alias_adds_the_official_name_only(tmp_path):
    (tmp_path / "entities.csv").write_text("kind,name\npokemon,Landorus-Therian\npokemon,Thundurus-Therian\n")
    (tmp_path / "aliases.csv").write_text("alias,name,kind,source\nlando-t,Landorus-Therian,pokemon,showdown\n")
    ent = Q.Entities(tmp_path)
    assert added("Is lando-t good?", entities=ent) == {"landorus", "therian"}


def test_a_one_word_nickname_that_is_an_ordinary_word_or_part_of_a_game_title_does_not_count(tmp_path):
    (tmp_path / "entities.csv").write_text("kind,name\npokemon,Roaring Moon\npokemon,Iron Hands\npokemon,Maushold\n")
    (tmp_path / "aliases.csv").write_text("alias,name,kind,source\nmoon,Roaring Moon,pokemon,showdown\n"
                                          "hands,Iron Hands,pokemon,showdown\nmaus,Maushold,pokemon,showdown\n")
    ent = Q.Entities(tmp_path)
    assert ent.find("In Ultra Moon, who hands you the Poipole?") == {}      # found in the first trace: both leaked
    assert ent.find("Is Maus good in raids?") == {"maus": "maushold"}       # capitalised and not a game word


def test_synonyms_need_capitals_for_capital_forms_and_expansion_can_be_switched_off():
    assert added("How do EVs work?") == {"ev", "effort", "value"}
    assert added("what is the best little cup team") == {"lc"}
    assert added("is it evs or what") == set()                 # "evs" in lower case is not the jargon form
    assert Q.Analyser(synonyms=SYNONYMS, expand=False)("How do EVs work in Pokémon Emerald?").added == []
    q = Q.Analyser(synonyms=SYNONYMS)("How do EVs work in Pokémon Emerald?", expand=False)
    assert q.added == [] and q.games == ["emerald"]            # the reranker still knows the game


# ------------------------------------------------------------------ unit: fusion
def hit(cid, **kw):
    chunk = {"chunk_id": cid, "doc": cid.split("#")[0], "seq": int(cid.split("#")[1]), "header": "H", "text": "t", "tokens": 5,
             "section_id": None, "root_id": None, "hash": cid, "doc_type": "mechanic", "source": "bulbapedia", "use": "both",
             "format": None, "entity": None, "rank": 2, "games": ["all"], "gens": ["all"]}
    extra = {k: kw.pop(k) for k in ("dense", "sparse", "fused") if k in kw}
    return Hit(chunk=chunk | kw, **extra)


def test_rrf_prefers_a_chunk_both_sides_found_and_keeps_both_scores():
    dense = [hit("a#0", dense=0.9), hit("b#0", dense=0.8)]
    sparse = [hit("c#0", sparse=12.0), hit("b#0", sparse=9.0)]
    fused = rrf(dense, sparse, k=60, dense_weight=1.0, sparse_weight=1.0)
    assert fused[0].chunk_id == "b#0" and fused[0].dense == 0.8 and fused[0].sparse == 9.0
    assert fused[0].fused == pytest.approx(1 / 62 + 1 / 62) and {h.chunk_id for h in fused} == {"a#0", "b#0", "c#0"}


# ------------------------------------------------------------------ unit: reranker rules
W = {"game": 0.3, "game_mismatch": 0.3, "entity": 0.3, "coverage": 0.2, "format": 0.2, "source_rank": 0.05}


def rules(question, hits, **kw):
    analyse = Q.Analyser(kw.pop("entities", None))
    rr = R.RuleReranker(W | kw.pop("weights", {}), keep=10, max_per_doc=kw.pop("max_per_doc", 3), diversity=kw.pop("diversity", True))
    return rr.rerank(analyse(question), hits)


def test_game_rule_lifts_the_named_game_and_lowers_other_games():
    hits = [hit("a#0", fused=1.0, games=["platinum"], gens=["4"]), hit("b#0", fused=0.9, games=["emerald"], gens=["3"]),
            hit("c#0", fused=0.8)]  # c is tagged "all games": untouched
    out = rules("Where is the Move Deleter in Pokémon Emerald?", hits, weights={"coverage": 0})
    assert [h.chunk_id for h in out] == ["b#0", "c#0", "a#0"]
    assert out[0].rules["game"] == 0.3 and out[2].rules["game"] == -0.3 and "game" not in out[1].rules


@pytest.mark.parametrize("question, games, gens", [
    ("Is Garchomp good in Champions VGC 2026?", ["champions"], ["9"]),
    ("Corviknight in Champions, any good?", ["champions"], ["9"]),
    ("Which Champions use a Dragon-type ace?", [], []),           # an ordinary word: no game
    ("Who beat the strongest in Champions of old?", [], []),
    ("What does Terastallizing into Steel do for Arceus?", [], ["9"]),
    ("Does Tera Blast change type?", [], ["9"]),
    ("Is Terrakion good?", [], []),                               # "tera" inside a name is not Tera
])
def test_champions_and_tera_name_their_game_or_generation(question, games, gens):
    q = Q.Analyser()(question)
    assert q.games == games and q.gens == gens


def test_stabmons_is_a_format_and_champions_vgc_pages_match_vgc():
    assert Q.Analyser()("Best Araquanid set in StabMons?").formats == {"stabmons"}
    assert R.format_match({"format": "championsvgc2026"}, {"vgc"}) and R.format_match({"format": "gen9stabmons"}, {"stabmons"})
    assert R.format_match({"format": "gen9ubers"}, {"ou"}) is False and R.format_match({"format": None}, {"ou"}) is None


def test_game_match_reads_the_header_and_ignores_untagged_chunks():
    ange = {"header": "Ange › History › Pokémon X and Y | game feature | Legends: Z-A", "games": ["legends-za"], "gens": ["9"]}
    assert R.game_match(ange, {"x-y"}, set()) is True                 # the section is about X and Y
    assert R.game_match(ange | {"header": "Ange › Abilities"}, {"x-y"}, set()) is False
    assert R.game_match({"header": "H", "games": [], "gens": []}, {"x-y"}, set()) is None   # no tags: cannot tell
    assert R.game_match({"header": "Lilycove City", "games": ["emerald"], "gens": ["3"]}, set(), set()) is None


def test_entity_rule_needs_a_capital_for_one_word_names_that_are_english_words(tmp_path):
    (tmp_path / "entities.csv").write_text("kind,name\npokemon,Farfetch'd\nmove,Cut\nmove,Fire Blast\n")
    (tmp_path / "aliases.csv").write_text("alias,name,kind,source\nfarfetchd,Farfetch'd,pokemon,showdown\n")
    ent = Q.Entities(tmp_path)
    assert set(ent.find("Can farfetchd learn Cut or fire blast?").values()) == {"farfetchd", "cut", "fire blast"}
    assert ent.find("how do i cut the tree") == {}
    out = rules("Can Farfetch'd learn Cut?", [hit("a#0", fused=1.0), hit("b#0", fused=0.9, entity="Cut")], entities=ent, weights={"coverage": 0})
    assert out[0].chunk_id == "b#0" and out[0].rules["entity"] == 0.3


def test_coverage_format_and_source_rank_rules():
    hits = [hit("a#0", fused=1.0, text="Garchomp sweeps"), hit("b#0", fused=1.0, text="Garchomp Swords Dance sets", format="gen9ou", rank=1),
            hit("c#0", fused=1.0, format="gen9ubers")]
    out = {h.chunk_id: h.rules for h in rules("Best Garchomp Swords Dance set in OU", hits)}
    assert out["b#0"]["format"] == 0.2 and "format" not in out["c#0"] and out["b#0"]["source_rank"] == 0.05
    assert out["b#0"]["coverage"] > out["a#0"]["coverage"] > 0


def test_diversity_one_chunk_per_section_and_a_cap_per_page():
    hits = [hit("a#0", fused=1.0, section_id="a#s1"), hit("a#1", fused=0.9, section_id="a#s1"), hit("a#2", fused=0.8),
            hit("a#3", fused=0.7), hit("a#4", fused=0.6), hit("b#0", fused=0.5)]
    out = rules("q", hits, max_per_doc=3)
    assert [h.chunk_id for h in out] == ["a#0", "a#2", "a#3", "b#0"]
    assert len(rules("q", hits, max_per_doc=3, diversity=False)) == 6     # the switch turns both limits off


def test_no_reranker_keeps_the_fused_order_and_dedupe_drops_repeated_text():
    hits = [hit("a#0", fused=0.5), hit("b#0", fused=0.4, hash="a#0"), hit("c#0", fused=0.3)]
    out = R.NoReranker().rerank(Q.Analyser()("q"), R.dedupe(hits))
    assert [h.chunk_id for h in out] == ["a#0", "c#0"] and out[0].score == 0.5


def test_where_builds_filters_and_all_games_always_match():
    assert where({"games": ["emerald"], "doc_type": "location"}) == "array_has_any(games, ['emerald', 'all']) AND doc_type IN ('location')"
    assert where({"entity": "Farfetch'd"}) == "entity IN ('Farfetch''d')" and where(None) is None


# ------------------------------------------------------------------ integration: a tiny real index
def config(**dense) -> Config:
    cfg = load_config()                                   # the real file, so a broken config fails here too
    cfg.dense.index = "none"                              # 40 vectors: no graph index
    cfg.dense.vectors = None                              # the fixture set holds its own vectors
    # The tests exercise every feature, whatever the tuned config has switched off.
    cfg.sparse.expansion.enabled, cfg.rerank.name, cfg.rerank.weights, cfg.context.max_parents = True, "rules", dict(W), 5
    for k, v in dense.items():
        setattr(cfg.dense, k, v)
    return cfg


def write_set(folder, n=40):
    """A chunk set as the embedding run leaves it: chunks, sections, vectors, ids, meta."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    vec = rng.normal(size=(n, 1024)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    chunks = []
    for i in range(n):
        doc = f"mechanics/page{i // 4}.md"
        chunks.append({"chunk_id": f"{doc}#{i % 4}", "doc": doc, "seq": i % 4, "header": f"Page {i // 4} | mechanic", "tokens": 20,
                       "text": f"Fact number{i} about zorblax{i} in the tall grass.", "hash": f"h{i}", "doc_type": "mechanic",
                       "section_id": f"{doc}#s0" if i % 4 < 2 else None, "root_id": None, "source": "bulbapedia", "use": "both",
                       "format": None, "entity": None, "rank": 1, "games": ["emerald"] if i < 20 else ["platinum"], "gens": ["3"] if i < 20 else ["4"]})
    (folder / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
    docs = sorted({c["doc"] for c in chunks})
    (folder / "sections.jsonl").write_text("".join(json.dumps({"section_id": f"{d}#s0", "doc": d, "text": f"PARENT of {d}", "tokens": 50}) + "\n" for d in docs))
    np.save(folder / "embeddings.npy", vec.astype(np.float16))
    (folder / "chunk_ids.txt").write_text("\n".join(c["chunk_id"] for c in chunks) + "\n")
    sha = hashlib.sha256((folder / "chunks.jsonl").read_bytes()).hexdigest()
    (folder / "embed_meta.json").write_text(json.dumps({"model": "test", "rows": n, "chunks_sha256": sha}))
    return chunks, vec


class FakeEmbedder:
    """Returns the vector of a chosen chunk as "the question's vector"."""

    def __init__(self, vector):
        self.vector = vector

    def embed(self, texts):
        if self.vector is None:
            raise ConnectionError("embedding server is down")
        return [self.vector.tolist()]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    from pokesage.retrieval.build import build

    root = tmp_path_factory.mktemp("idx")
    chunks, vec = write_set(root / "set")
    cfg = config()
    manifest = build(cfg, "base", folder=root / "set", db_path=root / "db")
    return root, cfg, chunks, vec, manifest


def retriever(index, vector, **kw):
    root, cfg, *_ = index
    cfg = cfg.model_copy(deep=True)
    for k, v in kw.items():
        setattr(cfg.rerank, k, v)
    rr = R.make(cfg.rerank.name, cfg.rerank.weights, cfg.rerank.keep, cfg.rerank.max_per_doc)
    return Retriever(cfg, LanceStore(root / "db", "base"), FakeEmbedder(vector), rr)


def test_build_writes_a_manifest_that_says_what_the_index_was_made_from(index):
    root, _, chunks, _, manifest = index
    on_disk = json.loads((root / "db" / "base.manifest.json").read_text())
    assert on_disk["chunks_table"] == manifest["chunks_table"] and on_disk["rows"] == 40 and on_disk["tokenizer_version"]
    assert on_disk["self_check"]["dense_top1"] == 1.0


def test_hybrid_search_finds_a_chunk_by_meaning_and_by_word(index):
    _, _, chunks, vec, _ = index
    res = retriever(index, vec[7]).search("something unrelated zorblax33")
    ids = [h.chunk_id for h in res.hits]
    assert chunks[7]["chunk_id"] in ids[:2] and chunks[33]["chunk_id"] in ids[:2]   # one from each side
    by = {h.chunk_id: h for h in res.hits}
    assert by[chunks[7]["chunk_id"]].dense > 0.99 and by[chunks[33]["chunk_id"]].sparse > 0
    assert not res.degraded and {"embed", "dense", "sparse", "fusion", "rerank", "parents"} <= set(res.timings)


def test_added_terms_reach_a_chunk_by_its_tags_and_stay_below_the_questions_own_words(index):
    _, _, chunks, vec, _ = index
    r = retriever(index, None)
    # No chunk text says "Platinum"; chunks 20-39 are tagged platinum, which build.py indexed as game_platinum.
    res = r.search("Pokémon Platinum", rerank=False)
    assert res.query.added == ["game_platinum", "gen4", "sinnoh"] and res.hits
    assert all(h.chunk["games"] == ["platinum"] for h in res.hits)
    assert r.search("Pokémon Platinum", rerank=False, expand=False).hits == []
    # An Emerald chunk named by its own rare word still beats every chunk that only matches the added terms.
    res = r.search("zorblax3 in Pokémon Platinum", rerank=False)
    assert res.hits[0].chunk_id == chunks[3]["chunk_id"] and res.stages["sparse"][0].chunk_id == chunks[3]["chunk_id"]


def test_filters_are_hard_limits(index):
    _, _, _, vec, _ = index
    res = retriever(index, vec[7]).search("zorblax7", filters={"games": ["platinum"]})   # chunk 7 is an Emerald chunk
    assert res.hits and all(h.chunk["games"] == ["platinum"] for h in res.hits)


def test_a_failed_embedder_degrades_to_keyword_search(index):
    _, _, chunks, _, _ = index
    res = retriever(index, None).search("zorblax12")
    assert res.hits[0].chunk_id == chunks[12]["chunk_id"] and res.degraded and "ConnectionError" in res.degraded[0]


def test_reranker_can_be_switched_off_per_call_and_by_config(index):
    _, _, _, vec, _ = index
    q = "grass in Pokémon Platinum"
    on = retriever(index, vec[3]).search(q)
    off = retriever(index, vec[3]).search(q, rerank=False)
    cfg_off = retriever(index, vec[3], name="none").search(q)
    assert any(h.rules for h in on.hits) and not any(h.rules for h in off.hits)
    assert [h.chunk_id for h in off.hits] == [h.chunk_id for h in cfg_off.hits]
    assert on.hits[0].chunk["games"] == ["platinum"]      # the game rule moved a Platinum chunk above the Emerald one


def test_contexts_are_parents_or_neighbours(index):
    _, _, chunks, vec, _ = index
    r = retriever(index, vec[1])                                   # chunk 1 has a parent section
    ctx = r.search("x", sides=("dense",), rerank=False).contexts[0]
    assert ctx["text"] == "PARENT of mechanics/page0.md" and ctx["tokens"] == 50
    ctx = retriever(index, vec[6]).search("x", sides=("dense",), rerank=False).contexts[0]   # chunk 6 (seq 2) has none
    assert [f"number{i}" in ctx["text"] for i in (5, 6, 7)] == [True, True, True] and ctx["tokens"] == 60


def test_render_numbers_the_sources_for_the_prompt():
    from pokesage.retrieval.retriever import render

    text = render([{"header": "A | mechanic", "doc": "a.md", "root": "About A.", "text": "Body A"},
                   {"header": "B | item", "doc": "b.md", "root": None, "text": "Body B"}])
    assert text == "[1] A | mechanic\n(page: a.md)\n\nSummary of the page:\nAbout A.\n\nBody A\n\n---\n\n[2] B | item\n(page: b.md)\n\nBody B"


# ------------------------------------------------------------------ safety
def test_a_failed_build_leaves_the_previous_index_in_use(index):
    from pokesage.retrieval.build import build

    root, cfg, *_ = index
    before = (root / "db" / "base.manifest.json").read_text()
    bad = root / "bad"
    write_set(bad)
    (bad / "chunks.jsonl").write_text((bad / "chunks.jsonl").read_text() + "\n")   # the chunks changed after embedding
    with pytest.raises(SystemExit, match="different chunks.jsonl"):
        build(cfg, "base", folder=bad, db_path=root / "db")
    assert (root / "db" / "base.manifest.json").read_text() == before


def test_config_refuses_an_unknown_key():
    raw = load_config().model_dump()
    raw["dense"]["topk"] = 5   # a typo of top_k
    with pytest.raises(Exception, match="topk"):
        Config(**raw)


# ------------------------------------------------------------------ ME: API embeddings (2026-11-13)
class _EmbedServer:
    """A local /v1/embeddings server: replies in reverse index order with unnormalised vectors, after scripted
    failures; records each request's auth header and input."""

    def __init__(self, fail=()):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.fail, self.seen = list(fail), []
        me = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.seen.append((self.headers.get("Authorization"), body["input"]))
                if me.fail:
                    code, text = me.fail.pop(0)
                    out = text.encode()
                else:
                    code = 200
                    data = [{"index": i, "embedding": [3.0 * (i + 1), 4.0 * (i + 1)] + [0.0] * 1022}
                            for i in range(len(body["input"]))][::-1]
                    out = json.dumps({"data": data, "usage": {"prompt_tokens": 7, "cost": 0.001}}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"


@pytest.fixture
def stopfile(tmp_path, monkeypatch):
    from pokesage.llm import guards
    monkeypatch.setattr(guards, "STOP_FILE", tmp_path / "POLICY_STOP.md")
    return guards


def test_http_embedder_sends_the_key_batches_keeps_order_and_normalises(monkeypatch, stopfile):
    from pokesage.retrieval.embedder import HttpEmbedder
    monkeypatch.setenv("TEST_EMB_KEY", "sk-test")
    s = _EmbedServer()
    emb = HttpEmbedder(s.url, "m", key_env=["TEST_EMB_KEY"], batch=2, base_delay=0)
    v = np.array(emb.embed(["a", "b", "c"]))
    assert [x[1] for x in s.seen] == [["a", "b"], ["c"]] and s.seen[0][0] == "Bearer sk-test"
    assert np.allclose(np.linalg.norm(v, axis=1), 1) and np.allclose(v[:, :2], [[0.6, 0.8]] * 3)
    assert emb.usage == {"tokens": 14, "cost_usd": 0.002, "requests": 2}
    s.srv.shutdown()


def test_http_embedder_retries_a_rate_limit_and_stops_on_a_policy_block(stopfile):
    from pokesage.retrieval.embedder import HttpEmbedder
    s = _EmbedServer(fail=[(429, "rate limited")])
    assert len(HttpEmbedder(s.url, "m", base_delay=0).embed(["a"])) == 1 and len(s.seen) == 2
    s.fail = [(403, "flagged by moderation"), (200, "")]
    with pytest.raises(stopfile.PolicyStop):
        HttpEmbedder(s.url, "m", base_delay=0).embed(["Gengar uses Destiny Bond"])
    assert len(s.seen) == 3 and "Destiny Bond" in stopfile.STOP_FILE.read_text()   # no retry, stop file written
    with pytest.raises(stopfile.PolicyStop, match="unresolved"):
        HttpEmbedder(s.url, "m", base_delay=0).embed(["a"])
    s.srv.shutdown()


def test_cached_embedder_calls_the_api_only_for_new_texts(tmp_path, stopfile):
    from pokesage.retrieval.embedder import CachedEmbedder, HttpEmbedder, PrecomputedEmbedder, text_hash
    np.save(tmp_path / "embeddings.npy", np.array([[0.0, 2.0] + [0.0] * 1022], dtype=np.float16))
    (tmp_path / "text_hashes.txt").write_text(text_hash("known") + "\n")
    s = _EmbedServer()
    v = CachedEmbedder(PrecomputedEmbedder(tmp_path), HttpEmbedder(s.url, "m")).embed(["known", "new"])
    assert v[0][:2] == [0.0, 1.0] and s.seen == [(None, ["new"])]
    s.srv.shutdown()


def test_embed_job_resumes_from_its_parts_and_stops_at_the_budget(tmp_path, stopfile):
    from pokesage.retrieval.embed import Job
    from pokesage.retrieval.embedder import HttpEmbedder
    s = _EmbedServer()
    texts = [f"t{i}" for i in range(5)]
    job = Job(HttpEmbedder(s.url, "m", batch=2), tmp_path, budget=1.0, ledger=tmp_path / "l.jsonl", workers=2)
    assert job.run(texts[:2], 2).shape == (2, 1024)            # a probe: the first batch only
    full = Job(HttpEmbedder(s.url, "m", batch=2), tmp_path, budget=1.0, ledger=tmp_path / "l.jsonl").run(texts, 2)
    assert full.shape == (5, 1024) and len(s.seen) == 3        # the probe's batch was not sent again
    assert len((tmp_path / "l.jsonl").read_text().splitlines()) == 3
    with pytest.raises(SystemExit, match="budget"):
        Job(HttpEmbedder(s.url, "m"), tmp_path / "b", budget=0.0, ledger=tmp_path / "l2.jsonl").run(["x"], 2)
    s.srv.shutdown()


def test_build_reads_vectors_from_another_folder_and_from_config_refuses_another_model(tmp_path):
    from pokesage.retrieval.build import build
    write_set(tmp_path / "set")
    (tmp_path / "vec").mkdir()
    for f in ("embeddings.npy", "chunk_ids.txt", "embed_meta.json"):
        (tmp_path / "set" / f).rename(tmp_path / "vec" / f)
    cfg = config()
    m = build(cfg, "base", folder=tmp_path / "set", db_path=tmp_path / "db", vectors_dir=tmp_path / "vec")
    assert m["embedding_model"] == "test" and m["self_check"]["dense_top1"] >= 0.99
    cfg.store.path = tmp_path / "db"
    cfg.embedder.name, cfg.embedder.path, cfg.embedder.model = "precomputed", tmp_path, "other-model"
    with pytest.raises(ValueError, match="embedded with test"):
        Retriever.from_config(cfg)


def test_where_exclude_games_drops_tagged_chunks_keeps_all():
    """Abstention slice (roadmap 6.3): chunks tagged with a held-out game are dropped; 'all' chunks stay."""
    assert where({"exclude_games": ["legends-za", "champions"]}) == "NOT array_has_any(games, ['legends-za', 'champions'])"
    assert where({"games": ["x-y"], "exclude_games": "legends-za"}) == \
        "array_has_any(games, ['x-y', 'all']) AND NOT array_has_any(games, ['legends-za'])"


# ------------------------------------------------------------------ M7 P0.4: http embedder reads the store first
def _store(folder, texts):
    from pokesage.retrieval.embedder import text_hash
    np.save(folder / "embeddings.npy", np.array([[0.0, 2.0] + [0.0] * 1022] * len(texts), dtype=np.float16))
    (folder / "text_hashes.txt").write_text("\n".join(text_hash(t) for t in texts) + "\n")


def test_http_with_path_uses_cache(tmp_path, stopfile):
    from pokesage.retrieval.embedder import make
    _store(tmp_path, ["known"])
    s = _EmbedServer()
    v = make("http", tmp_path, s.url, "m").embed(["known", "new"])
    assert v[0][:2] == [0.0, 1.0] and s.seen == [(None, ["new"])]
    assert type(make("http", tmp_path / "none", s.url, "m")).__name__ == "HttpEmbedder"
    s.srv.shutdown()


def test_append_store_keeps_old_rows(tmp_path):
    from pokesage.retrieval.embed import append_store
    _store(tmp_path, ["a"])
    new = np.array([[1.0] + [0.0] * 1023, [0.0, 1.0] + [0.0] * 1022], dtype=np.float32)
    assert append_store(tmp_path, ["h1", "h2"], new) == 2
    assert append_store(tmp_path, ["h1", "h3"], new) == 1           # h1 is already there
    v, hs = np.load(tmp_path / "embeddings.npy"), (tmp_path / "text_hashes.txt").read_text().split()
    assert v.dtype == np.float16 and v.shape == (4, 1024) and hs[1:] == ["h1", "h2", "h3"] and len(hs) == 4
    assert v[0][1] == 2 and v[3][1] == 1                            # old row untouched, h3 got row 1 of `new`


def test_preembed_appends_then_hits(tmp_path, stopfile):
    import shutil
    from pokesage.retrieval import embed, retriever
    from pokesage.retrieval.embedder import PrecomputedEmbedder
    s = _EmbedServer()
    store = tmp_path / "queries"
    shutil.copytree(retriever.ROOT / "data/index/queries", store)
    qs = [f"zzz new question {i}" for i in range(3)]
    f = tmp_path / "eval.jsonl"
    f.write_text("\n".join(json.dumps({"question": q}) for q in qs) + "\n" + json.dumps({"missing": True}) + "\n")
    cfg = retriever.load_config(retriever.ROOT / "configs/retrieval_qwen.yaml")
    cfg.embedder.path, cfg.embedder.url = store, s.url
    assert embed.preembed(cfg, [f]) == 3 and sum(len(x[1]) for x in s.seen) == 3
    n = len(s.seen)
    assert embed.preembed(cfg, [f]) == 0 and len(s.seen) == n
    pe = PrecomputedEmbedder(store)
    assert len(pe.embed([cfg.dense.instruction + q for q in qs])) == 3
    s.srv.shutdown()


def test_append_store_refuses_misaligned_input(tmp_path):
    from pokesage.retrieval.embed import append_store
    _store(tmp_path, ["a", "b"])
    v = np.zeros((1, 1024), dtype=np.float32)
    with pytest.raises(ValueError, match="2 hashes but 1 vectors"):
        append_store(tmp_path, ["x", "y"], v)
    (tmp_path / "text_hashes.txt").write_text("h1\n")           # store: 2 vectors, 1 hash
    with pytest.raises(ValueError, match="inconsistent"):
        append_store(tmp_path, ["x"], v)


def test_preembed_cli_takes_config_before_files(monkeypatch):
    """m7.sh calls `embed preembed --config X a.jsonl b.jsonl`; plain parse_args rejects the files after --config."""
    import sys
    from pathlib import Path
    from pokesage.retrieval import embed, retriever
    seen = {}
    monkeypatch.setattr(embed, "preembed", lambda cfg, files: seen.update(cfg=cfg, files=files) or 0)
    q = str(retriever.ROOT / "configs/retrieval_qwen.yaml")
    monkeypatch.setattr(sys, "argv", ["x", "preembed", "--config", q, "a.jsonl", "b.jsonl"])
    embed.main()
    assert seen["files"] == [Path("a.jsonl"), Path("b.jsonl")]
    assert str(seen["cfg"].store.path) == "data/index/lancedb"


def test_precomputed_miss_raises(index, tmp_path):
    """Rule 8 / F21: a store-only run never answers keyword-only for a question it has no vector for."""
    from pokesage.retrieval.embedder import PrecomputedEmbedder
    root, cfg, *_ = index
    _store(tmp_path, ["known"])
    r = Retriever(cfg, LanceStore(root / "db", "base"), PrecomputedEmbedder(tmp_path),
                  R.make(cfg.rerank.name, cfg.rerank.weights, cfg.rerank.keep, cfg.rerank.max_per_doc))
    with pytest.raises(LookupError, match="no precomputed vector"):
        r.search("zorblax12")


def test_http_embedder_still_falls_back(index):
    """Other embedders keep degrading to keyword search (the box's live server may blip)."""
    res = retriever(index, None).search("zorblax12")
    assert res.hits and res.degraded


@pytest.mark.parametrize("recall, rc", [(0.90, 1), (0.99, 0)])
def test_index_bench_fails_on_low_recall(monkeypatch, recall, rc):
    """Plan 51: R8's 02_prep runs `bench index`; a recall below the target must fail the step, not print FAIL and pass."""
    import sys as _sys
    from types import SimpleNamespace as NS

    from pokesage.retrieval import bench, retriever
    cfg = NS(dense=NS(vectors=None, index="hnsw", ef=64, recall_target=0.95), set="base", store=NS(path="x"))
    monkeypatch.setattr(retriever, "load_config", lambda _: cfg)
    monkeypatch.setattr(bench, "LanceStore", lambda *a, **k: NS(manifest={}))
    monkeypatch.setattr(bench, "self_check", lambda *a, **k: "ok")
    monkeypatch.setattr(bench, "ann_check", lambda *a, **k: {"recall@10": recall})
    monkeypatch.setattr(bench, "setup_logging", lambda: None)
    monkeypatch.setattr(_sys, "argv", ["bench", "index"])
    if rc:
        with pytest.raises(SystemExit) as e:
            bench.main()
        assert e.value.code == 1
    else:
        bench.main()

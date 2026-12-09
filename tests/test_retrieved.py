"""R4 Task 5: the retrieval dump for the C2 seeds (plan 37)."""
import json

import pytest

from pokesage.retrieval.retriever import render
from pokesage.synth import retrieved

CTX = [{"doc": "pokemon/a.md", "header": "A: Stats", "root": "", "text": "Alpha is Fire.", "tokens": 5},
       {"doc": "pokemon/b.md", "header": "B: Moves", "root": "About B.", "text": "Beta knows Ember.", "tokens": 6}]
SEEDS = [{"id": "s1", "question": "What is Alpha?", "doc": "pokemon/a.md"}, {"id": "s2", "question": "What is Gamma?", "doc": "pokemon/z.md"}]


def test_rendered_sources_equal_naive_rag_render_and_gold_flag(tmp_path):
    out = tmp_path / "r.jsonl"
    st = retrieved.dump(SEEDS, out, search=lambda q: CTX, workers=2)
    rows = {r["id"]: r for r in map(json.loads, out.open())}
    assert rows["s1"]["rendered_E"] == render(CTX, label="E")          # the exact text NaiveRAG puts in its prompt
    assert rows["s1"]["gold_in_sources"] is True and rows["s2"]["gold_in_sources"] is False
    assert st["written"] == 2 and st["gold_in_sources"] == 1


def test_dump_resumes_without_duplicates(tmp_path):
    out = tmp_path / "r.jsonl"
    retrieved.dump(SEEDS[:1], out, search=lambda q: CTX)
    st = retrieved.dump(SEEDS, out, search=lambda q: CTX)
    assert st["skipped"] == 1 and st["written"] == 1
    assert sorted(json.loads(line)["id"] for line in out.open()) == ["s1", "s2"]


def test_precomputed_miss_raises_and_writes_nothing(tmp_path):
    def miss(q):
        raise KeyError("d4d5938b53bd7c13f061")   # PrecomputedEmbedder: no stored vector for this text
    out = tmp_path / "r.jsonl"
    with pytest.raises(KeyError):
        retrieved.dump(SEEDS, out, search=miss, workers=1)
    assert not out.exists() or out.read_text() == ""

"""Offline tests for the RAG chunker (no data files needed)."""

from pokesage.kb.chunks import chunk_doc, missing, tree

# Small sizes so short fixtures get cut: 1 token = 1 character.
CFG = {"defaults": {"chars_per_token": 1, "target": 120, "max": 200, "header": 0, "min": 30, "table_whole": 150,
                    "table_target": 120, "parent_cap": 400, "root_cap": 100},
       "doc_types": {}}


def row(**kw):
    base = {"path": "mechanics/x.md", "title": "X", "doc_type": "mechanic", "source": "bulbapedia", "rank": 1,
            "games": ["all"], "gens": ["all"], "use": "both", "format": None, "supplements": ""}
    return base | kw


def run(body, **kw):
    chunks, sections = chunk_doc(row(**kw), body, CFG)
    assert not missing(body, chunks)  # nothing is lost, whatever the cuts
    return chunks, {s["section_id"]: s for s in sections}


def test_section_that_fits_stays_whole_with_its_subheadings():
    body = "# X\n\n## Stats\n\n### Base\n\nHP 108\n\n### Mega\n\nHP 108, Atk 170\n\n## Other\n\n" + "A long sentence here. " * 12
    chunks, _ = run(body)
    stats = chunks[0]
    assert stats["heading_path"] == ["Stats"] and "### Base" in stats["text"] and "### Mega" in stats["text"]
    assert stats["header"] == "X › Stats | mechanic | all games | Bulbapedia"


def test_long_table_repeats_its_header_and_never_cuts_a_row():
    rows = [f"| Trainer {i} | Geodude Lv.{i}; Onix Lv.{i} |" for i in range(12)]
    body = "# X\n\n## Trainers\n\n| Trainer | Pokémon |\n|---|---|\n" + "\n".join(rows)
    chunks, _ = run(body)
    assert len(chunks) > 1
    for c in chunks:
        lines = c["text"].split("\n")
        assert lines[:2] == ["| Trainer | Pokémon |", "|---|---|"] and c["kind"] == "table"
        assert all(l in rows for l in lines[2:])


def test_bold_line_is_a_heading_but_a_bold_sentence_is_not():
    body = "# X\n\n**1F**\n\n" + "Walk north past the hiker. " * 4 + "\n\n**Trainers may use higher-level Pokémon.**\n\n**B1F**\n\n" + "Go down the ladder now. " * 7
    chunks, _ = run(body)
    assert [c["heading_path"] for c in chunks] == [["1F"], ["B1F"]]
    assert "**Trainers may use" in chunks[0]["text"]


def test_code_fence_is_never_split_and_hides_headings():
    fence = "```latex\n# not a heading\n" + "x = \\dfrac{a}{b} \\times c\n" * 12 + "```"
    chunks, _ = run("# X\n\n## Formula\n\nThe formula is:\n\n" + fence + "\n\nwhere a is the level.")
    assert sum(fence in c["text"] for c in chunks) == 1
    assert all(c["heading_path"] == ["Formula"] for c in chunks)


def test_small_siblings_merge_and_keep_their_headings():
    body = "# X\n\n## A\n\nShort.\n\n## B\n\nAlso short.\n\n## C\n\n" + "Filler sentence number one. " * 9
    chunks, _ = run(body)
    assert chunks[0]["heading_path"] == [] and "## A" in chunks[0]["text"] and "## B" in chunks[0]["text"]


def test_long_paragraph_splits_at_sentences_with_one_sentence_of_overlap():
    sents = [f"Fact {i} is stated here." for i in range(20)]
    chunks, _ = run("# X\n\n## Story\n\n" + " ".join(sents))
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert b["text"].startswith(a["text"].split(". ")[-1][:20])


def test_smogon_set_block_opens_every_piece():
    block = "- **Moves:** Shadow Ball · Sludge Bomb\n- **Item:** Choice Scarf"
    body = "# Gengar: Gen 8 Monotype (Smogon)\n\n## Sets\n\n### Revenge Killer\n\n" + block + "\n\n" + "\n\n".join(
        "Gengar is a strong revenge killer here. " * 3 for _ in range(4))
    chunks, _ = run(body, title=None, doc_type="strategy", source="smogon", format="gen8monotype", path="strategy/gengar.md")
    assert len(chunks) > 1 and all(c["text"].startswith(block) for c in chunks)
    assert chunks[0]["header"] == "Gengar: Gen 8 Monotype (Smogon) › Sets › Revenge Killer | strategy"


def test_cut_smogon_set_stays_under_max_with_its_block():
    block = "- **Moves:** Shadow Ball · Sludge Bomb\n- **Item:** Choice Scarf"
    para = "Gengar is a strong revenge killer here and it outspeeds most of the tier with a Scarf. " * 2  # 174: over target
    body = "# Gengar (Smogon)\n\n## Sets\n\n### Revenge Killer\n\n" + block + "\n\n" + "\n\n".join([para.strip()] * 3)
    chunks, _ = run(body, title=None, doc_type="strategy", source="smogon", format="gen8monotype", path="strategy/gengar.md")
    assert len(chunks) > 1 and all(len(c["text"]) <= 200 for c in chunks)


def test_oversized_table_row_and_unbroken_paragraph_are_cut_under_max():
    long_row = "| Decor | " + "; ".join(f"Wallpaper number {i}" for i in range(40)) + " |"  # one row of about 800
    body = "# X\n\n## Items\n\n| Kind | Names |\n|---|---|\n| Short | one |\n" + long_row + "\n\n## Text\n\n" + "word " * 120
    chunks, _ = run(body)  # run() also checks that no line was lost
    assert all(len(c["text"]) <= 200 for c in chunks)
    assert all(c["text"].startswith("| Kind | Names |\n|---|---|") for c in chunks if c["heading_path"] == ["Items"])


def test_pokemon_dossier_drops_smogon_copy_and_pins_at_a_glance():
    body = ("# Garchomp\n\n## At a glance\n\n- **Types:** Dragon/Ground · **Abilities:** Sand Veil\n\n## Biology\n\n" + "It is a land shark Pokémon. " * 9
            + "\n\n## Trivia\n\n" + "It can fly at sonic speed. " * 9
            + "\n\n## Competitive strategy (Smogon, Gen 9)\n\nOU analysis text.")
    chunks, sections = chunk_doc(row(path="dossiers/pokemon/garchomp.md", doc_type="pokemon", title="Garchomp"), body, CFG)
    assert not any("OU analysis" in c["text"] for c in chunks)
    assert chunks[0]["kind"] == "root"
    bio = next(c for c in chunks if c["heading_path"] == ["Biology"])
    assert bio["root_id"] == "dossiers/pokemon/garchomp.md#root" and "Dragon/Ground" in {s["section_id"]: s for s in sections}[bio["root_id"]]["text"]


def test_generation_heading_narrows_gens_but_a_region_does_not():
    body = ("# X\n\n## Effect\n\n### Generation I\n\n" + "It hits every target for damage. " * 6
            + "\n\n### Kanto\n\n" + "It is found in the tall grass. " * 6
            + "\n\n### Generation V onwards\n\n" + "Its power was raised a little. " * 6)
    chunks, _ = run(body)
    by = {c["heading_path"][-1]: c for c in chunks}
    assert by["Generation I"]["gens"] == ["1"] and by["Generation I"]["games"] == ["red-blue", "yellow"]
    assert by["Kanto"]["gens"] == ["all"]
    assert by["Generation V onwards"]["gens"] == ["5", "6", "7", "8", "9"]
    assert by["Generation I"]["header"] == "X › Effect › Generation I | mechanic | Red/Blue, Yellow | Bulbapedia"


def test_parent_is_the_largest_section_under_the_cap():
    body = "# X\n\n## Small\n\n" + "One short paragraph here. " * 6 + "\n\n" + "Another short paragraph. " * 6 + "\n\n## Big\n\n" + "\n\n".join(
        "A paragraph of the big section. " * 5 for _ in range(4))
    chunks, sections = run(body)
    small = [c for c in chunks if c["heading_path"] == ["Small"]]
    assert len(small) == 2 and len({c["section_id"] for c in small}) == 1
    assert sections[small[0]["section_id"]]["text"].count("paragraph") == 12
    assert all(c["section_id"] is None for c in chunks if c["heading_path"] == ["Big"])  # over the cap: read neighbours


def test_tree_without_single_h1():
    assert tree("intro\n\n## A\n\ntext").level == 0

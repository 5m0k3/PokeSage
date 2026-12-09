"""Offline tests for the merge's logic (no data files needed)."""

from pokesage.merge.novelty import Index, sections
from pokesage.merge.structured import FormMap
from pokesage.merge.unstructured import DOSSIER_SOURCE, assemble, parse, use_of


def test_dossier_source_keeps_parentheses():
    # A cut-off URL ("Gear_Grind_(move") never matches the page, so the page a dossier replaces was kept twice.
    md = "[a](https://bulbapedia.bulbagarden.net/wiki/Gear_Grind_(move)), [b](https://bulbapedia.bulbagarden.net/wiki/Pal_Park)"
    assert DOSSIER_SOURCE.findall(md) == [
        "https://bulbapedia.bulbagarden.net/wiki/Gear_Grind_(move)",
        "https://bulbapedia.bulbagarden.net/wiki/Pal_Park",
    ]

BULBA = ("Drifloon is a dual-type Ghost/Flying Pokémon introduced in Generation IV. It evolves into Drifblim "
         "starting at level 28. Drifloon is known as the Balloon Pokémon and appears on Fridays at the Valley "
         "Windworks in Diamond and Pearl, where it floats near the entrance after the power plant is restored. ") * 2


def test_reworded_copy_is_known_and_new_facts_are_not():
    idx = Index()
    idx.add(BULBA)
    copied, _ = idx.score("It evolves into Drifblim starting at level 28. " + BULBA[:300])
    new, new_words = idx.score("Children who hold a Drifloon's string are said to vanish, and the Pokémon is "
                               "drawn to the smell of burning wood, gathering in large numbers around campfires on "
                               "cold autumn nights in the northern part of the Sinnoh region, far from any city.")
    assert copied > 0.5 and new < 0.5 and new_words >= 20


def test_sections_split_at_h2_and_long_h2_at_h3():
    body = "# Page\n\nIntro text.\n\n## Short\n\nA.\n\n## Long\n\n" + "### One\n\n" + "x " * 4000 + "\n\n### Two\n\nB."
    heads = [h for h, _ in sections(body)]
    assert heads == ["(intro)", "Short", "Long", "Long › One", "Long › Two"]
    kept = [s for s in sections(body) if s[0] == "Long › Two"]
    assert assemble(kept) == "## Long\n\n### Two\n\nB."   # the parent heading comes back once


def test_form_names_join_to_pokeapi_form_ids():
    pokemon = [{"pokemon_id": "6", "identifier": "charizard", "ndex": "6", "is_default": "1"},
               {"pokemon_id": "10034", "identifier": "charizard-mega-x", "ndex": "6", "is_default": "0"},
               {"pokemon_id": "678", "identifier": "meowstic-male", "ndex": "678", "is_default": "1"},
               {"pokemon_id": "10025", "identifier": "meowstic-female", "ndex": "678", "is_default": "0"},
               {"pokemon_id": "493", "identifier": "arceus", "ndex": "493", "is_default": "1"}]
    m = FormMap(pokemon)
    assert m.match("charizardmegax", "6", "Mega-X") == ("10034", "exact")
    assert m.match("meowsticf", "678", "F") == ("10025", "exact")
    assert m.match("arceusbug", "493", "Bug") == ("493", "species")   # type forms: the species' default row


def test_use_flag():
    assert use_of({"games": ["legends-za"]}, "Prose.") == "eval"
    assert use_of({}, "| a | b |\n|---|---|\n| 1 | 2 |\nOne line.") == "rag"
    assert use_of({"games": ["emerald"]}, "Prose.\n\nMore prose.") == "both"


def test_front_matter_round_trip():
    fields, body = parse('---\nsource: "fandom"\ngames:\n  - "x-y"\ngens:\n---\n# T\n')
    assert fields == {"source": "fandom", "games": ["x-y"], "gens": []} and body == "# T\n"


def test_review_extracts_tables_with_sections_and_pointers(tmp_path, monkeypatch):
    from pokesage.merge import review
    monkeypatch.setattr(review, "REFERENCE", tmp_path)
    rows = "\n".join(f"| Hat {i} | | Shop {i} |" for i in range(6))
    body = (f"# Clothes\n\nIntro.\n\n### Hats\n\n| Name | Pic | Location |\n|---|---|---|\n{rows}\n\n"
            f"### Glasses\n\n| Name | Pic | Location |\n|---|---|---|\n{rows}\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    r = review.apply([{"match": "games/*/customisation.md", "action": "extract_tables"}], "games/x-y/customisation.md", body)
    assert r.tables == ["games/x-y/customisation.csv"]
    assert r.body.count("> *Full table:") == 2 and '(section "Glasses")' in r.body and "| 1 | 2 |" in r.body
    lines = (tmp_path / "games/x-y/customisation.csv").read_text().splitlines()
    assert lines[0] == "section,Name,Location" and lines[1] == "Hats,Hat 0,Shop 0" and len(lines) == 13


def test_review_drop_names_only_and_prose_only():
    from pokesage.merge import review
    rules = [{"match": "games/*/movesetchange.md", "action": "drop"},
             {"match": "games/sword-shield/hometm.md", "action": "names_only", "rename": "excludedpokemon", "title": "Not in the game"},
             {"match": "mechanics/easy-chat-system.md", "action": "prose_only"}]
    assert review.apply(rules, "games/x-y/movesetchange.md", "x").path is None
    r = review.apply(rules, "games/sword-shield/hometm.md", "# Old\n\nIntro.\n\nWeedle**#013 Weedle**\n\n| TM# |\n|---|\n| TM82 |")
    assert r.path == "games/sword-shield/excludedpokemon.md" and r.body == "# Not in the game\n\nIntro.\n\n- #013 Weedle"
    assert review.apply(rules, "mechanics/easy-chat-system.md", "## Words\n\nText.\n- · ROCK\n| a |").body == "## Words\n\nText."
    assert review.apply(rules, "games/x-y/other.md", "same").body == "same"


def test_tm_numbers_match_across_formats():
    from pokesage.merge.structured import tm_number
    assert tm_number("TM01") == tm_number("TM001") == tm_number("tm1") == ("TM", 1)
    assert tm_number("HM05") == ("HM", 5) and tm_number("TR12") == ("TR", 12)


def test_review_section_actions_and_dialogue():
    from pokesage.merge.review import DIALOGUE, drop_sections, drop_tables
    big = "\n".join(["| A | B |", "|---|---|"] + [f"| {i} | x |" for i in range(25)])
    body = f"# T\n\n## Pokémon\n\n### Pure\n\n{big}\n\n## Battle\n\n{big}\n\n## Pokémon 2\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    out = drop_tables(body, 20, {"Pokémon"})
    assert out.count("| 24 | x |") == 1 and "| 1 | 2 |" in out   # only the table under "Pokémon" (via "### Pure")
    md = "# T\n\n## Keep\n\nA.\n\n## Version history\n\n### iOS\n\nB.\n\n## Trivia\n\nC."
    assert drop_sections(md, {"Version history"}) == "# T\n\n## Keep\n\nA.\n\n## Trivia\n\nC."
    show = 'The Fan Club has a show.\n- (if nicknamed)\n  - *"We are the Fan Club!"*\n <four words>\n(one of the following)\nEnd.'
    assert DIALOGUE.sub("", show) == "The Fan Club has a show.\nEnd."


def test_game_ids_map_every_spelling_to_one_id():
    from pokesage.kb.games import game_ids
    assert game_ids("Scarlet: The Teal Mask/Violet: The Teal Mask") == (["scarlet-violet"], ["the-teal-mask"])
    assert game_ids("Sword") == (["sword-shield"], [])
    assert game_ids("Gold, Silver and Crystal") == (["gold-silver", "crystal"], [])
    assert game_ids("Let’s Go, Pikachu!/Let’s Go, Eevee!") == (["lets-go-pikachu-lets-go-eevee"], [])
    assert game_ids("the-isle-of-armor") == (["sword-shield"], ["the-isle-of-armor"])
    assert game_ids(["Sevii", "Underwater", "XD"]) == ([], [])   # infobox junk and out-of-scope games


def test_mentions_and_the_all_unknown_sentinels():
    from pokesage.kb.games import fill, finish, mentions
    games, gens = mentions("Dynamax was introduced in Generation VIII, in Sword and Shield. A Moon Stone is red.")
    assert finish(fill(games, gens), gens) == {"games": ["sword-shield"], "gens": ["8"], "regions": ["galar"]}
    _, gens = mentions("From Generation I to Generation III, and Gen VI onward")
    assert gens == ["1", "2", "3", "6", "7", "8", "9"]
    assert finish([], [str(g) for g in range(1, 10)])["gens"] == ["all"]
    assert finish([], []) == {"games": ["unknown"], "gens": ["unknown"], "regions": ["unknown"]}
    assert mentions("introduced in B2W2")[0] == ["black-2-white-2"] and mentions("an sv cut")[0] == []


def test_smogon_formats_and_exclude_rules():
    from pokesage.kb.games import smogon_games
    from pokesage.merge.metadata import excluded, rag_as
    assert smogon_games("gen4ou") == (["diamond-pearl", "platinum", "heartgold-soulsilver"], ["4"])
    assert smogon_games("gen8bdspou") == (["brilliant-diamond-shining-pearl"], ["8"])
    rules = [{"match": "strategy/smogon/teams/*", "action": "exclude"},
             {"match": "strategy/smogon/analyses/gen[1-7]/*", "action": "exclude"}]
    assert excluded(rules, "strategy/smogon/analyses/gen7/ou/x.md") and excluded(rules, "strategy/smogon/teams/gen9ou.md")
    assert not excluded(rules, "strategy/smogon/analyses/gen8/ou/x.md")
    assert rag_as("exclude", "text") == "none" and rag_as("rag", "| a |\n| b |") == "table" and rag_as("both", "x") == "chunks"


def test_structured_game_columns_are_standardised():
    from pokesage.merge.structured import format_gen, standard_columns
    row = standard_columns([{"game": "Sword: The Isle of Armor", "gen": "8"}])[0]
    assert row == {"games": "sword-shield", "game_names": "Sword: The Isle of Armor", "dlc": "the-isle-of-armor", "gen": "8"}
    assert standard_columns([{"generation": "4"}]) == [{"introduced_gen": "4"}]
    assert format_gen("gen9ou") == "9" and format_gen("champions-vgc") == "9"


def test_dlc_from_content_needs_the_parent_game():
    from pokesage.kb.games import dlc_mentions
    assert dlc_mentions("New areas appear in the Mega Dimension.", ["legends-za"]) == ["mega-dimension"]
    assert dlc_mentions("Kubfu trains at the Master Dojo.", ["sword-shield"]) == ["the-isle-of-armor"]
    assert dlc_mentions("The Hidden Treasure of Area Zero", ["scarlet-violet"]) == ["the-teal-mask", "the-indigo-disk"]
    assert dlc_mentions("A Crown Tundra mention", ["diamond-pearl"]) == []   # not that DLC's game
    assert dlc_mentions("Ogerpon", ["all"]) == ["the-teal-mask"]


def test_formula_dossiers_are_rag_only():
    # dossiers/formula/*.md are a lookup for the agent and tools, never fine-tuning data.
    assert use_of({"kind": "formula"}, "## Damage\n\nDamage = ...") == "rag"
    assert use_of({"doc_type": "formula"}, "## Damage\n\nDamage = ...") == "rag"  # after the metadata pass
    assert use_of({"kind": "move"}, "## Effect\n\nProse.\n\nMore prose.") == "both"

def test_known_words_ignore_front_matter(tmp_path):
    from pokesage.merge.unstructured import known_words
    bare, tagged = tmp_path / "a.md", tmp_path / "b.md"
    bare.write_text("---\nkind: ability\n---\n\n# Zekrom\n\nZekrom is Dragon/Electric.\n", encoding="utf-8")
    tagged.write_text('---\ntitle: "Zekrom"\ntopics:\n  - "trivia"\n  - "lore"\ngames:\n  - "black-white"\n---\n\n'
                      "# Zekrom\n\nZekrom is Dragon/Electric.\n", encoding="utf-8")
    assert known_words(bare) == known_words(tagged)  # the merge's dedupe can't depend on the metadata pass


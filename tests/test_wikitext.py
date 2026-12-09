"""Wikitext -> Markdown for the entity dossiers: section filtering and template rendering.

Each case is a pattern copied from a real Bulbapedia page.
"""

from pokesage.kb.dossiers import history
from pokesage.kb.wikitext import select_sections, to_markdown

PAGE = """{{Pokémon Infobox|name=Charizard|ndex=0006}}
'''Charizard''' is a dual-type {{2t|Fire|Flying}} Pokémon. It evolves from {{p|Charmeleon}}.
==Biology==
Charizard is a {{wp|dragon|draconic}} Pokémon.
===Forms===
=====Mega Charizard X=====
Black and blue.
==Game data==
===Game locations===
{{Availability/Gen|gen=I}}
{{Availability/Entry2|v=Red|v2=Blue|area=[[Evolution|Evolve]] {{p|Charmeleon}}}}
{{Availability/Entry1/None|v=Colosseum}}
|}
===Learnset===
{{learnlist/levelh}} huge table
===Evolution data===
{{Evobox-2|name1=Charmeleon|evo1={{color2|000|Level|Level 36}}|name2=Charizard}}
==In animation==
Ash's Charizard.
==Trivia==
* Shares base stats with Typhlosion.
** Same distribution.
"""


def test_select_sections_keeps_lead_and_drops_nested():
    kept = select_sections(PAGE, {"biology", "game data", "trivia"}, {"learnset"}, lead=True)
    assert "In animation" not in kept and "Ash's" not in kept  # dropped H2
    assert "huge table" not in kept  # dropped H3 inside a kept H2
    assert "Mega Charizard X" in kept  # 5-level heading inside Biology survives
    assert kept.startswith("{{Pokémon Infobox")  # the lead (text before the first heading)


def test_render_templates_links_lists():
    md = to_markdown(select_sections(PAGE, {"biology", "game data", "trivia"}, {"learnset"}, lead=True))
    assert "**Charizard** is a dual-type Fire/Flying Pokémon. It evolves from Charmeleon." in md
    assert "Infobox" not in md and "ndex" not in md  # infobox dropped
    assert "Charizard is a draconic Pokémon." in md  # {{wp|dragon|draconic}} -> display text
    assert "- Red, Blue: Evolve Charmeleon" in md  # [[target|text]] + availability renderer
    assert "- Colosseum: not available" in md
    assert "Evolution:" not in md and "\x03EVOLUTION\x03" in md  # charts become a marker; the builder fills it from PokeAPI
    assert "## Biology" in md and "##### Mega Charizard X" in md  # headings, not numbered lists
    assert "- Shares base stats with Typhlosion.\n  - Same distribution." in md  # nested wiki list
    assert "|}" not in md  # leftover table syntax removed


def test_party_and_bare_table_rows():
    wt = """{{Party|class=Champion|name=Cynthia|location=Pokémon League|game=DP|prize={{PDollar}}13200}}
{{Pokémon|pokemon=Garchomp|level=66|type1=Dragon|type2=Ground|ability=Sand Veil|held=Sitrus Berry|move1=Dragon Rush|move2=Earthquake}}
{{ItemAvailability/head|items}}
|-
| {{gameabbrev4|DPPt}}
| [[Celestic Town]]
|
|}"""
    md = to_markdown(wt)
    assert "**Champion Cynthia** at Pokémon League (DP) · prize ₽13200" in md
    assert "- Garchomp Lv. 66 (Dragon/Ground) · Ability: Sand Veil · Item: Sitrus Berry · Moves: Dragon Rush, Earthquake" in md
    assert "- DPPt · Celestic Town" in md


def test_history_collapses_runs_and_gaps():
    rows = [(1, "a"), (2, "a"), (3, "b"), (5, "b")]  # gen 4 missing: not merged across the gap
    assert history(rows) == [("Gen 1–2", "a"), ("Gen 3", "b"), ("Gen 5", "b")]


# --- regressions from the 2026-10-22 dossier review -------------------------------------

def test_every_base_stats_spelling_renders():
    # Altaria's Mega form used "Base Stats", Flaaffy/Elgyem/Hydreigon/Kyurem "BaseStats": all were dropped.
    for name in ("Stats", "BaseStats", "Base Stats", "Base stats", "BaseStats with RBY", "Stats/PE"):
        md = to_markdown("{{%s|HP=75|Attack=110|Defense=110|SpAtk=110|SpDef=105|Speed=80}}" % name)
        assert md == "Base stats: HP 75 · Atk 110 · Def 110 · SpA 110 · SpD 105 · Spe 80", name


def test_type_effectiveness_groups_by_multiplier():
    md = to_markdown("{{TypeEffectiveness|type1=Dragon|type2=Flying|Ice=400|Dragon=200|Fire=50|Grass=25|Ground=0|Normal=100}}")
    assert md.splitlines() == ["- Takes 4× from: Ice", "- Takes 2× from: Dragon", "- Takes 0.5× from: Fire",
                               "- Takes 0.25× from: Grass", "- Takes 0× (immune) from: Ground"]


def test_site_navigation_is_removed():
    wt = ("Corsola evolves into Cursola. (For specifics on this Pokémon's Evolution in the games, refer to "
          "[[Corsola (Pokémon)#Evolution data|Game data&#x2192;Evolution data]].) Other text "
          "(Refer to [[#Form data|Game data→Form data]] for more details.) end (see table below).")
    md = to_markdown(wt, page_title="Corsola (Pokémon)")
    assert md == "Corsola evolves into Cursola. Other text end."


def test_infobox_facts_per_form():
    from pokesage.kb.dossiers import infobox_facts
    box = ("{{Pokémon Infobox|name=Darmanitan|forme=4|form1=Standard Mode|form2=Zen Mode|form3=Galarian Form|"
           "form4=Galarian Form/Zen Mode|height-m=1.3|height-m2=1.3|height-m3=1.7|height-m4=1.7|weight-kg=92.9|"
           "weight-kg2=92.9|weight-kg3=120.0|weight-kg4=120.0|gendercode=127|catchrate=60}}")
    facts = infobox_facts(box)
    assert "- **Gender ratio:** 50% male, 50% female" in facts and "- **Catch rate:** 60" in facts
    assert "- **Height:** Standard Mode: 1.3 m; Zen Mode: 1.3 m; Galarian Form: 1.7 m; Galarian Form/Zen Mode: 1.7 m" in facts
    # One value shared by every form is written once.
    assert "- **Height:** 0.3 m" in infobox_facts("{{Pokémon Infobox|name=Magnemite|height-m=0.3|gendercode=255}}")
    assert "- **Gender ratio:** genderless" in infobox_facts("{{Pokémon Infobox|name=Magnemite|height-m=0.3|gendercode=255}}")


# --- complex evolution / form charts -------------------------------------------------------

def test_first_row_without_leading_row_marker_is_kept():
    # Cells before the first "|-" are an implicit row; dropping them once lost Necrozma's main forms.
    md = to_markdown('{| class="x"\n| Necrozma\n| ↔\n| Dusk Mane Necrozma\n|-\n| a || b || c\n|}')
    assert md.splitlines()[0] == "| Necrozma | ↔ | Dusk Mane Necrozma |"


def test_matrix_keeps_columns_rowspan_and_colspan():
    wt = ('{|\n! Lv.\n! Single Strike\n! Rapid Strike\n|-\n| rowspan="2" | 1\n| Sucker Punch\n| Aqua Jet\n'
          '|-\n| colspan="2" | Rock Smash\n|-\n| Evo.\n| {{mcolor|Wicked Blow|{{dark color dark}}}}\n| \n|}')
    rows = to_markdown(wt).splitlines()
    assert rows[2] == "| 1 | Sucker Punch | Aqua Jet |"
    assert rows[3] == "| 1 | Rock Smash | Rock Smash |"  # rowspan carried down, colspan repeated
    assert rows[4] == "| Evo. | Wicked Blow | |"  # empty 2nd param + colour skipped; empty cell kept


def test_image_grid_collapses_to_label_lists():
    wt = "{|\n|\n| [[File:a.png]]<br>Vanilla Cream\n| [[File:b.png]]<br>Ruby Cream\n|-\n| Strawberry<br>Sweet\n| [[File:c.png]]\n| [[File:d.png]]\n|}"
    assert to_markdown(wt) == "- Vanilla Cream; Ruby Cream\n- Strawberry Sweet"


def test_evolution_charts_and_arrow_drawings_removed():
    wt = ('<div>↖</div>\n<div>↓</div>\n{{Evobox/Setup|133Eevee|Eevee|Normal}}\n'
          '{|\n| {{bag/s|Water Stone|SV}}<br>{{color2|000|Water Stone}}<br>↓\n|-\n| {{Evobox/Setup|134Vaporeon|Vaporeon}}\n|}')
    md = to_markdown(wt)
    assert "↓" not in md and "↖" not in md and "Water Stone" not in md and md.count("\x03EVOLUTION\x03") == 2


def test_evolution_family_from_pokeapi():
    from pathlib import Path
    from pokesage.ingest.spotcheck import latest_snapshot
    import pytest
    try:
        csv_dir = latest_snapshot("pokeapi") / "csv"
    except (SystemExit, FileNotFoundError):
        pytest.skip("no PokeAPI snapshot on disk")
    if not (csv_dir / "pokemon_species.csv").exists():  # manifests are committed, the raw csv is not (also absent from the GPU bundle)
        pytest.skip("no PokeAPI csv on disk")
    from pokesage.kb.evolution import Evolutions
    e = Evolutions(Path(csv_dir))
    ids = {v: k for k, v in e.species_name.items()}
    eevee = "\n".join(e.family(ids["Eevee"]))
    assert "- Eevee → Vaporeon: use a Water Stone" in eevee
    assert "use an Ice Stone [Sword/Shield]" in eevee and "near the special rock in Eterna Forest [Diamond/Pearl]" in eevee
    assert "- Kirlia → Gallade: use a Dawn Stone (male only)" in e.family(ids["Gallade"])
    assert e.family(ids["Necrozma"]) == ["- Necrozma does not evolve."]
    tox = "\n".join(e.family(ids["Toxtricity"]))
    assert "Amped Toxtricity: level 30 with a nature of Adamant" in tox and "Low Key Toxtricity" in tox


# --- trainer dossiers ------------------------------------------------------------------------

def test_trainer_profile_tags_roles_and_media_filter():
    from pokesage.kb.dossiers import trainer_profile
    wt = ("''\"Gio\" redirects here. For others, see [[Gio]].\n----\n"  # unclosed '' wraps the rest of the page
          "{{Character Infobox|gender=Male|eyes=Black|hometown=[[Viridian City]]<br>[[Pallet Town]] <small>([[Pokémon Adventures]])</small>"
          "|relatives={{ga|Silver}} (son)}}\n{{Character Infobox/Game|gen={{gen|I}}, {{gen|III}}|games={{v2|Yellow}}}}\n"
          "{{Character Infobox/Team|member=[[Team Rocket]]|rank=Boss}}\n"
          "{{Character Infobox/Team|member=[[Indigo League]]|rank=[[Gym Leader]]|domain=[[Viridian Gym]]|reward={{badge|Earth}}|specialty={{t|Ground}} types}}")
    p = trainer_profile(wt)
    assert "- **Hometown:** Viridian City" in p  # the manga's hometown dropped
    assert "- **Relatives:** Silver (son)" in p and "- **Generation:** Generation I, Generation III" in p
    assert "- **Member of:** Team Rocket; Indigo League" in p
    assert "- **Rank:** Boss (Team Rocket); Gym Leader (Indigo League)" in p  # each rank stays with its team
    assert "- **Leader of:** Viridian Gym" in p and "- **Badge:** Earth Badge" in p and "- **Specializes in:** Ground types" in p


def test_trainer_sections_drop_fame_checker_and_match_call():
    from pokesage.kb.dossiers import SPECS
    wt = ("Intro.\n==In the core series games==\nRole.\n===[[Fame Checker]]===\nRumour.\n"
          "==={{DL|PokéNav|Trainer's Eyes}}/{{DL|PokéNav|Match Call}}===\nCall.\n==In animation==\nAnime.\n==Trivia==\n* Fact.")
    spec = SPECS["trainer"]
    md = to_markdown(select_sections(wt, spec["keep"], spec["drop"], lead=True))
    assert "Role." in md and "Fact." in md
    assert "Rumour." not in md and "Call." not in md and "Anime." not in md


def test_footnote_tooltip_keeps_its_text():
    assert to_markdown("Black{{tt|*|Generation I}}, Brown{{tt|*|Generation III onwards}}") == \
        "Black (Generation I), Brown (Generation III onwards)"


def test_word_superscripts_become_qualifiers():
    assert to_markdown("Restores 12.5%<sup>Gen. IV-VI</sup>/50%<sup>Gen VII</sup> of HP") == "Restores 12.5% (Gen. IV-VI)/50% (Gen VII) of HP"


def test_media_trivia_dropped_with_children():
    from pokesage.kb.dossiers import drop_media_trivia
    body = ("x\n\n## Trivia\n\n- Ash did not have a 3-on-3 battle with her.\n  - She is also the only one to use Medicham.\n"
            "- All her Pokémon in Diamond and Pearl have gender differences.\n\n## Names\n\n- y")
    out = drop_media_trivia(body)
    assert "Ash" not in out and "only one to use" not in out  # the child goes with its anime parent
    assert "gender differences" in out and "## Names" in out and out.startswith("x")
    assert drop_media_trivia("no trivia here") == "no trivia here"

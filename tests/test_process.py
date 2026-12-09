"""Offline tests for the processors' parsing logic (no data files needed)."""

from pokesage.kb.expand import Expander, flatten_nested_tables, parse, tidy_tables
from pokesage.process.common import repair
from pokesage.process.htmlmd import to_markdown as html_md
from pokesage.process.pokeapi import flavor, past_value


# ------------------------------------------------------------------ template expander
def test_parse_template_around_parameter():
    # "{{{{{type1|normal}}} color light}}" is a template whose name contains a parameter
    assert parse("{{{{{type1|normal}}} color light}}") == [("tpl", [[("arg", [["type1"], ["normal"]]), " color light"]])]


def test_parser_functions_and_defaults():
    ex = Expander({"t": "{{#switch: {{{1}}}|a|b=AB|c=C|#default=D}}/{{#ifeq: {{{2|01}}}|1|num|no}}/{{{3|dflt}}}"})
    assert ex.expand("{{t|a}}") == "AB/num/dflt"      # fall-through case, numeric #ifeq, parameter default
    assert ex.expand("{{t|zz|2|x}}") == "D/no/x"


def test_version_flag_not_found_prints_nothing():
    # Catch/entry: yes = a linked letter on a coloured cell; no = a greyed letter (colour is the only difference)
    ex = Expander({"e": "{{#ifeq: {{{1|no}}}|yes|[[Red|<span>R</span>]]|<span style=\"color:#f00\">R</span>}}"})
    assert ex.expand("{{e|yes}}") == "[[Red|<span>R</span>]]"
    assert ex.expand("{{e|no}}") == ""


def test_closing_braces_inside_a_link_are_text():
    # MediaWiki treats "}}" inside [[...]] as text; Trainerentry/Pokémon relies on it
    ex = Expander({"s": "{{#ifeq: {{{1|no}}}|yes|[[Shadow|<span style=\"color:#FFF}};\">Shadow</span>]]}}end"})
    assert ex.expand("{{s|no}}") == "end"


def test_nested_cell_table_is_flattened():
    w = "{|\n|-\n| \n{|\n! sprite\n| [[Pidgey]]\n|}\n| R\n|}"
    out = flatten_nested_tables(w)
    assert "sprite [[Pidgey]]" in out and out.count("{|") == 1


def test_tidy_tables_caption_two_row_header_and_merge():
    md = "\n".join([
        "| HGSS | HGSS | HGSS | HGSS |", "|---|---|---|---|",
        "| Pokémon | Level | Rate | Rate |",
        "| Pokémon | Level | Day | Night |",
        "| Pidgey | 3 | 20% | 0% |",
        "| Surfing | Surfing | Surfing | Surfing |",
        "| Magikarp | 5 | 100% | 100% |"])
    out = tidy_tables(md)
    assert "**HGSS**" in out and "**Surfing**" in out
    assert "| Pokémon | Level | Day | Night |" in out and "| Pidgey | 3 | 20% | 0% |" in out
    trainers = tidy_tables("| Trainer | Pokémon |\n|---|---|\n| Joey | Rattata Lv. 4 |\n| Joey | Pidgey Lv. 3 |")
    assert "| Joey | Rattata Lv. 4; Pidgey Lv. 3 |" in trainers


# ------------------------------------------------------------------ HTML (Serebii, Smogon)
def test_html_table_icons_labels_and_bold_headers():
    html = """<table class="dextable">
      <tr><td class="fooevo">Pic</td><td class="fooevo"><b>30%</b></td><td class="fooevo">Type</td><td class="fooevo">Location</td></tr>
      <tr><td><img src="/pokedex-sv/icon/025.png"></td><td>Pikachu</td><td><img src="/pokedex-bw/type/electric.gif"></td>
          <td><br /><b>Shop</b><br /><a href="x">Vernal Avenue</a></td></tr>
      <tr><td><img src="/pokedex-sv/icon/026.png"></td><td>Raichu</td><td><img src="/pokedex-bw/type/electric.gif"></td>
          <td><b>Attacks</b>:<br />Thunder<br />Spark</td></tr></table>"""
    md = html_md(html, icon_name=lambda src: "")
    assert "| 30% | Type | Location |" in md                     # bold-only header kept, picture column dropped
    assert "| Pikachu | Electric | Shop: Vernal Avenue |" in md   # type icon decoded, label joined
    assert "Attacks: Thunder, Spark" in md


def test_layout_table_with_prose_is_written_as_blocks():
    md = html_md('<table><tr><td><b>Honey</b><p>Spread it on a tree.</p></td><td><img src="a.png"></td></tr></table>')
    assert "Spread it on a tree." in md and "|" not in md


def test_repair_mixed_encodings():
    assert repair("PokÃ©mon")[0] == "Pokémon"                      # UTF-8 read as Latin-1
    assert repair("packâ€”but")[0] == "pack—but"    # UTF-8 read as Windows-1252
    assert repair("it\x92s")[0] == "it’s"                          # a lone Windows-1252 byte


# ------------------------------------------------------------------ PokeAPI history rules
def test_past_value_means_last_generation_with_old_value():
    past = {5: "80"}  # Butterfree Sp. Atk: 80 up to Gen 5, then 90
    assert [past_value(past, "90", g) for g in (1, 5, 6, 9)] == ["80", "80", "90", "90"]
    assert past_value({1: "65", 4: "70"}, "75", 3) == "70"


def test_flavor_text_soft_hyphen_and_page_breaks():
    assert flavor("Spits fire that\nis hot\x0cKnown to cause\nfor\xad\nest fires.") == "Spits fire that is hot Known to cause forest fires."


# ------------------------------------------------------------------ StrategyWiki Lua mirrors
def test_strategywiki_wild_and_fishing_rows():
    import mwparserfromhell

    from pokesage.process.strategywiki import Renderers
    r = Renderers.__new__(Renderers)
    r.mon = {16: "Pidgey", 129: "Magikarp"}
    t = mwparserfromhell.parse("{{Pokemon/Wild row|HGSS|Time|016|3-5|30|20|}}").filter_templates()[0]
    assert r.one(t).split("\n")[2:] == ["| ", "| Pidgey", "| 3-5", "| 30% || 20% || -", ""]
    f = mwparserfromhell.parse("{{Pokemon/Fishing row|HGSS|129|10|60,50,40|0}}").filter_templates()[0]
    assert "| Morn: 60%, Day: 50%, Night: 40% || -" in r.one(f)


def test_icon_only_header_row_keeps_rowspans_aligned():
    # Row 2 of the header is all icons (renders empty). Dropping it before the rowspans were laid out
    # shifted every data row by one column (Fandom Route 9, Black 2/White 2).
    from pokesage.kb.wikitext import to_markdown
    w = ('{|\n! rowspan="2" | Pokémon\n! colspan="2" | Rate\n! rowspan="2" | How\n|-\n! [[File:Spring.png]]\n! [[File:Summer.png]]\n'
         '|-\n| Minccino\n| 30%\n| 20%\n| Grass\n|}')
    md = to_markdown(w)
    assert "| Minccino | 30% | 20% | Grass |" in md


# ------------------------------------------------------------------ location fixes (round 2)
def test_shop_items_opened_mid_line_become_a_list():
    from pokesage.kb.tables import WikiTables
    from pokesage.kb.wikitext import to_markdown
    shopitem = ('<includeonly>{| class="roundy"\n|-\n| rowspan="2" | [[File:Bag {{{1}}} Sprite.png|{{{1}}}]]\n'
                '| [[{{{1}}}]]{{#if:{{{note|}}}|{{{note}}}}}\n|-\n| {{PDollar}}{{{2|0}}}\n|}</includeonly>')
    wt = WikiTables({"Template:Shop": "{| \n! {{{1|Left clerk}}}", "Template:Shoprow": "|-\n| {{{1|}}}\n| {{{2|}}}",
                     "Template:Shopfooter": "|}", "Template:Shopitem": shopitem})
    md = wt.finish(to_markdown(wt.prepare("{{shop|Upper cashier}}\n{{shoprow|{{shopitem|Potion|300}}|"
                                          "{{shopitem|Ultra Ball|1200|note=<sup>5 Badges</sup>}}}}\n{{shopfooter}}")))
    assert "**Upper cashier**" in md and "- Potion ₽300" in md and "- Ultra Ball (5 Badges) ₽1200" in md
    assert "rowspan" not in md and "{|" not in md


def _page(title, cats, wikitext="Lead."):
    return {"title": title, "categories": cats, "wikitext": wikitext}


def test_location_scope_rules():
    from pokesage.kb.locations import classify
    assert classify(_page("Celadon City", ["Pokémon Pinball locations", "FireRed and LeafGreen locations"]))[0] == "location"
    assert classify(_page("Meteor Village", ["Manga locations", "Hoenn locations"]))[:2] == ("location", "in-scope region")
    assert classify(_page("Bleak Beach", ["Pokémon Pokopia", "Locations"]))[:2] == ("drop", "spin-off game")
    assert classify(_page("Aurora", ["Ransei locations", "Locations"]))[0] == "drop"
    assert classify(_page("Fog", ["Obstacles", "Weather conditions"]))[0] == "concept"
    assert classify(_page("Amity Meadow (Pokéwalker)", ["Locations", "Pokéwalker Routes"]))[0] == "location"
    assert classify(_page("List of locations by index number in Generation I", ["Lists of locations"]))[0] == "drop"
    assert classify(_page("List of routes", ["Lists of locations"]))[0] == "reference"
    assert classify(_page("Frontier", ["Cities", "Locations", "Pokémon Champions"]))[0] == "drop"


def test_slug_folds_accents():
    from pokesage.process.common import slug
    assert [slug(x) for x in ("Énergie", "Flabébé", "Nidoran♀", "Pokétch Company")] == ["energie", "flabebe", "nidoran-f", "poketch-company"]


def test_weather_infobox_is_not_a_place():
    from pokesage.kb.locations import classify
    fog = _page("Fog", ["Obstacles", "Weather conditions"], "{{WeatherInfobox|name=Fog}} Fog appears in Sinnoh and Galar in Pokémon Platinum.")
    assert classify(fog)[0] == "concept"


def test_template_output_starting_a_table_begins_on_a_new_line():
    # MediaWiki rule: "...spawn Lapras.{{Catch/header}}" puts the table on its own line
    assert Expander({"h": "{|\n! Pokémon\n|}"}).expand("Lapras.{{h}}") == "Lapras.\n{|\n! Pokémon\n|}"


def test_unclosed_table_is_closed_at_the_next_heading():
    from pokesage.kb.tables import close_tables
    assert close_tables("{|\n| a\n==Next==\ntext") == "{|\n| a\n|}\n==Next==\ntext"
    assert close_tables("{|\n| a\n|}\n{|\n| b") == "{|\n| a\n|}\n{|\n| b\n|}"


def test_tm_template_keeps_its_number():
    from pokesage.kb.wikitext import to_markdown
    assert to_markdown("Find {{TM|12|Water Gun}} here.") == "Find TM12 Water Gun here."


def test_heading_followed_by_a_comment_is_still_a_heading():
    from pokesage.kb.wikitext import select_sections
    w = "Lead.\n==Keep==\nA\n==In the spin-off games==<!--\n===Old===-->\nB\n==Trivia==\nC"
    assert select_sections(w, {"keep", "trivia"}) == "==Keep==\nA\n==Trivia==\nC"


def test_bulbapedia_spin_off_mechanics_are_skipped():
    from pokesage.process.bulbapedia import skip_reason
    assert skip_reason(_page("6★ EX", ["Game mechanics", "Pokémon Masters EX"], "")) == "spin-off only"
    assert skip_reason(_page("Mega Evolution", ["Game mechanics", "Pokémon Champions", "Pokémon Legends: Z-A"], "")) == ""
    assert skip_reason(_page("Pokémon availability (Let's Go, Pikachu! and Let's Go, Eevee!)", ["Game mechanics"], "")) == ""
    assert skip_reason(_page("Raid Battle (GO)", ["Game mechanics", "Pokémon Sword and Shield"], "")) == "spin-off only"


def test_two_row_header_keeps_the_group_of_a_repeated_label():
    md = ("| Pokémon | Before Eternamax | Before Eternamax | After Eternamax | After Eternamax |\n|---|---|---|---|---|\n"
          "| Pokémon | Image | Height | Image | Height |\n| Eternatus | | 20.0 m | | 100.0 m |")
    assert tidy_tables(md).split("\n")[0] == "| Pokémon | Before Eternamax Height | After Eternamax Height |"


def test_collapsible_box_becomes_a_caption_over_its_table():
    from pokesage.kb.expand import unwrap_boxes
    w = ('{| class="expandable" style="x"\n|- align="center"\n! Trainers\n|-\n|\n'
         '{| class="expandable"\n|-\n! 1F\n|-\n|\n{|\n! Trainer\n|-\n| Grunt\n|}\n|}\n|}')
    assert unwrap_boxes(w) == "\n'''Trainers'''\n\n\n'''1F'''\n\n{|\n! Trainer\n|-\n| Grunt\n|}"
    data = '{| class="wikitable sortable expandable"\n! A !! B\n|-\n| 1 || 2\n|}'
    assert unwrap_boxes(data) == data  # a data table that only collapses stays a table


def test_box_keeps_template_parameters_on_their_own_lines():
    from pokesage.kb.expand import unwrap_boxes
    w = '{| class="expandable"\n|-\n! Items\n|-\n|\n{{itemlist|Tiny Mushroom|\n* hidden\n|E=yes}}\n|}'
    assert unwrap_boxes(w) == "\n'''Items'''\n\n{{itemlist|Tiny Mushroom|\n* hidden\n|E=yes}}"


# ------------------------------------------------------------------ Serebii HTML
def _serebii_md(html):
    from pokesage.process.htmlmd import to_markdown
    from pokesage.process.serebii import _is_head, main_html
    return to_markdown(main_html("<main>" + html + "</main>"), head=_is_head)


def test_linked_icon_cell_and_stacked_header():
    html = ('<table><tr><td class="fooevo" rowspan="2">Location</td><td class="fooevo" colspan="2">X</td>'
            '<td class="fooevo" colspan="2">Y</td></tr><tr><td class="fooevo">*4</td><td class="fooevo">*1</td>'
            '<td class="fooevo">*4</td><td class="fooevo">*1</td></tr><tr><td>Route 5</td>'
            + "".join(f'<td><a href="#"><img src="/pokedex-xy/icon/31{n}.png" alt="{p}" /></a></td>'
                      for n, p in ((1, "Plusle"), (2, "Minun"), (2, "Minun"), (1, "Plusle")))
            + "</tr><tr><td>Route 18</td>" + "".join(f"<td>{p}</td>" for p in ("Durant", "Heatmor", "Durant", "Heatmor"))
            + "</tr></table>")
    assert _serebii_md(html).split("\n") == ["| Location | X *4 | X *1 | Y *4 | Y *1 |", "|---|---|---|---|---|",
                                             "| Route 5 | Plusle | Minun | Minun | Plusle |",
                                             "| Route 18 | Durant | Heatmor | Durant | Heatmor |"]


def test_data_table_with_form_pictures_stays_a_table_and_japanese_goes():
    html = ('<table><tr><td class="fooevo">No.</td><td class="fooevo">Pic</td><td class="fooevo">Name</td></tr>'
            '<tr><td>#722</td><td>-</td><td>Rowlet<br />&#12514;&#12463;&#12525;&#12540;</td></tr>'
            '<tr><td>#745</td><td><table><tr><td>Midday</td><td>Midnight Form</td></tr></table></td><td>Lycanroc</td></tr>'
            '</table><aside id="rbar">Game Names</aside>')
    assert _serebii_md(html).split("\n") == ["| No. | Pic | Name |", "|---|---|---|", "| #722 | - | Rowlet |",
                                             "| #745 | Midday; Midnight Form | Lycanroc |"]


# ------------------------------------------------------------------ scope: English only, no Colosseum/XD
def test_english_only_removes_name_notes_and_cjk():
    from pokesage.process.scope import english_only
    assert english_only("**Charizard** (Japanese: **リザードン** *Lizardon*) is a Fire/Flying Pokémon.") == \
        "**Charizard** is a Fire/Flying Pokémon."
    assert english_only("| **Ace Trainer Rodolfo** **ショウイチ** *Shōichi* Reward: ₽3,600 | Lickitung ♂ Lv.60 |") == \
        "| **Ace Trainer Rodolfo** Reward: ₽3,600 | Lickitung ♂ Lv.60 |"
    assert english_only("## Team (by eric versusツ)\n\nStarmie") == "## Team (by eric versus)\n\nStarmie"
    assert english_only("Octolock traps. Its French name is Octoprise. It hurts.") == "Octolock traps. It hurts."


def test_english_only_drops_language_sections_columns_and_labels():
    from pokesage.process.scope import english_only
    md = ("## Names in other languages\n\n- **French**: Dracaufeu\n\n## Biology\n\n- **German:** Glurak\nText.\n\n"
          "| Name | Japanese Name | Price |\n|---|---|---|\n| Coat | チェック | ₽11,000 |")
    assert english_only(md) == "## Biology\n\nText.\n\n| Name | Price |\n|---|---|\n| Coat | ₽11,000 |"


def test_colosseum_xd_sections_rows_and_items_go():
    from pokesage.process.scope import english_only
    md = ("### Pokémon Colosseum\n\nShadow stuff.\n\n### Pokémon Emerald\n\n- XD: Cipher Key Lair (Shadow)\n"
          "- Emerald: Route 120\n- Added the Colosseum Mode to Pokémon Centers\n\n"
          "| Game | Location |\n|---|---|\n| XD | Gateon Port |\n| Emerald | Lilycove |")
    assert english_only(md) == ("### Pokémon Emerald\n\n- Emerald: Route 120\n- Added the Colosseum Mode to Pokémon Centers\n\n"
                                "| Game | Location |\n|---|---|\n| Emerald | Lilycove |")


def test_orre_only_keeps_pages_also_in_covered_regions():
    from pokesage.kb.locations import orre_only
    assert orre_only(["Locations", "Orre locations", "XD locations"])
    assert orre_only(["Generation III moves", "Shadow moves"])
    assert not orre_only(["Hoenn locations", "XD locations"])            # Herb Shop
    assert not orre_only(["Generation III moves", "XD tutor moves"])     # a real move with an XD tutor


# ------------------------------------------------------------------ aliases
def test_romaji_matches_showdown_spelling():
    from pokesage.kb.aliases import is_japanese, romaji, variants
    assert [romaji(k) for k in ("リザードン", "バンギラス", "ピカチュウ", "バニプッチ", "シャワーズ")] == \
        ["rizaadon", "bangirasu", "pikachuu", "baniputchi", "shawaazu"]
    assert romaji("チオンジェン", full_vowels=True) == "chionjien"
    jp = {"rizaadon", "bangirasu"}
    assert is_japanese("bangirasu", jp) and is_japanese("rizaadonx", jp) and not is_japanese("ttar", jp)
    assert variants("Flabébé") == ["Flabebe"] and variants("Nidoran♀") == ["Nidoran F"]
    assert variants("Farfetch'd") == ["Farfetchd"] and variants("Mr. Mime") == ["Mr Mime"]


def test_drop_empty_headings_cascades_and_strips_magic_words():
    from pokesage.process.scope import drop_empty_headings
    md = "# T\n\n__TOC__\n\n## Game data\n\n### Held items\n\n## Trivia\n\n- A fact.\n\n## Empty"
    assert drop_empty_headings(md) == "# T\n\n## Trivia\n\n- A fact.\n"


def test_wiki_table_with_list_cells_stays_a_table():
    from pokesage.kb.wikitext import to_markdown
    wt = ("{| class=\"roundtable\"\n|-\n! #\n! Request\n! Objectives\n|-\n| 001\n| '''A Big Ol' Bunnelby\n|\n"
          "* Head to the alleyway.\n* Talk to him\n|-\n| 002\n| '''Starmie'''\n|\n* Add a Starmie.\n|}")
    md = to_markdown(wt)
    assert "| 001 | **A Big Ol' Bunnelby** | Head to the alleyway. Talk to him |" in md
    assert "| 002 | **Starmie** | Add a Starmie. |" in md


def test_tera_raid_grid_becomes_one_row_per_pokemon(tmp_path):
    import csv
    from pokesage.process.serebii import tera_raids
    cell = lambda label, *v: f"<td><b>{label}</b><br />" + "<br />".join(v) + "</td>"  # noqa: E731
    html = ("<main><table class=\"trainer\"><tr><td colspan=\"2\"><h2>Paldea</h2></td></tr>"
            "<tr><td class=\"pkmn\"><img src=\"/a.png\"></td><td class=\"pkmn\"><img src=\"/b.png\"></td></tr>"
            "<tr><td class=\"pkmn\"><a>Raichu</a></td><td class=\"pkmn\"><a>Cloyster</a></td></tr>"
            f"<tr>{cell('Level', 'Lv. 75')}{cell('Level', 'Battle', 'Lv. 90', 'Catch', 'Lv. 75')}</tr>"
            f"<tr>{cell('Moves', 'Discharge', 'Charm', '<b>Additional Moves</b>', 'Thunder Wave')}{cell('Moves', 'Icicle Spear')}</tr>"
            "<tr><td><b>Item Drops</b>:<br /><table><tr><td><img src=\"/itemdex/sprites/rarecandy.png\"></td>"
            "<td>*1<br />3.77%</td></tr></table></td><td></td></tr></table></main>")
    assert tera_raids(tmp_path, {"/scarletviolet/teraraidbattles/5star.shtml": html}) == 2
    rows = list(csv.DictReader(open(tmp_path / "tables" / "sv_tera_raids.csv")))
    assert rows[0]["pokemon"] == "Raichu" and rows[0]["region"] == "Paldea" and rows[0]["stars"] == "5"
    assert rows[0]["moves"] == "Discharge; Charm" and rows[0]["additional_moves"] == "Thunder Wave"
    assert rows[0]["drops"].endswith("×1 (3.77%)") and rows[1]["level"] == "Battle Lv. 90; Catch Lv. 75"


def test_hidden_sort_keys_padleft_and_expr():
    from pokesage.kb.wikitext import to_markdown
    ex = Expander({"PP": '<span style="display:none" class="sortkey">{{padleft:{{{1}}}|3}}</span>{{{1}}} (max {{#expr: floor({{{1}}} * 1.6)}})'})
    assert ex.expand("{{PP|20}}").endswith(">020</span>20 (max 32)")
    assert to_markdown(ex.expand("{{PP|20}}")).strip() == "20 (max 32)"   # was "320 (max )"


def test_header_rowspan_stays_in_the_header():
    from pokesage.kb.wikitext import to_markdown
    md = to_markdown('{|\n! rowspan="2" | # \n! rowspan="2" | Name\n|-\n| 53\n| Lunchtime Mark\n|-\n| 54\n| Dusk Mark\n|}')
    assert "| 53 | Lunchtime Mark |" in md and "| 54 | Dusk Mark |" in md


def test_cell_templates_called_mid_row_become_cells():
    from pokesage.kb.tables import WikiTables
    from pokesage.kb.wikitext import to_markdown
    t = WikiTables({})
    wt = "{|\n! Move !! Type !! Cat !! Gen\n|-\n| Tackle |{{typetable|Normal}} {{statustable|Physical}}\n{{Gentable|I}}\n|}"
    assert "| Tackle | Normal | Physical | I |" in t.finish(to_markdown(t.prepare(wt)))


def test_one_row_icon_table_in_a_cell_keeps_the_table():
    html = ("<table><tr><th>Title</th><th>Pokémon</th><th>CP</th></tr>"
            "<tr><td>Mew Trainer</td><td><table><tr><td><img src='/icon/151.png'></td><td>Mew</td></tr></table></td><td>8,000+CP</td></tr>"
            "<tr><td>Ditto Trainer</td><td><table><tr><td>Ditto</td></tr></table></td><td>4,000+CP</td></tr></table>")
    assert "| Mew Trainer | Mew | 8,000+CP |" in html_md(html)


def test_move_mastery_grids_fold_into_the_move_row():
    from pokesage.process.serebii import move_mastery
    html = ('<table><tr><td class="fooevo">Name</td><td class="fooevo" colspan="6"> Effect </td></tr>'
            '<tr><td class="fooinfo">Absorb</td><td class="fooinfo">Drains HP.</td></tr>'
            '<tr><td class="fooinfo" colspan="4"> <table><tr><td class="fooevo" colspan="10">Speed Value</td></tr>'
            '<tr><td class="fooevo">Agile Speed</td><td class="fooevo">Std Speed</td></tr>'
            '<tr><td class="cen">0</td><td class="cen">5</td></tr></table> </td></tr></table>')
    assert "| Absorb | Drains HP. | Agile Speed 0; Std Speed 5 |" in html_md(move_mastery(html))


def test_two_row_header_with_a_wide_colspan_group_merges():
    md = ("| Pokémon | Levels | Alpha | Time | Time | Weather | Weather | Weather | Weather | Weather | Weather |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
          "| Pokémon | Levels | Alpha | Day | Night | Clear | Sun | Cloudy | Rain | Storm | Fog |\n"
          "| Pichu | 3-6 | 18-21 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |")
    out = tidy_tables(md)
    assert out.startswith("| Pokémon | Levels | Alpha | Day | Night | Clear |") and out.count("| Pokémon |") == 1


def test_regional_dex_rows_and_tm2_render_as_tables():
    from pokesage.kb.tables import WikiTables
    from pokesage.kb.wikitext import to_markdown
    t = WikiTables({})
    wt = ("{{rdexh|kitakami|kitakami|K}}\n{{rdex|18|0023|Ekans|1|Poison|gen=9}}\n"
          "{{rdex|116|0027|Sandshrew|2|Ice|Steel|form=-Alola|gen=9}}\n|}\n\n{{MSP/9|0261|Poochyena}} Poochyena Fang ×3")
    md = t.finish(to_markdown(t.prepare(wt)))
    assert "| 18 | 0023 | Ekans | Poison |" in md and "| 116 | 0027 | Sandshrew (Alola) | Ice/Steel |" in md
    assert "Poochyena Poochyena" not in md and "Poochyena Fang" in md
    assert "TM202" in to_markdown(t.prepare("{{TM2|202}}"))


def test_dlc_page_sections_become_content_rows():
    from pokesage.kb.overview import contents
    wt = ("The Teal Mask is the first part.\n==Features==\n===Characters===\n* [[Carmine]]\n===Pokémon===\n"
          "====New Pokémon and forms====\n{{p|Ogerpon}} debuts.\n====Returning Pokémon====\n{{rdexh|kitakami|kitakami|K}}\n"
          "{{rdex|18|0023|Ekans|1|Poison|gen=9}}\n|}\n===Moves===\n* {{m|Syrup Bomb}}\n===Items===\n====Key Items====\n"
          "* {{i|Teal Mask}} - with {{p|Ogerpon}}\n==Gallery==\n{{p|Pikachu}}")
    rows = contents({"title": "The Teal Mask", "wikitext": wt, "games": ["scarlet-violet"]})
    got = {(r[4], r[5]): r for r in rows}
    assert got[("pokemon", "Ogerpon")][6] == "new" and got[("pokemon", "Ogerpon")][1] == "the-teal-mask"
    assert got[("pokemon", "Ekans")][6] == "returning; regional #18"
    assert ("move", "Syrup Bomb") in got and got[("item", "Teal Mask")][6] == "key items"
    assert ("character", "Carmine") in got and ("pokemon", "Pikachu") not in got   # Gallery is skipped
    assert ("pokemon", "Ogerpon") in got and len([k for k in got if k == ("item", "Ogerpon")]) == 0
    assert contents({"title": "Ogerpon (game)", "wikitext": wt}) == []   # not a game or DLC page


def test_tidy_tables_keeps_bold_only_where_it_marks_something():
    quiz = ("| **Question** | A | B |\n|---|---|---|\n| Fairy weakness? | **Poison** | **Steel** |\n"
            "| Last Trainer? | Annetta | **Annette** |\n| Breakfast? | Curry | **Omelets** |")
    out = tidy_tables(quiz)
    assert "| Question | A | B |" in out  # a header is still styling
    assert "| Last Trainer? | Annetta | **Annette** |" in out and "| Fairy weakness? | **Poison** | **Steel** |" in out
    styled = "| Name | Lv |\n|---|---|\n| **Joey** | 4 |\n| **Ann** | 5 |"
    assert "| Joey | 4 |" in tidy_tables(styled)  # every cell of the column is bold: no information in it
    versions = "| Item | Where | Games |\n|---|---|---|\n| Potion | Cave | **R S** |\n| Ether | Lake | E |"
    assert "| Potion | Cave | R S |" in tidy_tables(versions)  # game codes are styling even when only some are bold
    subhead = "| A | B |\n|---|---|\n| **X** | **Y** |\n| 1 | 2 |\n| 3 | 4 |"
    assert "| X | Y |" in tidy_tables(subhead)  # a row bold throughout is a sub-header, not a mark

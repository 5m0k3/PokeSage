"""Move side tables read from Template:MoveInfobox's own rules, and variation navboxes."""

from pokesage.kb.movedata import MoveInfoboxRules, parse_switch, side_tables, variations

# Six range cells (2x3) in the template's own shape, plus a description switch and two availability rules.
CELL = '{{{{!}}}} style="background: #{{{{#switch: {{{{{{target|}}}}}}|{body}}}}}; {{{{roundy|3px}}}} border: 1px solid #000" {{{{!}}}} <small>{label}</small>\n'
TEMPLATE = "".join(CELL.format(body=b, label=l) for b, l in [
    ("all|adjacentfoes=ED1C24|any|anyadjacent=FFBF00|709AD1", "Opponent"),
    ("all|adjacentfoes=ED1C24|any|anyadjacent=FFBF00|709AD1", "Opponent"),
    ("all=ED1C24|any=FFBF00|709AD1", "Opponent"),
    ("all|self=ED1C24|709AD1", "Self"),
    ("any|anyadjacent=FFBF00|all=ED1C24|709AD1", "Ally"),
    ("any=FFBF00|all=ED1C24|709AD1", "Ally"),
]) + ("{{#switch: {{{target|}}}|anyadjacent=Normal: May affect anyone adjacent to the user|adjacentfoes=Many Others: "
      "Affects all adjacent opponents, but not allies|Unknown}}"
      "{{#switch: {{{tm1|no}}}|yes=*[[TM{{{tm#1}}}]] in [[Generation I]]<includeonly>[[Category:x]]</includeonly>}}"
      "{{#switch: {{{mtc|no}}}|yes=*[[Move Tutor]] in {{game|Crystal}}<includeonly>[[Category:y]]</includeonly>}}")


def test_switch_fall_through_and_default():
    assert parse_switch("a|b=X|c=Y|Z") == ({"a": "X", "b": "X", "c": "Y"}, "Z")


def test_range_grid_keeps_positions():
    rules = MoveInfoboxRules(TEMPLATE)
    lines = rules.range_lines("anyadjacent")
    assert lines[0] == "- **Target:** Normal: May affect anyone adjacent to the user"
    grid = [l for l in lines if l.startswith("| ")]
    assert grid == ["| Opponent | Opponent | Opponent |", "| may be targeted | may be targeted | not affected |",
                    "| Self | Ally | Ally |", "| not affected | may be targeted | not affected |"]
    assert [l for l in rules.range_lines("adjacentfoes") if l.startswith("| ")][1] == "| affected | affected | not affected |"


def test_battles_and_availability():
    out = "\n".join(side_tables({"touches": "no", "protect": "yes", "sound": "no", "gen": "I", "tm1": "yes",
                                 "tm#1": "13", "mtc": "yes", "target": "anyadjacent"}, MoveInfoboxRules(TEMPLATE)))
    assert "- Does not make contact\n- Affected by Protect" in out and "sound-based" not in out
    assert "- Introduced in Generation I\n- TM13 in Generation I\n- Move Tutor in Crystal" in out


def test_variations_split_by_category():
    nav = {"hyperbeam": "{{Variations|Hyper Beam|{{{1|normal}}}|physical={{mcolor|Giga Impact|{{normal color dark}}}} • "
                        "{{mcolor|Rock Wrecker|x}}|special={{mcolor|Hyper Beam|y}} • {{mcolor|Blast Burn|z}}}}"}
    assert variations("text {{Hyper Beam|Fire}}", nav) == [
        "## Variations of the move Hyper Beam", "", "- **Physical:** Giga Impact, Rock Wrecker",
        "- **Special:** Hyper Beam, Blast Burn", ""]

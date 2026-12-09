from pokesage.kb import formulas
from pokesage.kb.numbers import standardize_numbers


def test_section_keeps_subheadings_and_stops_at_a_sibling():
    body = "# Damage\n\n## In the core series games\n\n### Generation I\n\nA = 1\n\n#### Example\n\nB\n\n### Generation II\n\nC\n"
    (level, head, lines), = formulas.section(body, "Generation I")
    assert (level, head) == (3, "Generation I") and "B" in lines and "C" not in lines


def test_formula_line_gets_a_variables_table():
    lines = ["From Generation III onward:", "", r"HP = \left\lfloor Base \times 2 \right\rfloor + Level", "",
             "where", "- *Base* is the base stat.", "  - Shedinja ignores it.", "- *Level* is the level.", "",
             "Prose that is not kept."]
    out = "\n".join(formulas.distill(lines, "all", 3))
    assert "```latex" in out and r"HP = \left\lfloor" in out
    assert "| Base | the base stat. Shedinja ignores it. |" in out and "| Level | the level. |" in out
    assert "Prose that is not kept" not in out and "From Generation III onward:" in out


def test_sub_headings_are_kept_only_when_something_lands_under_them():
    lines = ["#### Lore", "", "Just prose.", "", "#### Probability", "", r"P = \frac{T}{256}"]
    out = formulas.distill(lines, "all", 3)
    assert "#### Probability" in out and "#### Lore" not in out


def test_long_tables_are_pointed_to_not_copied():
    table = ["| Move | Power |", "|---|---|", *[f"| M{i} | {i} |" for i in range(60)]]
    out = "\n".join(formulas.distill(table, "all", 3))
    assert "A table of 60 rows is on the source page" in out and "| M5 |" not in out


def test_align_block_stays_together():
    lines = [r"\begin{align}", r"Damage &= 1 + 1", r"& = 2", r"\end{align}", "", "Afterwards."]
    out = "\n".join(formulas.distill(lines, "all", 3))
    assert "```latex\n\\begin{align}\nDamage &= 1 + 1\n& = 2\n\\end{align}\n```" in out


def test_numbers_mode_keeps_only_sentences_with_a_number():
    lines = ["The poisoned Pokémon loses 12.5% of its max HP each turn.", "It is purple.", "Damage is ×1.5 in sun."]
    out = formulas.distill(lines, "numbers", 3)
    assert "It is purple." not in out and len([l for l in out if l]) == 2


def test_move_block_carries_the_showdown_line(tmp_path):
    p = tmp_path / "gyro-ball.md"
    p.write_text("---\nkind: move\nname: \"Gyro Ball\"\n---\n\n# Gyro Ball\n\n## At a glance\n\n"
                 "- **In battle (Showdown, Gen 9):** More power the slower the user than the target, max 150.\n\n"
                 "## Effect\n\n" r"BasePower = min(150, \dfrac{25 \times S_t}{S_u} + 1)" "\n", encoding="utf-8")
    lines, ref = formulas.block("Gyro Ball", p, r"Effect", "move")
    text = "\n".join(lines)
    assert "**Showdown (Gen 9):** More power the slower" in text and "BasePower = min(150" in text


def test_number_style_leaves_latex_formulas_alone():
    # kb/numbers.py turns "1/4" into "25%" for readability; LaTeX writes fractions as \frac, so formulas never change
    for line in (r"BasePower = min(150, \dfrac{25 \times Speed_{target}}{Speed_{user}} + 1)",
                 r"a = \dfrac{3 \times HP_{max} - 2 \times HP_{current}}{3 \times HP_{max}}"):
        assert standardize_numbers(line) == line

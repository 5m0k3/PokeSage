"""One number style across dossiers: fractions -> %, multipliers -> x, nothing that isn't a fraction touched."""

import pytest

from pokesage.kb.numbers import standardize_numbers
from pokesage.kb.wikitext import to_markdown


@pytest.mark.parametrize("before, after", [
    ("restored by 1/4 of its maximum HP", "restored by 25% of its maximum HP"),
    ("restores ½ total HP, ⅛ in rain", "restores 50% total HP, 12.5% in rain"),
    ("1/3 of the damage", "≈33.33% of the damage"),          # rounded results are marked
    ("1/32 of max HP", "3.125% of max HP"),                  # exact ones are not
    ("Takes ½× from: Fire", "Takes 0.5× from: Fire"),        # a multiplier, not a share
    ("1½ times", "1.5 times"),
    ("by a factor of 5461/4096", "by a factor of ≈1.33×"),
    ("approximated as 4505/4096 from Gen V", "approximated as ≈1.1× from Gen V"),  # engine fixed-point factor
    ("4915/4096 (≈1.2)", "≈1.2×"),                            # the source's own approximation isn't repeated
    ("boosted by 50 percent", "boosted by 50%"),
    ("is 1.3x normal", "is 1.3× normal"),
    ("prize ₽13200", "prize ₽13,200"),
    # not fractions: unchanged
    ("10/10 PP", "10/10 PP"),
    ("vs. 4/252+ Bronzor", "vs. 4/252+ Bronzor"),
    ("Gen 1: 78/84/78/85/85/100", "Gen 1: 78/84/78/85/85/100"),
])
def test_standardize_numbers(before, after):
    assert standardize_numbers(before) == after


def test_frac_templates_render_as_numbers():
    # Dry Skin's bug: {{frac|1|4}} used to print just "4".
    assert standardize_numbers(to_markdown("restored by {{frac|1|4}} of its maximum HP")) == "restored by 25% of its maximum HP"
    # Mixed numbers put the whole part outside the template; it used to print "11/2".
    assert to_markdown("will do 1{{frac|1|2}}× damage") == "will do 1.5× damage"
    assert to_markdown("a factor of 1{{frac|1229|4096}}") == "a factor of ≈1.3"


def test_unit_templates_keep_their_unit():
    assert to_markdown("{{Colorful Screw|3}} or {{SleepPoint|1}}") == "3 Colorful Screws or 1 Sleep Point"

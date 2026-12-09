"""One number style for every dossier: fractions become percentages, multipliers use ×.

Bulbapedia mixes `{{frac|1|4}}`, "1/4", "¼" and "25%" for the same idea, and
Showdown's descriptions use "1/2". A reader (or a model) should see one form:

  - a fraction of a quantity      "restores 1/4 of its max HP"  -> "restores 25% of its max HP"
  - a multiplier / factor          "a factor of 5461/4096", "½×"   -> "≈1.333×", "0.5×"
  - mixed numbers                  "1½"                            -> "1.5"
  - "50 percent", "1.5x"           -> "50%", "1.5×"
  - prize money                    "₽13200"                        -> "₽13,200"

Left alone on purpose: stat lines (60/115/105/...), PP counts ("10/10 PP"), and
Smogon damage-calc EV spreads ("vs. 4/252+ Bronzor"), which use "/" but aren't fractions.
Rounded results are marked "≈" so the text never claims more precision than it has.
"""

from __future__ import annotations

import re
from fractions import Fraction

UNICODE = {"½": Fraction(1, 2), "⅓": Fraction(1, 3), "⅔": Fraction(2, 3), "¼": Fraction(1, 4), "¾": Fraction(3, 4),
           "⅕": Fraction(1, 5), "⅖": Fraction(2, 5), "⅗": Fraction(3, 5), "⅘": Fraction(4, 5), "⅙": Fraction(1, 6),
           "⅚": Fraction(5, 6), "⅛": Fraction(1, 8), "⅜": Fraction(3, 8), "⅝": Fraction(5, 8), "⅞": Fraction(7, 8)}
MULTIPLIER_WORDS = re.compile(r"(?i)(multipl\w*|factor|ratio|modifier)(?: of| by)?\s*(?:\(?roughly\)?\s*)?$")


def fmt(x: float, places: int) -> str:
    """Exact if it fits in `places` decimals, else rounded to 2 decimals (3 significant figures below 1) with '≈'."""
    exact = f"{x:.{places}f}".rstrip("0").rstrip(".")
    if abs(float(exact) - x) < 1e-12:
        return exact
    approx = f"{x:.2f}" if abs(x) >= 1 else f"{x:.3g}"
    return "≈" + approx.rstrip("0").rstrip(".")


def pct(f: Fraction) -> str:
    return fmt(float(f) * 100, 3) + "%"


def mult(f: Fraction) -> str:
    return fmt(float(f), 3) + "×"


# Not "1/4096.00": a decimal denominator is an odds table ("1 in 4096.00"), not a fraction to convert.
FRACTION = re.compile(r"(?<![\w/.,])(\d{1,5})/(\d{1,5})(?![\w/]|\.\d)")
UNI = re.compile(r"(\d*)([" + "".join(UNICODE) + r"])(\s?[×x](?![a-z]))?")


def _fraction(m: re.Match[str], text: str) -> str:
    a, b = int(m.group(1)), int(m.group(2))
    before, after = text[max(0, m.start() - 30):m.start()], text[m.end():m.end() + 4]
    if b == 0 or after.lstrip().startswith(("+", "PP")) or "vs." in before[-12:]:
        return m.group(0)  # EV spread or PP count, not a fraction
    if MULTIPLIER_WORDS.search(before):
        return mult(Fraction(a, b))
    if a >= b:
        if b >= 256 and b & (b - 1) == 0:  # x/4096, x/1024: the games' fixed-point multipliers
            return mult(Fraction(a, b))
        return m.group(0)  # "10/10", "220/152": counts, not parts of a whole
    return pct(Fraction(a, b))


def _unicode(m: re.Match[str]) -> str:
    whole, frac, times = m.group(1), UNICODE[m.group(2)], m.group(3)
    value = int(whole or 0) + frac
    if times:  # "½×", "1½x": a multiplier
        return mult(value)
    if whole:  # "1½ times": a mixed number
        return fmt(float(value), 3)
    return pct(value)


def standardize_numbers(text: str) -> str:
    text = UNI.sub(_unicode, text)
    text = FRACTION.sub(lambda m: _fraction(m, text), text)
    text = re.sub(r"(\d)\s?(?:percent|per cent)\b", r"\1%", text)
    text = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)x(?![\w])", r"\1×", text)  # "1.5x" -> "1.5×"
    text = re.sub(r"₽(\d{4,})(?!\d)", lambda m: f"₽{int(m.group(1)):,}", text)  # ₽13200 -> ₽13,200
    # "≈1.2× (≈1.2)", "≈1.67× (approximately 1.67)": the source's own approximation, now a repeat
    text = re.sub(r"(≈?(\d+(?:\.\d+)?)×?)\s*\((?:≈|approximately |roughly |about )?\2\)", r"\1", text)
    return text

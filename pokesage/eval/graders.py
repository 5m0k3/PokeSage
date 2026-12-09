"""Code graders for the skill rows (roadmap 6.1). Each returns a strict and a lenient verdict; G2 uses strict.

A grader reads the answer contract's `value` first and falls back to the `answer` text, because a system may put the
number in prose only. Gold comes from the row itself (legality, multi-hop, clarify, walkthrough) or from
`gold_tools.jsonl` (damage, stat, turn order, catch, table facts); `errata.jsonl` may add accepted alternatives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pokesage.agents.contract import Answer
from pokesage.kb import games
from pokesage.kb.aliases import to_id as fold


@dataclass
class Grade:
    strict: bool
    lenient: bool
    reason: str = ""


def _ok(b: bool, reason: str = "") -> Grade:
    return Grade(b, b, reason)


def text_of(a: Answer) -> str:
    v = " ".join(map(str, a.value)) if isinstance(a.value, list) else ("" if a.value is None else str(a.value))
    return f"{v} {a.answer}".replace("**", "").strip()   # "**60**." must still end a sentence for the clause splitters


def numbers(text: str) -> list[float]:
    text = re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", text)   # decimal comma "61,5" (not "1,044")
    return [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", text)]


def number_value(a: Answer) -> float | None:
    """The answer's number: `value` if numeric, else the last number in the text."""
    if isinstance(a.value, (int, float)) and not isinstance(a.value, bool):
        return float(a.value)
    if isinstance(a.value, str) and re.fullmatch(r"\s*-?\d+(?:[.,]\d+)?\s*%?\s*", a.value):
        return float(a.value.strip(" %").replace(",", "."))
    if isinstance(a.value, str) and len(set(ns := numbers(a.value))) == 1:   # "≈23.7%"; "100% (rounded; below 100%)"
        return ns[0]
    ns = numbers(a.answer)
    return ns[-1] if ns else None


def yes_no(a: Answer) -> bool | None:
    v = str(a.value).strip().lower() if a.value is not None else ""
    if v in ("yes", "true", "legal"):
        return True
    if v in ("no", "false", "illegal", "not legal"):
        return False
    if m := re.match(r"(yes|no)\b", v):   # "Yes, as its Hidden Ability": the contract's value outranks the prose
        return m.group(1) == "yes"
    t = a.answer.strip().lower().replace("’", "'")
    if re.match(r"(no|nope)\b", t) or re.search(r"\b(cannot|can't|can ?not|is not able|isn't able|not legal)", t):
        return False   # negatives first: "it can't" starts with "it can"
    if re.match(r"(yes|yep|it can|can)\b", t):
        return True
    return None


def has(name: str, text: str) -> bool:
    return bool(fold(name)) and fold(name) in fold(text)


# legality methods as players say them (roadmap 6.1: level-up, TM/TR, egg, tutor, event)
METHOD_WORDS = {"level-up": r"\blevel|\blv\.?\s*\d", "tm": r"\b(tm|tr|hm)s?(\d+)?\b|\bmachine|\btechnical", "egg": r"\begg|\bbreed",
                "tutor": r"\btutor", "event": r"\bevent"}


def method_kind(m: str) -> str:
    m = m.lower()
    return ("level-up" if m.startswith("level") else "tm" if m in ("machine", "tm/hm/tr") else "egg" if "egg" in m
            else "tutor" if "tutor" in m else "event" if "event" in m else "other")


def legality(row, a, gold) -> Grade:
    g = row["gold"]
    said = yes_no(a)
    if said is None and any(re.search(w, a.answer.lower()) for w in METHOD_WORDS.values()):
        said = True   # "Level 36, by TM." names how, so it says yes
    lenient = said is not None and said == g["legal"]
    strict = lenient
    if lenient and g.get("methods"):
        kinds = {method_kind(m) for m in g["methods"]}
        strict = "other" in kinds or any(re.search(METHOD_WORDS[k], a.answer.lower()) for k in kinds if k != "other")
    return Grade(strict, lenient, "" if strict else f"said {said}, gold {g}")


def multi_hop(row, a, gold) -> Grade:
    g = row["gold"]
    t = text_of(a)
    if "value" in g:   # `value`, else the last number (an evolution chain names several Speeds)
        return _ok(number_value(a) == g["value"])
    if "multiplier" in g:
        x = g["multiplier"]
        t = t.replace("½", "0.5").replace("¼", "0.25")   # "½×" is how type charts write it
        try:
            if a.value is not None:
                return _ok(float(a.value) == x)
        except (TypeError, ValueError):
            pass
        marked = [float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*[x×]", t)]   # "2x", "0.5×"
        if marked:
            return _ok(marked[-1] == x)
        if x == 0 and IMMUNE.search(t.lower()):
            return _ok(True)
        ns = numbers(t)
        return _ok(bool(ns) and ns[-1] == x)
    # faster/<A>/<B>, or a team row's 3 options: the value, else the first one named, is the claim
    names = g.get("options") or row["id"].split("/")[-2:]
    win = [n for c in re.split(r"[;.,\n]|\band\b|\bbut\b", a.answer) for n in names
           if has(n, c) and re.search(r"outspeed|faster|resist", c.lower())
           and not re.search(r"\bnot\b|n't|slower|weak|neutral", c.lower())]
    if a.value is not None and any(has(n, str(a.value)) for n in names):
        claim = next(n for n in names if has(n, str(a.value)))
    elif len(names) > 2 and len(set(win)) == 1:   # team prose: "A and B are slower; C outspeeds it"
        claim = win[0]
    else:
        pos = {n: fold(a.answer).find(fold(n)) for n in names if has(n, a.answer)}
        claim = min(pos, key=pos.get) if pos else None
        clause = next((c for c in re.split(r"[;.,\n]", a.answer) if claim and has(claim, c)), "")
        if claim and len(names) == 2 and re.search(r"slower|not faster|isn't faster|is not as fast|outsped by", clause.lower()):
            claim = next(n for n in names if n != claim)   # "Swanna is slower than Delphox" claims Delphox
    return _ok(claim is not None and fold(claim) == fold(g["answer"]))


# "before the Fairy type was introduced": history wording that names another run's value without stating it
BEFORE_TYPE = re.compile(r"\bbefore (?:the )?\w+(?:[- ]type)? (?:was |were )?(?:introduced|existed|added)\b", re.I)

IMMUNE = re.compile(r"(?<!not )(?<!isn't )\b(immune|no effect|doesn't affect|does not affect|no damage)")


def gens_named(text: str) -> set[int]:
    t = re.sub(r"\bGenerations\b", "Generation", text)
    t = re.sub(r"\bGens\b", "Gen", t, flags=re.I)
    t = re.sub(r"\bgen(?=\s*\d)", "Gen", t, flags=re.I)
    return {int(x) for x in games.mentions(t)[1] if str(x).isdigit()}


def gen_segments(clause: str) -> list[str]:
    """A clause cut at commas and "and" so each piece names its own generations: "Normal in Generations II–V, and
    Normal/Fairy in VI–IX" -> two pieces. Pieces naming no generation join the next one ("Normal and Fairy in Gen 6"
    stays whole); a tail with none joins the last."""
    out, buf = [], ""
    for piece in re.split(r",\s*(?:and\s+)?|\s+and\s+", clause):
        buf = f"{buf} and {piece}" if buf else piece
        if gens_named(piece):
            out.append(buf)
            buf = ""
    if buf and out:
        out[-1] += f" and {buf}"
    return out if len(out) > 1 else []


def clarify(row, a, gold, mode) -> Grade:
    if a.answer_type == "clarify":
        return _ok(mode == "chat", "asked which game")
    runs = [(gens, str(v).split("/")) for gens, v in row["gold"]["runs"]]
    # clauses: sentences, ";", lines, and connectives between runs ("... and became ...", "but", "then"); a bare "and"
    # is not a break, so "Normal and Fairy" stays one value; a sentence may end in a citation ("120 [E1].")
    clauses = [c for c in re.split(r";|\n|(?<=[A-Za-z0-9)\]])\.\s|\band (?=became|is|was|from|in|then)|\bbut\b|\bthen\b",
                                   a.answer) if c.strip()]
    clauses = [BEFORE_TYPE.sub("", c) for c in clauses]

    clauses += [seg for c in clauses for seg in gen_segments(c)]

    def says(part: str, c: str) -> bool:
        return float(part) in numbers(c) if part.isdigit() else has(part, c)
    latest = max(gens for gens, _ in runs)
    for gens, parts in runs:
        # the clause that names this run's generations must state its value and nothing only another run has; today's
        # run may also be stated with no generation named ("Clefable is a Fairy-type Pokémon")
        others = {p for _, ps in runs for p in ps} - set(parts)
        if not any((set(gens) & gens_named(c) or (gens == latest and not gens_named(c)))
                   and all(says(p, c) for p in parts) and not any(says(o, c) for o in others) for c in clauses):
            return _ok(False, f"run {gens}: {'/'.join(parts)} not stated for those generations")
    return _ok(True)


def place(name: str) -> str:
    """'Celadon City' -> 'Celadon'; 'Route 10 (North)' -> 'Route 10'."""
    return re.sub(r"\s*\(.*?\)|\s+(City|Town|Village)$", "", name).strip()


def walkthrough(row, a, gold, erratum=None) -> Grade:
    t = text_of(a)
    # an erratum may accept other places: a place visited twice, an optional detour, a section title as gold
    names = [row["gold"]["next"], *(x["next"] for x in (erratum or {}).get("accept", []))]
    hit = next((n for n in names if has(n, t) or has(place(n), t)), None)
    return _ok(hit is not None, "" if hit in (None, names[0]) else f"erratum alternative: {hit}")


def damage(row, a, gold) -> Grade:
    lo, hi = gold["percent"]
    t = text_of(a)
    tt = re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", t)
    pcts = [float(x) for x in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%", tt)]
    if hi == 0:   # immune: said so, and no damage figure above 0
        return _ok((bool(IMMUNE.search(t.lower())) or 0.0 in pcts) and not any(x > 0 for x in pcts))
    ranges = re.findall(r"(\d+(?:\.\d+)?)\s*%?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*%", tt)
    if ranges:   # a stated range is judged as a range, never by one of its ends
        return _ok(any(abs(float(x) - lo) <= 1 + 1e-9 and abs(float(y) - hi) <= 1 + 1e-9 for x, y in ranges),
                   f"gold {lo}-{hi}%")
    singles = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", tt)]
    if isinstance(a.value, (int, float)):
        singles.append(float(a.value))
    return _ok(any(lo - 1 - 1e-9 <= x <= hi + 1 + 1e-9 for x in singles), f"gold {lo}-{hi}%")


def stat(row, a, gold) -> Grade:
    return _ok(number_value(a) == gold["value"], f"gold {gold['value']}")


def catch(row, a, gold) -> Grade:
    v = number_value(a)
    if v is not None and v <= 1 and gold["percent"] > 1 and "%" not in str(a.value or ""):
        v *= 100   # a probability, not a percentage
    return _ok(v is not None and abs(v - gold["percent"]) <= 0.5, f"gold {gold['percent']}%")


def turn_order(row, a, gold, erratum) -> Grade:
    t = text_of(a)
    species, moves = list(gold["speeds"]), list(gold["priorities"])
    side_of = dict(zip(moves, species))
    if a.value is not None and (fold(str(a.value)) == "tie" or any(has(x, str(a.value)) for x in species + moves)):
        v = str(a.value)
        claim = "tie" if fold(v) == "tie" else next(side_of.get(x, x) for x in species + moves if has(x, v))
    elif re.search(r"\btie\b|\bspeed tie\b", t.lower()):
        claim = "tie"
    else:
        pos = {x: fold(t).find(fold(x)) for x in species + moves if has(x, t)}
        first = min(pos, key=pos.get) if pos else None
        claim = side_of.get(first, first)
    for alt in (erratum or {}).get("accept", []):
        if claim and fold(claim) == fold(alt["first"]) and has(alt["must_mention"], t):
            return _ok(True, "erratum alternative")
    lenient = claim is not None and fold(claim) == fold(gold["first"])
    if not lenient:
        return Grade(False, False, f"said {claim}, gold {gold['first']}")
    prios = list(gold["priorities"].values())
    if len(prios) >= 2 and prios[0] != prios[1]:
        strict = "priority" in t.lower() or has(gold["first_move"], t)
    else:
        ns = numbers(t)
        strict = all(any(abs(n - s) <= 1 for n in ns) for s in gold["speeds"].values())
    return Grade(strict, True, "" if strict else "Speeds or bracket not stated")


def words_in(name: str, text: str) -> bool:
    """Every word of a multi-word name, as whole words: "East Gastrodon" in "East Sea Gastrodon"."""
    ws = re.findall(r"\w+", name.lower())
    return len(ws) > 1 and all(re.search(rf"\b{re.escape(w)}\b", text.lower()) for w in ws)


def table_fact(row, a, gold) -> Grade:
    t = text_of(a)
    ns = numbers(t)
    miss = [v for v in gold["values"] if not (float(v) in ns if isinstance(v, (int, float)) else has(v, t) or words_in(v, t))]
    return _ok(not miss, f"missing {miss}" if miss else "")


def version_fact(row, a, gold) -> Grade:
    """Some clause naming the asked generation (or none) states every gold value and no value only today's run has:
    "Azumarill is Water/Fairy" is wrong for Gen 4; "Water in Gen 4; Fairy since Gen 6" is right (R1 review)."""
    g = row["gold"]
    only_now = [v for v in g.get("latest", []) if v not in g["values"]]
    t = text_of(a)
    clauses = [c for c in re.split(r";|\n|[()]|(?<=[A-Za-z0-9)\]])\.\s|\bbut\b|\bthen\b|\bsince\b|\btoday\b|\bnow\b", t)
               if c.strip()]
    clauses += [seg for c in clauses for seg in gen_segments(c)]
    # "Water, not Fairy" states Water only: a negated value is not stated
    clauses = [re.sub(r"(?i)\b(?:not|no longer|never)\s+(?:an?\s+)?[\w/.-]+", "", c) for c in clauses]

    def says(v, c: str) -> bool:
        return float(v) in numbers(c) if isinstance(v, (int, float)) else bool(re.search(rf"\b{re.escape(v)}\b", c, re.I))
    ok = any((g["gen"] in gens_named(c) or not gens_named(c)) and all(says(v, c) for v in g["values"])
             and not any(says(o, c) for o in only_now) for c in clauses)
    return _ok(ok, "" if ok else f"gold {g['values']} for Gen {g['gen']}")


KO_NO = re.compile(r"falls? short|surviv|(?:\bnot|n't|\bnever|\bno)\b[^.;]{0,25}\b(ohko|one-hit|ko|knock)")
KO_YES = re.compile(r"\bohkos?\b|\bone-hit (ko|knock)|\bknocks? (it |\w+ )?out\b|\bguaranteed (ohko|ko)\b")


def damage_ko(row, a, gold) -> Grade:
    said = yes_no(a)
    if said is None:   # prose without yes/no: wording first (negations before positives), then a stated max %
        t = text_of(a).lower()
        tt = re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", t)
        rng = re.findall(r"(\d+(?:\.\d+)?)\s*%?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*%", tt)
        pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", tt)]
        said = (False if KO_NO.search(t) else True if KO_YES.search(t)
                else float(rng[-1][1]) >= 100 if rng else max(pcts) >= 100 if pcts else None)
    return _ok(said == gold["ko_possible"], f"said {said}, gold ko_possible {gold['ko_possible']}")


def grade(row: dict, answer: Answer, gold: dict | None, erratum: dict | None = None, mode: str = "benchmark") -> Grade:
    s = row["stratum"]
    if answer.answer_type == "abstain":
        return Grade(False, False, "abstained")
    if answer.answer_type == "clarify" and s != "skill_clarify":
        return Grade(False, False, "asked for clarification")
    if s == "skill_legality":
        return legality(row, answer, gold)
    if s in ("skill_multi_hop", "skill_multi_hop3", "skill_team"):
        return multi_hop(row, answer, gold)
    if s == "skill_version_fact":
        return version_fact(row, answer, gold)
    if s == "skill_clarify":
        return clarify(row, answer, gold, mode)
    if s == "skill_walkthrough_next":
        return walkthrough(row, answer, gold, erratum)
    if gold is None:
        return Grade(False, False, "no gold for this row")
    if s == "skill_turn_order":
        return turn_order(row, answer, gold, erratum)
    if s == "skill_damage_ko":
        return damage_ko(row, answer, gold)
    if s == "skill_damage":   # an erratum may accept another range (a defender's Intimidate the calc doesn't apply)
        alts = [damage(row, answer, {"percent": x["percent"]}) for x in (erratum or {}).get("accept", [])]
        return next((x for x in alts if x.strict), damage(row, answer, gold))
    return {"skill_damage": damage, "skill_stat": stat, "skill_catch": catch,
            "skill_table_fact": table_fact}[s](row, answer, gold)

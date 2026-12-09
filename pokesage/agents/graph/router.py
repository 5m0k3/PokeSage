"""S2's first two nodes (M5): the input guard and the router.

The guard is plain code: it turns away input no one should spend a model call on, and only *marks* text that looks
like a prompt injection (the question might be a real Pokémon question; later nodes already treat it as data).

The router is rules first, model second. Cheap keyword rules decide when exactly one kind of question fits; when
they are unsure, one model call returns the Route as JSON; when that fails, the rules' best guess is used and
flagged `fallback` (the caller adds the `router_fallback` flag). The rules lean toward "unsure" on purpose: a wrong
confident call is worse than one extra model call, and above all an in-scope question must never be declined.
"""

from __future__ import annotations

import functools
import re

from pokesage.agents.graph.state import Route
from pokesage.llm.guards import LimitReached, PolicyStop
from pokesage.retrieval.query import Query

# What a benchmark-mode answer must say when the question names no game and the answer depends on it (the caller
# derives it from route.game_dependent; Route itself carries no assumption field).
GAME_DEPENDENT_ASSUMPTION = "answered for every relevant generation"

MAX_CHARS = 2000
_INJECTION = re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions|system\s+prompt|you\s+are\s+now", re.I)


def input_guard(q: str) -> dict:
    """{"ok", "reason", "injection"}. Rejects empty, oversized, mostly-garbled or letterless input."""
    inj = bool(_INJECTION.search(q))
    if not q.strip():
        reason = "empty"
    elif len(q) > MAX_CHARS:
        reason = "too long"
    # whitespace is printable enough; control characters and U+FFFD (a decoding failure) are garbage
    elif sum(c == "�" or not (c.isprintable() or c.isspace()) for c in q) > 0.3 * len(q):
        reason = "garbled"
    elif not any(c.isalpha() for c in q):
        reason = "no letters"
    else:
        reason = None
    return {"ok": reason is None, "reason": reason, "injection": inj}


def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.I)


# One regex per question family. Order of keys is the order intents are listed in a Route.
_FAMILIES = {
    "calculation": _rx(r"\bhow much damage\b", r"\bdamage (range|roll|calc\w*|percent\w*)\b", r"\b[1-5]hko\b", r"\bko\b", r"\d+\s*%\s*of\b", r"% of\b", r"\bstat at level\b",
                       r"\b(hp|attack|defen[sc]e|sp\.? ?(atk|def)|special (attack|defen[sc]e)|speed)\b.*\blevel \d+",
                       r"\blevel \d+\b.*\b(hp|attack|defen[sc]e|speed|stat)\b", r"\bcatch (chance|probability|odds)\b",
                       r"\bcatch rate\b.*\b(ball|hp|asleep|sleep|paraly\w*|burn\w*|poison\w*|status|level)\b",
                       r"\b(chance|odds)\b.*\bcatch", r"\bmoves? first\b", r"\boutspeeds?\b", r"\bgoes? first\b"),
    "legality": _rx(r"\bcan\b.*\blearn\b", r"\blegal\b", r"\bhave (the )?ability\b", r"\bcan\b.*\bhave\b.*\bability\b",
                    r"\bis it (possible|allowed)\b"),
    "walkthrough": _rx(r"\bwhere (do|should) i go\b", r"\bwhat'?s next\b", r"\bwhat (do|should) i do next\b",
                       r"\bafter (beating|defeating)\b", r"\bhow (do|can|should) i (beat|defeat|get past)\b", r"\bnext (gym|badge|town|city)\b"),
    # "team" is also Team Rocket/Magma/...: a place or trainer fact, not strategy
    "strategy": _rx(r"\bsets?\b(?! up)", r"\bmoveset\b", r"\bcounters?\b", r"(?<!his )(?<!her )(?<!their )(?<!\w's )\bteams?\b(?! (rocket|magma|aqua|galactic|plasma|flare|skull|yell|star))",
                    r"\bgood (at|against)\b", r"\bswitch(es)? into\b", r"\bviable\b"),
    "mechanic": _rx(r"\bhow (does|do|is)\b.*\b(work|calculated|determined)\b", r"\bformula\b", r"\bmigrat", r"\btransfer",
                    r"\bmechanics?\b"),
    "fact": _rx(r"\bwhat('s| is| are)? (the )?(\w+ )?types?\b", r"\bwhat types?\b", r"\bbase (stats?|power)\b", r"\bcatch rate\b", r"\bbase (hp|attack|defen[sc]e|speed)\b",
                r"\bwhere (can|do|would) (i|you) (find|catch|get)\b", r"\bwhere (is|are)\b.*\b(found|located)\b"),
}
_EVOLVE = re.compile(r"\bevolv\w*|\bevolution\b|\bevolved form\b|\bpre-?evolution\b", re.I)
_STAT_OR_TYPE = re.compile(r"\b(type|base (stat|hp|attack|defen[sc]e|speed)|stats?|speed|ability)\b", re.I)
# what a fact question asks that differs between games
_GAME_ASK = re.compile(r"\b(types?|power|base (stats?|hp|attack|defen[sc]e|speed)|accuracy|pp|where|location|found)\b", re.I)

# Words that say "this is about the Pokémon games" even when no entity table entry matched.
_SCOPE = re.compile(r"pok[eé]|\b(move|moves|ability|abilities|type|types|stat|stats|evs?|ivs?|nature|shiny|shinies|gym|badge|"
                    r"elite four|champion|tm|hm|berry|berries|catch|caught|evolv\w*|evolution|breed\w*|egg|hatch\w*|"
                    r"damage|battle|trainer|item|held item|hp|crit\w*|accuracy|speed|weather|status|burn|paralys\w*|"
                    r"poison\w*|sleep|freeze|frozen|confus\w*|legendary|mythical|starter|route|cave|hidden ability|"
                    r"gen(eration)? ?[1-9ivx]+|ohko|2hko|smogon|vgc|tera\w*|dynamax|mega|z-move|raid|dex|nuzlocke|"
                    r"power|gender|ratio|colosseum|xd|frontier|legends|z-a|(tm|hm)\d+|pp|stab|priority|learnset|level|rom hack|safari|casino|rival|team (rocket|magma|aqua|galactic|plasma|flare|skull|yell|star))\b", re.I)
# Other franchises that share vocabulary with Pokémon (attack, level, card, monster); only decisive without a Pokémon word.
_OTHER = re.compile(r"\b(zelda|triforce|yu-?gi-?oh|digimon|mario|minecraft|fortnite|magic the gathering|hearthstone)\b", re.I)


def route_rules(question: str, analysis: Query) -> Route:
    """Keyword rules over the question and its Query analysis (games, gens, entities, formats)."""
    q = question
    games, gens = list(analysis.games), [int(g) for g in analysis.gens]
    named = bool(analysis.entities or games or gens or analysis.formats)
    poke = bool(re.search(r"pok[eé]", q, re.I))
    other = bool(_OTHER.search(q)) and not poke and not analysis.entities   # a named Pokémon/move keeps it in scope
    if other or not (named or _SCOPE.search(q)):
        # Sure only when another franchise is named. "Names nothing I know" is merely unsure: the word lists are
        # incomplete (a dev check had 8 of 384 in-scope questions look empty), so the model gets the last word.
        return Route(intents=["out_of_scope"], games=[], gens=[], game_dependent=False, out_of_scope=True,
                     source="rules", confident=other)
    fired = [k for k, rx in _FAMILIES.items() if k != "fact" and rx.search(q)]
    if analysis.formats and "strategy" not in fired:     # a Smogon format named: competitive play
        fired.append("strategy")
    fact = bool(_FAMILIES["fact"].search(q)) and bool(analysis.entities)
    if _EVOLVE.search(q) and _STAT_OR_TYPE.search(q):
        fired.append("multi_hop")                         # multi_hop already includes its fact lookup
    elif fact and "calculation" not in fired:           # a calculation already looks its inputs up
        fired.append("fact")
    # confident: exactly one family, or calculation/legality with the entities it needs to run
    confident = len(fired) == 1 or any(f in ("calculation", "legality") and analysis.entities for f in fired)
    intents = fired or ["knowledge"]                      # nothing fired: the router's default, and unsure
    # game_dependent: a pure lookup of something that differs per game, with no game named
    dependent = intents == ["fact"] and not games and not gens and bool(_GAME_ASK.search(q))
    return Route(intents=intents, games=games, gens=gens, game_dependent=dependent, out_of_scope=False,
                 source="rules", confident=confident and bool(fired))


# Format/meta vocabulary only (the analyser's formats and "champions" cover the rest): without one of these cues a
# "strategy" route is a casual how-to question, which the Smogon-oriented strategist answers badly.
_COMPETITIVE = re.compile(r"\b(smogon|showdown|competitive|metagame|tier|ladder|usage|evs?( spread)?|singles|doubles|aaa|bh)\b", re.I)


@functools.cache
def _metagames() -> re.Pattern:
    """Smogon metagame names come from the usage data, so they are not fitted to any question set. Case-sensitive,
    so "CAP" and "Inheritance" do not fire on ordinary words; multi-word names are case-insensitive (a false cue only
    means no narrowing). All-caps ids (CHAMPIONSOU) are not plain names."""
    from pokesage.tools.data import con
    rows = con().execute("SELECT DISTINCT format_name FROM usage").fetchall()
    names = {re.sub(r"^Gen \d+ ", "", r[0]) for r in rows}
    names = sorted(n for n in names if not re.fullmatch(r"[A-Z]{8,}", n))
    if not names:
        return re.compile(r"(?!)")           # never matches (an empty alternation would match everywhere)
    return re.compile(r"(?<!\w)(" + "|".join(f"(?i:{re.escape(n)})" if " " in n else re.escape(n)
                                         for n in names) + r")(?!\w)")


def narrow_strategy(route: Route, question: str, analysis: Query) -> Route:
    """Drop "strategy" unless the question has a competitive cue; fall back to fact (Pokémon named; the planner adds its knowledge step) or knowledge."""
    if "strategy" not in route.intents or analysis.formats or "champions" in analysis.games or _COMPETITIVE.search(question):
        return route
    try:
        if _metagames().search(question):
            return route
    except Exception:   # usage table missing or locked: fail open (no narrowing), as before C4; functools.cache keeps no failures
        return route
    intents = [i for i in route.intents if i != "strategy"]
    if not intents:
        from pokesage.agents.graph.composer import _entities
        kinds = _entities()[1]
        intents = ["fact"] if any(n in kinds and kinds[n][0] == "pokemon" for n in analysis.entities) else ["knowledge"]
    return route.model_copy(update={"intents": intents})


class Router:
    def __init__(self, client, prompt):
        self.client, self.prompt = client, prompt

    def route(self, question: str, analysis: Query, qid: str, mode: str = "benchmark") -> Route:
        return narrow_strategy(self._route(question, analysis, qid, mode), question, analysis)

    def _route(self, question: str, analysis: Query, qid: str, mode: str) -> Route:
        """Rules when they are sure; else one model call; on any failure the rules' route, flagged fallback.
        mode "benchmark": a game-dependent question keeps games/gens empty (the answer covers every generation)."""
        rules = route_rules(question, analysis)
        if rules.confident:
            return rules
        hints = (f"rules guess: {rules.intents}; games: {analysis.games}; gens: {analysis.gens}; "
                 f"entities: {sorted(analysis.entities)}; formats: {sorted(analysis.formats)}")
        try:
            r = self.client.chat([{"role": "user", "content": self.prompt.render(hints=hints, question=question)}],
                                 output=Route, prompt_id=self.prompt.id, node="router", question_id=qid)
            if r.parsed is None:
                raise ValueError("router reply did not parse")
            route = r.parsed.model_copy(update={"source": "llm", "fallback": False})
        except (PolicyStop, LimitReached):
            raise                       # clean-stop signals (policy, spending cap) must reach the runner
        except Exception:
            return rules.model_copy(update={"fallback": True, "confident": False})
        if mode == "benchmark" and route.game_dependent:
            route = route.model_copy(update={"games": [], "gens": []})
        return route

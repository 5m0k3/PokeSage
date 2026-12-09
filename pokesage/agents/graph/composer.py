"""S2's answer-writing node (M5) and the pure validators the critic runs on its drafts.

The composer sees only the promoted, numbered evidence and writes the Answer in one model call. If the reply is
still invalid after the client's own repair call, a code-built fallback answer lists what the tools found (no
model, so it cannot be wrong in new ways). Out-of-scope or rejected input never reaches a model: the answer is
built in code.

The validators are pure functions of (Answer, Route, EvidenceItem list): no state dict, so the same code can judge
the seeded-fault records offline. Each returns a list of failure strings; [] means the check passed.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from pokesage import settings
from pokesage.agents import prompts
from pokesage.agents.contract import Answer
from pokesage.agents.graph.router import GAME_DEPENDENT_ASSUMPTION
from pokesage.agents.graph.specialists import SPECIALISTS
from pokesage.agents.graph.state import EvidenceItem, GraphState, Route
from pokesage.llm.client import compose_model, get_client
from pokesage.process.common import MERGED
from pokesage.retrieval import query as Q
from pokesage.tools import normalize as nz

OUT_OF_SCOPE_TEXT = "PokéSage only answers questions about the Pokémon games, so this one is out of scope."
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_BEFORE = re.compile(r"(gen(?:eration)?|level|lv\.?)\s*$", re.I)     # "Gen 4", "level 50": a label, not a claim
_MARK = re.compile(r"\[?\(?\bE\d+\b\)?\]?", re.I)                    # inline citation markers: "[E1]", "(E2)", "E3"
# derivation (a-b, a/b) is only credible when the answer compares things; without a cue any n±1 looks derivable
_CUE = re.compile(r"\b(faster|slower|more|less|fewer|higher|lower|difference|differ|times|total|combined|sum|double|half|ahead|behind|than)\b", re.I)
_AFTER = re.compile(r"\s*(forms?|hits?)\b", re.I)                      # "2 hits", "3 forms"
_DATA_TOOLS = set(SPECIALISTS["data"][1])


def cid(c: str) -> str:
    """A citation as written ("[e1]", "E1 ") -> the evidence id form ("E1"), as react.py does."""
    return c.strip("[] ").upper()


def render_evidence(items: list[EvidenceItem], cut: int | None = None) -> str:
    """The promoted items as numbered blocks, each cut to `tool_result_chars`. Data, not instructions."""
    cut = cut or settings.load("agents").budgets.tool_result_chars
    out = []
    for i in items:
        if not i.promoted:
            continue
        if i.kind == "tool":
            out.append(f"[{i.id}] tool {i.name}({i.args}) {i.content[:cut]}")
        else:   # chunk content is "header\n\ntext"
            head, _, text = i.content.partition("\n\n")
            out.append(f"[{i.id}] chunk {i.name} § {head}\n{text[:cut]}")
    return "\n\n".join(out) or "(no evidence)"


# ---------------------------------------------------------------- validators
def _nums(text: str) -> list[float]:
    return [float(m.group().replace(",", "")) for m in _NUM.finditer(text)]


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _claimed(ans: Answer) -> list[tuple[float, int]]:
    """(number, decimals) for every number in answer/value that needs support (labels like "Gen 4" excluded)."""
    out = []
    for text in (ans.answer, str(ans.value) if ans.value is not None else ""):
        text = _MARK.sub(" ", text)
        for m in _NUM.finditer(text):
            raw = m.group().replace(",", "")
            x = float(raw)
            if x.is_integer() and "." not in raw and (_BEFORE.search(text[:m.start()]) or (x <= 9 and _AFTER.match(text[m.end():]))):
                continue
            out.append((x, _decimals(raw)))
    return out


def _supported(x: float, d: int, item_nums: list[list[float]], derive: bool) -> bool:
    for nums in item_nums:
        if any(round(y, d) == x for y in nums):
            return True
        if derive:          # |a-b| or a/b from two numbers of ONE item
            for a in nums:
                for b in nums:
                    if round(abs(a - b), d) == x or (b and round(a / b, 2 if d < 2 else d) == x):
                        return True
    return False


def check_citations(ans: Answer, items: list[EvidenceItem]) -> list[str]:
    ids = {i.id.upper() for i in items}
    return [f"citation {c!r} is not an evidence id" for c in ans.citations if cid(c) not in ids]


def check_numbers(ans: Answer, items: list[EvidenceItem]) -> list[str]:
    """Every number in answer/value must be in a cited item or derived from two numbers of one cited item."""
    claimed = _claimed(ans)
    if not claimed:
        return []
    cited = {cid(c) for c in ans.citations}
    nums = [_nums(i.content) for i in items if i.id.upper() in cited]
    if not nums:
        return [f"numbers {sorted({x for x, _ in claimed})} are stated but no evidence is cited"]
    derive = bool(_CUE.search(ans.answer))
    return [f"number {x:g} is not in the cited evidence" for x, d in claimed if not _supported(x, d, nums, derive)]


def check_game(ans: Answer, route: Route) -> list[str]:
    """When the question names games, the answer may not be about a game outside them."""
    if not route.games:
        return []
    allowed = {nz.game(g) or g for g in route.games}
    got = {g: nz.game(g) for g in ans.game_assumed}
    got = {g: i for g, i in got.items() if i}       # "Generation 5", "VGC 2026" do not resolve: ignored
    if got and not set(got.values()) & allowed:     # an extra related game next to a right one is fine
        return [f"answer assumes {sorted(got)} but the question is about {sorted(allowed)}"]
    return []


def check_clarify(ans: Answer, mode: str) -> list[str]:
    return ["answer_type clarify is not allowed in benchmark mode"] if mode == "benchmark" and ans.answer_type == "clarify" else []


def check_game_dependent(ans: Answer, route: Route, items: list[EvidenceItem]) -> list[str]:
    """A game-dependent question needs data-tool evidence (the gen='all' lookup), not only retrieved text."""
    if not route.game_dependent or not {"fact", "legality", "multi_hop"} & set(route.intents):
        return []   # a mechanic/knowledge route flagged game_dependent has no per-generation table to look up
    if not any(i.kind == "tool" and i.ok and i.name in _DATA_TOOLS for i in items):
        return ["game-dependent question has no data-tool evidence across generations"]
    return []


@lru_cache(maxsize=1)
def _entities() -> tuple[Q.Entities, dict[str, tuple[str, str]]]:
    """(finder, plain official name -> (kind, display name)). One table row per name; the first kind wins."""
    import csv
    tables = MERGED / "structured"
    kinds: dict[str, tuple[str, str]] = {}
    for r in csv.DictReader((tables / "entities.csv").open(encoding="utf-8")):
        kinds.setdefault(Q.plain(r["name"]), (r["kind"], r["name"]))
    return Q.Entities(tables), kinds


GEN_GAME = {9: "scarlet-violet", 8: "sword-shield", 7: "ultra-sun-ultra-moon", 6: "omega-ruby-alpha-sapphire",
            5: "black-2-white-2", 4: "heartgold-soulsilver", 3: "emerald", 2: "crystal", 1: "yellow"}


# Smogon's custom-rule formats (their legality is not the game's) and Pokémon Champions: not checked at all.
_CUSTOM_RULES = re.compile(r"(?i:stabmons|almost any ability|hackmons|inheritance|mix and mega)|\b(?:AAA|BH)\b")
_POSSESSIVE = re.compile(r"\b([A-Z][\w-]*)[\u2019']s\b")
_NATDEX = re.compile(r"(?i)\bnat(?:ional)?\s*dex\b")
_REGIONAL = re.compile(r"\b(" + "|".join(nz.REGIONAL) + r")\s+([A-Z][\w'.]+)", re.I)


def _regional(text: str) -> str:
    """"Alolan Graveler" -> "Graveler-Alola", the spelling the entity table and the tools know."""
    return _REGIONAL.sub(lambda m: f"{m.group(2)}-{nz.REGIONAL[m.group(1).lower()]}", text)


def _names_in(sentence: str, finder, kinds) -> list[tuple[str, str, str]]:
    """[(kind, display name, official)] in reading order, longest names first with their words consumed: "Headbutt"
    inside "Zen Headbutt" does not count. (Not Entities.find's job: retrieval uses it and must not change.)"""
    words = Q.plain(sentence).split()
    used, out = [False] * len(words), []
    for key, off in sorted(finder.find(sentence).items(), key=lambda kv: -len(kv[0].split())):
        n = len(key.split())
        for i in range(len(words) - n + 1):
            if off in kinds and " ".join(words[i:i + n]) == key and not any(used[i:i + n]):
                used[i:i + n] = [True] * n
                out.append((i, *kinds[off]))
    return [(k, d) for _, k, d in sorted(out)]


def _evidence_says_legal(items, p: str, kind: str, name: str, gid: str, gen: int) -> bool:
    """The strategist already ran this check and it passed (legal, or legal by transfer): never re-check it."""
    tool, field = ("can_learn", "move") if kind == "move" else ("ability_legal", "ability")
    for it in items:
        a = it.args or {}
        if not (it.kind == "tool" and it.ok and it.name == tool and nz.fold(a.get(field, "")) == nz.fold(name)):
            continue
        try:
            d = json.loads(it.content)
            d = d.get("data", d) if isinstance(d, dict) else d   # run_tool wraps the result in {"evidence_id", "ok", "data"}
            same_game = nz.game(a["game"]) == gid if tool == "can_learn" else nz.gens(a.get("gen")) == [gen]
            same_mon = nz.fold(a.get("pokemon", "")) == nz.fold(p) or p in nz.pokemon(a.get("pokemon", ""), gen)
        except Exception:
            continue
        if same_game and same_mon and isinstance(d, dict) and (d.get("legal") or d.get("legal_via_transfer")):
            return True
    return False


def check_legality(ans: Answer, pokemon: list[str], game: str | None, runner, question: str = "",
                   items: list[EvidenceItem] = ()) -> list[str]:
    """Moves/abilities the answer names must be legal for the routed Pokémon the same sentence names (else the last
    one named; else the only routed one; else skipped). Calls the tools' .run directly (not runner.call) so the
    duplicate guard never blocks a check. No game, or a custom-rule format -> nothing to check."""
    gid = nz.game(game) if game else None
    if not gid or not pokemon or gid == "champions" or _CUSTOM_RULES.search(question) or Q._CHAMPIONS.search(question):
        return []
    from pokesage.kb import games as G
    from pokesage.tools.data import row
    finder, kinds = _entities()
    q = _regional(question)
    natdex = bool(_NATDEX.search(question))
    mons = [next((m.group(0) for m in re.finditer(re.escape(p) + r"-(?:Alola|Galar|Hisui|Paldea)\b", q)), p) for p in pokemon]
    # the analyser misses "Mew's": add Pokémon the question names that way
    mons += [d for k, d in _names_in(_POSSESSIVE.sub(r"\1", q), finder, kinds) if k == "pokemon"]
    # keep the form, not its base: the base is dropped only for a form of the same species (Porygon-Z is not a form of Porygon)
    ndex = lambda n: row(n, G.GEN_OF[gid]).get("ndex")
    mons = [p for p in dict.fromkeys(mons) if not any(o.startswith(p + "-") and ndex(o) == ndex(p) for o in mons)]
    fails, seen, last = [], {}, (mons[0] if len(mons) == 1 else None)
    for sent in re.split(r"(?<=[.!?])\s+|\n+", _regional(ans.answer)):
        names = _names_in(_POSSESSIVE.sub(r"\1", sent), finder, kinds)
        here = [d for k, d in names if k == "pokemon" and d in mons]
        # "Mew's Vacuum Wave" with Mew unrouted: the owner is unknown. (Any unrouted Pokémon would also drop seeded
        # recall 17 -> 13: partners and targets are named in sentences about the routed one.)
        foreign = any(k == "pokemon" and d not in mons and not any(m.startswith(d + "-") for m in mons)
                      for w in _POSSESSIVE.findall(sent) for k, d in _names_in(w, finder, kinds))
        owners = [] if foreign else here or ([last] if last else [])
        for kind, name in names:
            if kind not in ("move", "ability") or not owners:
                continue
            verdicts = []
            for p in owners:
                if (p, kind, name) not in seen:
                    if _evidence_says_legal(items, p, kind, name, gid, G.GEN_OF[gid]):
                        seen[p, kind, name] = True
                    elif kind == "move":
                        seen[p, kind, name] = _learn(runner, p, name, gid, natdex)
                    else:
                        seen[p, kind, name] = _legal(runner.tools["ability_legal"].run({"pokemon": p, "ability": name, "gen": G.GEN_OF[gid]}))
                verdicts.append(seen[p, kind, name])
            # several routed Pokémon in one sentence: the owner is unclear, so flag only when the move fits none
            if not any(verdicts):
                fails += [f"{p} cannot legally have the {kind} {name} in {gid}" for p in owners]
        last = here[-1] if here else last
    return list(dict.fromkeys(fails))


def _learn(runner, p: str, move: str, gid: str, natdex: bool) -> bool:
    r = runner.tools["can_learn"].run({"pokemon": p, "move": move, "game": gid})
    if natdex and r.ok and isinstance(r.data, dict) and not r.data.get("gens_where_legal"):
        # a Pokémon absent from the game returns no per-generation list: ask in older games until one has it
        for g in sorted(GEN_GAME, reverse=True):
            if GEN_GAME[g] != gid:
                r2 = runner.tools["can_learn"].run({"pokemon": p, "move": move, "game": GEN_GAME[g]})
                if r2.ok and isinstance(r2.data, dict) and r2.data.get("pokemon_in_game"):
                    r = r2
                    break
    return _legal(r, natdex)


def _legal(r, natdex: bool = False) -> bool:
    """False only for a clear "no": a failed call or a transfer-only answer is not an illegality. National Dex
    allows every move the Pokémon learns in any generation."""
    return not (r.ok and isinstance(r.data, dict) and r.data.get("legal") is False and not r.data.get("legal_via_transfer")
                and not (natdex and r.data.get("gens_where_legal")))


# ---------------------------------------------------------------- fallback and node
def fallback_answer(items: list[EvidenceItem], route: Route) -> Answer:
    """Code-built answer when the model's reply stays invalid: the ok items' first lines with their citations."""
    ok = [i for i in items if i.ok and i.promoted]
    if not ok:
        return Answer(answer_type="abstain", answer="No supporting evidence was found for this question.",
                      confidence="low", flags=["composer_fallback"])
    lines = [f"[{i.id}] {next((ln for ln in i.content.splitlines() if ln.strip()), '')[:300]}" for i in ok]
    return Answer(answer_type="answer", answer="Evidence found:\n" + "\n".join(lines),
                  citations=[i.id for i in ok], confidence="low", flags=["composer_fallback"])


MACHINE_FLAGS = {"router_fallback", "planner_fallback", "composer_fallback", "critic_unresolvable", "critic_llm_down",
                 "budget_hit", "out_of_scope", "input_rejected"}


def machine_flag(f: str) -> bool:
    """A flag the system sets (the composer model once wrote free-text notes into `flags`)."""
    return f in MACHINE_FLAGS or f.startswith(("budget:", "degraded:"))


def _usage(r) -> dict:
    return {"tokens_in": r.usage.get("input_tokens", 0), "tokens_out": r.usage.get("output_tokens", 0),
            "cost_usd": r.cost_usd, "repaired": r.repaired}


class Composer:
    def __init__(self, client=None, prompt=None):
        self.client = client or get_client("pokesage-agent")
        self.prompt = prompt or prompts.load("composer", pinned=settings.load("agents").prompts)

    def compose(self, state: GraphState) -> tuple[Answer, dict]:
        route, mode = state["route"], state.get("mode", "benchmark")
        meta = {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "repaired": False, "schema_first_try": True, "fallback": False}
        guard = state.get("guard") or {"ok": True}
        if not guard.get("ok", True):   # rejected input: nothing for a model to read
            return Answer(answer_type="abstain", answer=f"The question was rejected: {guard.get('reason')}.",
                          confidence="low", flags=["input_rejected"]), meta
        if route.out_of_scope:
            return Answer(answer_type="abstain", answer=OUT_OF_SCOPE_TEXT, confidence="high", flags=["out_of_scope"]), meta
        items = state.get("evidence", [])
        crit = state.get("critique")
        user = (f"Question: {state['question']}\nMode: {mode}\n"
                f"Route: intents={route.intents} games={route.games} gens={route.gens} game_dependent={route.game_dependent}\n\n"
                f"Evidence:\n{render_evidence(items)}")
        if crit and crit.failed:
            user += "\n\nFailed checks on your previous draft (fix these):\n" + "\n".join(f"- {f}" for f in crit.failed)
        r = self.client.chat([{"role": "system", "content": self.prompt.render()}, {"role": "user", "content": user}],
                             output=Answer, prompt_id=self.prompt.id, node="composer", question_id=state.get("qid"),
                             **({"model": compose_model()} if compose_model() else {}))   # the hybrid (plan 29)
        meta.update(_usage(r))
        if r.parsed is None:
            meta.update(fallback=True, schema_first_try=False)
            return fallback_answer(items, route), meta
        meta["schema_first_try"] = not r.repaired
        a = r.parsed
        a = a.model_copy(update={"flags": [f for f in a.flags if machine_flag(f)]})
        if mode == "benchmark" and route.game_dependent and GAME_DEPENDENT_ASSUMPTION not in a.assumptions:
            a = a.model_copy(update={"assumptions": [*a.assumptions, GAME_DEPENDENT_ASSUMPTION]})
        return a, meta

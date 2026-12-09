"""Three gates between a generated sample and the training set, cheapest first:

1. **Checks** (code, free): numbers in the answer must appear in the source or the question, no held-out
   games, no "according to the text", reasoning only where the tier wants it, traps quote real source lines.
2. **Judge** (optional, `models.judge`; off by default): an OpenRouter model that reads source and sample.
3. **Spot check** (by hand in a Claude chat session, `/synth-review`): a small blind sample, to tune prompts.

A slot that fails gate 1 or 2 is regenerated once (the reason is passed back to the generator), then dropped.
Everything is recomputed from files, so this can run any number of times.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from pokesage.kb.numbers import fmt
from pokesage.merge.novelty import grams

from . import context
from .manifest import make_batch, pack
from .worker import write_atomic

NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
META = re.compile(r"(?i)\b(?:according to|based on|as (?:stated|mentioned|described) in) (?:the|this) "
                  r"(?:text|source|dossier|document|passage|page|context|information|article|data)\b|"
                  r"\bthe (?:provided|given|above) (?:text|source|information|context|passage)\b|"
                  r"\b(?:the|this) (?:dossier|source|passage|set analysis)\b|\bas mentioned\b|\bthe text says\b|"
                  r"\b(?:from|in|per) (?:the )?source\b|\bsource\b(?! of\b)|\bwrite-?up\b|\bmove bullets\b|"
                  r"\b(?:it|the (?:analysis|set|description|section|guide|text|\w+ section))\s+(?:also\s+|explicitly\s+)?(?:notes|states|says|lists|mentions|calls out|describes|advises|recommends)\b|"
                  r"\bdescription (?:explicitly )?(?:states|says)\b|\bthe analysis\b|\*{0,2}evidence:|"
                  # 2026-11-07 round 2: "the entry lists", "is listed at", "the roster explicitly lists", "entries specify"
                  # not "Crystal's entry states" / "Pokédex entry": those are in-game text, not the source
                  r"(?<!'s )(?<!’s )(?<!dex )\b(?:entry|entries|roster|section|listing|table|trainer lists)\b[^.\n]{0,40}?\b(?:explicitly )?(?:lists|specif(?:y|ies)|states?|shows?)\b|"
                  r"\b(?:is|are) (?:explicitly )?listed (?:at|as|for|with|in|under)\b|\blisted under\b|\bgame data specifies\b|"
                  r"\bconfirm (?:it )?and (?:state|explain)\b|\bL[1-4] needs\b|"
                  # CommandCode smoke: "its listed ability", "in that same list", "listed without", "flagged as available"
                  r"\blisted (?:ability|abilities|moves?|items?|types?|typing|matchups?|stats?|once|team|without|with|as)\b|\btrivia (?:line|list|states|says|notes|names)\b|\brequirement listed\b|\bnamed as (?:capable|able|the only)\b|\btrivia:|\b(?:gen(?:eration)?s?\s*[\dIVX]+(?:\s*(?:[–-]|through|to)\s*(?:gen(?:eration)?\s*)?[\dIVX]+)?|all|both|either)\s+lists?\b(?! of)|\b(?:stats?|data|info|matchup|immunity|weakness|resistance)\s+(?:block|list)s?\b|\b(?:biology|trivia|lore)\s+notes\b|\blisting\b|\bgiven (?:elsewhere|for it)\b|\b(?:only )?listed (?:for|relatives?)\b|\bonly listed\b|\blisted (?:are|is|members?)\b|\b(?:one|the) listed\b|\b(?:reward |dialogue )?text names\b|\bstated (?:exception|rule|value|reason)\b|\b(?:region|profile|data|info)\s+line\b|\b(?:same|that) list\b|"
                  # Sonnet judge test 2026-11-08: "Iron Island battle lists Lucario", "This is stated for", "on the list with"
                  r"\b(?:battle|fight|rematch|match|data)\s+(?:also\s+)?lists\b|\b(?:is|are|was|were) (?:explicitly )?stated\b|\bon the list\b|\b[A-Z0-9]{1,5}/[A-Z0-9]{1,5} list\b|\bflagged as\b|"
                  # Luna mechanic L4 spot check 2026-11-21 (13 of 105 failed for these): "the stated exemptions", "its listed
                  # rental set", "is described as", "given here", "in the available facts", "the chart includes", "game data"
                  r"\b(?:stated|listed)\b(?! in the (?:Pokédex|game))|\bdescribed as\b|\b(?:given|established|shown) here\b|"
                  r"\bavailable (?:facts|information|data)\b|\bthe chart (?:includes|shows|lists)\b|\bthe named (?:locations|games|Pokémon)\b|\bgame data\b|"
                  # wave 3 spot check 2026-11-08: "no listed base power", "battle properties state", "is named as one of them", "evasion is not mentioned"
                  r"\bno (?:\w+ )?(?:change |hazard change )?listed\b|\bown listed\b|\b(?:battle )?properties (?:state|include|say|list)\b|\bnamed as one\b|\b(?:is|are|was|were) not mentioned\b|"
                  # wave 6 spot check 2026-11-08: "The question asks about Ruby", "encounter table sets", "species notes call", "rows list", "the split is given as"
                  r"\bthe question (?:asks|is asking|wants|specifies|names|says)\b|\btable (?:sets|lists|shows|gives|has|says)\b|\bnotes? (?:call|calls|say|says|mention|mentions)\b|"
                  r"\bthe wording (?:does|doesn|did)\b|\brows? (?:list|lists|show|shows|give|gives|says?)\b|\b(?:split|rate|order|list) is given as\b|\b(?:part|section) list\b|"
                  r"\b(?:versions?|games?|red|blue|yellow|gold|silver|crystal|ruby|sapphire|emerald|firered|leafgreen|diamond|pearl|platinum|heartgold|soulsilver|sun|moon|sword|shield|scarlet|violet)\s+lists?\b(?! of)|"
                  # wave 7 spot check 2026-11-09: "For the two with data here", "sit in the GBA row", "Check the Fire/Fighting claim"
                  r"\bdata here\b|\bsits? in the [\w/ ]{1,20} row\b|\bcheck the [\w/ ]{1,30} claim\b|"
                  r"\blisted at\b|\b(?:two|three|four|five|six|seven|eight|nine|ten|\d+) listed\b|\b(?:his|her|their|its) list\b")  # prompt instructions leaking into reasoning
MD = re.compile(r"[*_`#|>\[\]]")


@functools.cache
def names() -> re.Pattern[str]:
    """Every Pokémon, move, ability and item name of 4+ characters (shorter ones, like "Cut" and "Hex", are also
    plain words). Case-sensitive: "Protect" the move, not "protect" the verb."""
    rows = csv.DictReader((context.TABLES / "entities.csv").open(encoding="utf-8"))
    vocab = {r["name"] for r in rows if r["kind"] in ("pokemon", "move", "ability", "item") and len(r["name"]) > 3}
    return re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(n) for n in sorted(vocab, key=len, reverse=True))
                      + r")(?![\w-])")


def ungrounded_names(text: str, known: str) -> list[str]:
    """Names in `text` that `known` (source + question) never mentions. A name opening a sentence or line is
    skipped: "Rest assured", "Return to the Pokémon Center" would read as the moves."""
    low = known.lower()
    return sorted({m.group(0) for m in names().finditer(text)
                   if m.group(0).lower() not in low and not re.search(r"(?:^|[.!?:]\s+|\n[-*\s]*)$", text[:m.start()])})


def _nums(text: str) -> set[str]:
    return {n.replace(",", "").removesuffix(".0") for n in NUM.findall(text)}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", MD.sub(" ", text.lower())).strip()


def quoted(evidence: str, source: str) -> bool:
    """Is the evidence really from the source? Each piece of it must be, since a model often quotes two
    separate lines (a sentence and a table row) in one field: joined, they match nothing contiguous."""
    pieces = [p for p in re.split(r"\n+| \| ", evidence) if len(_norm(p)) > 15]
    if not pieces:
        return False
    known, src_grams = _norm(source), grams(source)
    for p in pieces:
        if _norm(p) in known:
            continue
        g = grams(p)  # long piece with no exact match: most of its 5-grams must be the source's
        if not g or len(g & src_grams) / len(g) < 0.8:
            return False
    return True


def names_game(q: str, games: list[str], gens: list[str]) -> bool:
    """Does the question say which game it means? A word of the game id ("ruby-sapphire" -> ruby, sapphire)
    or the generation number next to "gen"."""
    low = q.lower()
    words = {w for g in games for w in g.split("-") if len(w) > 2}
    return any(re.search(rf"\b{re.escape(w)}\b", low) for w in words) or \
        any(re.search(rf"\bgen(?:eration)?\s*{re.escape(g)}\b", low) for g in gens)


def problems(s: dict, source: str, games: list[str] | None = None, gens: list[str] | None = None,
             held_out: bool = False) -> list[str]:
    """What is wrong with one sample, by rule. An empty list means it goes to the judge. `games`/`gens` are the
    job's: a walkthrough is about one game, and a question that doesn't name it is ambiguous (pilot: 7 fails)."""
    out = []
    q, r, a = s.get("question", "").strip(), s.get("reasoning", "").strip(), s.get("answer", "").strip()
    if not q or not a:
        return ["empty question or answer"]
    tier = s["complexity"][:2]
    if not held_out and context.holdout().search(f"{q}\n{r}\n{a}"):  # the eval set's held-out stratum is about them
        out.append("names held-out content (Z-A / Mega Dimension / Champions)")
    if META.search(f"{r}\n{a}"):
        out.append("talks about the source text")
    if tier in ("L3", "L4") and not r:
        out.append(f"{tier} needs reasoning")
    if "<think>" in f"{r}{a}":
        out.append("contains <think> tags; reasoning goes in its own field")
    known = _nums(source) | _nums(q)
    checked = a if tier == "L4" else f"{r}\n{a}"  # L4 reasoning may compute (speed tiers); its answer may not
    cited = [float(n) for n in _nums(checked) & known]
    # free: small counts (2 moves, Gen 4), and arithmetic on numbers the source gives ("SpA rose by 20",
    # "₽32 × 15 = ₽480"). Whether the arithmetic is the right thing to compute is the judge's call.
    derived = {fmt(f(x, y), 2) for x in cited for y in cited
               for f in (lambda a, b: abs(a - b), lambda a, b: a + b, lambda a, b: a * b)}
    bad = sorted(n for n in _nums(checked) - known if float(n) > 9 and n not in derived)
    if bad:
        out.append(f"numbers not in source: {', '.join(bad[:5])}")
    if stray := ungrounded_names(checked, f"{source}\n{q}"):  # the pilot's top fail: a claim not in the source
        out.append(f"names not in source: {', '.join(stray[:5])}")
    needs_evidence = bool(s.get("premise")) or (tier == "L3" and (s.get("twin") or s["persona"].startswith("P4")))
    if needs_evidence and not quoted(s.get("evidence", ""), source):
        out.append("evidence missing or not quoted from the source")
    if s.get("used_alias") and s["used_alias"].lower() not in q.lower():
        out.append("used_alias not in the question")
    if s.get("doc_type") == "walkthrough" and games and len(games) == 1 and not names_game(q, games, gens or []):
        out.append("question does not name the game")
    if tier == "L4" and len(a.split()) < 25:  # spot check 2026-11-07: one-line "strategy" answers (25: pilot had good 28-39 word ones)
        out.append("L4 answer too thin")
    limit = 450 if tier == "L4" else 300
    if len(a.split()) > limit or len(q.split()) > 80:
        out.append("too long")
    return out


CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
SELF_ID = re.compile(r"\b(as an ai|language model|i am qwen|i'm qwen|alibaba)\b", re.I)
SOURCE_TALK = re.compile(r"\b(the|these|those|my) (notes?|source|sources|passage|page|document|excerpt|text above)\b|according to the (text|page)", re.I)
ANSWER_TALK = re.compile(r"\b(?:the |a )?(given|provided|expected|reference|correct|gold) answer\b|as the answer states", re.I)   # not bare "gold": it is also a game (Gold, Silver) and an item
# Talk about the teacher's hidden instructions (plan 38, E25): DeepSeek narrated ours in 42/200 C2 thinks ("Need not mention
# requirements. Ensure JSON only."), Qwen in 0/200. Not "JSON" or "schema": the student's own request asks for a JSON object.
# Not bare "requirement(s)": it is game text too (badge, evolution requirements).
META_TALK = re.compile(
    r"\b(?:extra|these|the|two) requirements? (?:say|says)\b|\bmention (?:of )?(?:the |these |any )?(?:requirements?|example|instructions?|rules?|prompt)\b"
    r"|\brequirements?: |\binstructions? (?:say|says|tell|want|ask)\b|\b(?:this|an) example\b(?! of)|\btraining (?:example|data|row)"
    r"|\b(?:as stated in|according to) (?:the |these )?(?:instructions?|rules?|prompt)\b|\b(?:re-?read(?:ing)?|checking) (?:the )?(?:rules?|instructions?)\b|\bthe rules say\b"
    r"|\bthe system prompt\b|\bextra rules?\b|\bthe (?:task|prompt) (?:says|asks|wants)\b|\btreat any name\b|\bfill (?:it |them )?in from memory\b", re.I)
CONSTANTS = {"0.25", "0.5", "1.5", "2", "4", "50", "100", "31", "252", "510", "6", "8", "10", "20", "25"}  # type multipliers, STAB/crit, levels, IV/EV caps

_CITE_TAIL = re.compile(r"(?:\s*\[E\d+(?:\s*,\s*E\d+)*\])+$")
_INCH_MARK = re.compile(r'\d+(?:\.\d+)?"')
_DANGLING_STOP = re.compile(r"(?:^|\s)(?:the|a|an|of|in|to|for|with|and|or|under|from)$", re.I)
_TERM_PUNCT = re.compile(r'[.?!]["”’\')\]]*(?:\*{1,2}|`)?$')
_LIST_PAREN = re.compile(r"(?:^|\s)(?:\d{1,2}|[a-zA-Z])$")


def _unbalanced_parens(text: str) -> bool:
    depth = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                if _LIST_PAREN.search(text[max(0, i - 3):i]):
                    continue
                return True
            depth -= 1
    return depth != 0


def answer_truncation_problems(text: str) -> list[str]:
    """Catch mid-sentence or malformed answer endings (e.g. Qwen3.8-Flash stopping early with finish='stop')."""
    out = []
    if text != text.rstrip() or "\t" in text:
        out.append("answer has trailing whitespace or tab padding")
    s = _CITE_TAIL.sub("", text.rstrip()).rstrip()
    if not s:
        return ["empty answer"]
    if _DANGLING_STOP.search(s):
        out.append(f"answer ends on dangling word: {s.split()[-1]!r}")
    elif not _TERM_PUNCT.search(s):
        out.append("answer missing terminal punctuation")
    if _unbalanced_parens(text):
        out.append("answer has unbalanced parentheses")
    q_s = _INCH_MARK.sub("", text)
    if q_s.count('"') % 2 != 0 or q_s.count("“") != q_s.count("”"):
        out.append("answer has unbalanced quotes")
    return out


def _derived(known: set[str]) -> set[str]:
    """Numbers one step from the notes: a sum, difference or product of two of them, or one times a mechanics multiplier
    (rounded both ways), so working like "252 + 252 = 504" or "65 x 1.5 = 97" is not an invented fact."""
    vals = []
    for n in known:
        try:
            vals.append(float(n))
        except ValueError:
            pass
    vals = sorted(set(vals))[:80]
    mult = [float(c) for c in CONSTANTS]
    out = {a + b for a in vals for b in vals} | {abs(a - b) for a in vals for b in vals} | {a * b for a in vals for b in vals[:40]} \
        | {a * m for a in vals for m in mult}
    whole = {int(x) for x in out if x == int(x)} | {int(x // 1) for x in out if x != int(x)} | {int(x // 1) + 1 for x in out if x != int(x)}
    return {f"{x:g}" for x in out} | {str(x) for x in whole}


def rationale_problems(think: str, source: str, gold: str, question: str, lo: int = 300, hi: int = 3000) -> list[str]:
    """Why a C1 hindsight think (the teacher saw the question, the gold answer and a page) is not trainable. Empty = keep.
    Grounding is against source + gold + question, not the open web: the think must not add facts the teacher was not shown.
    shortcut: any integer 0-10 passes the number check (counts are common words), as does one step of arithmetic on the notes'
    numbers; upgrade if a pilot read finds invented counts or wrong working."""
    if not think.strip():
        return ["empty"]
    known, out = f"{source}\n{gold}\n{question}", []
    n = context.tokens(think)
    if n < lo or n > hi:
        out.append(f"length {n} outside {lo}-{hi}")
    for tag, rx in (("cjk", CJK), ("self-id", SELF_ID), ("source talk", SOURCE_TALK), ("answer talk", ANSWER_TALK), ("meta", META_TALK)):
        if m := rx.search(think):
            out.append(f"{tag}: {m.group(0)!r}")
    if bad := ungrounded_names(think, known):
        out.append(f"name not in the notes: {', '.join(bad[:5])}")
    if bad := ungrounded_numbers(think, known):
        out.append(f"number not in the notes: {', '.join(bad[:5])}")
    return out


def turn_think_problems(think: str, seen: list[str], question: str, lo: int, hi: int, *, allow_names: bool = False) -> list[str]:
    """Why one C4/C5 per-turn think is not trainable (plan 38). `seen`: the tool results returned before this turn, so a
    hindsight think may not use a later result. Turn 0 (no tool output yet) allows entity/alias names with `allow_names=True`,
    still checking numbers."""
    if not think.strip():
        return ["empty"]
    known, out = question + "\n" + "\n".join(seen), []
    n = context.tokens(think)
    if n < lo or n > hi:
        out.append(f"length {n} outside {lo}-{hi}")
    for tag, rx in (("cjk", CJK), ("self-id", SELF_ID), ("answer talk", ANSWER_TALK), ("meta", META_TALK)):
        if m := rx.search(think):
            out.append(f"{tag}: {m.group(0)!r}")
    if not allow_names and (bad := ungrounded_names(think, known)):
        out.append(f"name not seen yet: {', '.join(bad[:5])}")
    if bad := ungrounded_numbers(think, known):
        out.append(f"number not seen yet: {', '.join(bad[:5])}")
    return out


def ungrounded_numbers(text: str, known: str) -> list[str]:
    """Numbers in `text` that `known` never gives, one step of arithmetic on its numbers, a mechanics constant or 0-10."""
    have = _nums(known)
    return sorted(x for x in _nums(text) - have - CONSTANTS - _derived(have) if not (x.isdigit() and int(x) <= 10))


def grounded_problems(answer: dict, think: str, contexts: list[dict], question: str, lo: int = 300, hi: int = 3000) -> list[str]:
    """Why a C2 row (the teacher answered from `contexts`; `answer` is the Answer as a dict, `think` its thinking or "") is not
    trainable. Every name and number in the answer and the think must be in the question or the sources (or be arithmetic on
    them); citations must be ids that were shown; an answer with no citation needs its assumptions to say so."""
    known = question + "\n" + "\n".join(f"{c.get('header', '')}\n{c.get('root', '')}\n{c['text']}" for c in contexts)
    valid, out = {f"E{i}" for i in range(1, len(contexts) + 1)}, []
    bad_cite = [c for c in answer.get("citations", []) if c.strip("[] ").upper() not in valid]
    if bad_cite:
        out.append(f"citation not shown: {', '.join(bad_cite)}")
    if answer["answer_type"] == "answer" and not answer.get("citations") and not answer.get("assumptions"):
        out.append("answer cites nothing and assumes nothing")
    for tag, text in (("answer", answer["answer"]), ("think", think)):
        for what, rx in (("cjk", CJK), ("self-id", SELF_ID)) + ((("meta", META_TALK),) if tag == "think" else ()):
            if m := rx.search(text):
                out.append(f"{tag} {what}: {m.group(0)!r}")
        if bad := ungrounded_names(text, known):
            out.append(f"{tag} name not in the sources: {', '.join(bad[:5])}")
        if bad := ungrounded_numbers(text, known):
            out.append(f"{tag} number not in the sources: {', '.join(bad[:5])}")
    out.extend(answer_truncation_problems(answer["answer"]))
    if think:
        n = context.tokens(think)
        if n < lo or n > hi:
            out.append(f"think length {n} outside {lo}-{hi}")
    return out


def grounding(job: dict) -> str:
    """What a sample may draw on: the source, plus an L4 job's reference facts (facts.py)."""
    return f"{job['source']}\n{job['facts']}" if job.get("facts") else job["source"]


def _batches(root: Path, sub: str) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / sub).glob("*.json"))}


def check(root: Path) -> int:
    """Gate 1 for every generated batch not yet checked -> checked/<batch>.jsonl. Missing slots and half
    twins are recorded too, so they get regenerated."""
    n = 0
    for raw in sorted((root / "raw").glob("*.jsonl")):
        dst = root / "checked" / raw.name
        if dst.exists():
            continue
        batch = json.loads((root / "batches" / f"{raw.stem}.json").read_text(encoding="utf-8"))
        sources = {j["job_id"]: grounding(j) for j in batch["jobs"]}
        jobs = {j["job_id"]: j for j in batch["jobs"]}
        rows = [json.loads(line) for line in raw.open(encoding="utf-8")]
        seen: set = set()  # 2026-11-08: a model returned one slot twice; keep the first copy only
        rows = [r for r in rows if not ((k := (r.get("slot_key"), r.get("twin_part", 0))) in seen or seen.add(k))]
        got = defaultdict(list)
        for row in rows:
            for k in ("question", "reasoning", "answer", "evidence"):  # a model may omit a field: build reads them
                row[k] = row.get(k) or ""
            got[row["slot_key"]].append(row)
            # an L1/L2 answer with reasoning is repaired, not failed: the contract says the think block is
            # empty there, and dropping the field costs nothing, where a retry costs a call
            if row["complexity"][:2] in ("L1", "L2") and row.get("reasoning"):
                row["reasoning"], row["repaired"] = "", "dropped reasoning (tier has no think block)"
            j = jobs[row["job_id"]]
            row["problems"] = [] if row.get("skip") else problems(row, sources[row["job_id"]], j["games"], j["gens"],
                                                                 j.get("held_out", False))
        for j in batch["jobs"]:
            for s in j["slots"]:
                key = f"{j['job_id']}/{s['slot']}"
                parts = got.get(key, [])
                if not parts:
                    rows.append({"id": f"{key}.0@{batch['model']}.{batch['attempt']}", "slot_key": key,
                                 "missing": True,
                                 "model": batch["model"], "attempt": batch["attempt"],  # model: so the retry isn't ""
                                 "problems": ["slot missing from output"]})
                elif s["twin"] and not any(p.get("skip") for p in parts) and \
                        sorted(p["twin_part"] for p in parts) != [1, 2]:
                    for p in parts:
                        p["problems"].append("twin needs exactly parts 1 and 2")
        write_atomic(dst, rows)
        n += 1
    return n


def plan_judging(root: Path, judges: list[str], batch_tokens: int, max_samples: int | None = None) -> int:
    """Gate 2: put every clean, not-yet-judged sample into one judge batch per judge in `judges` (a named pilot
    adds a second, cheap judge so its agreement with the primary one can be measured). A sample is queued per
    judge: already judged by that judge, or waiting in one of its unfinished batches.

    The judge sees short blind ids (s1, s2, ...); the batch's `id_map` holds blind -> real, and records() swaps
    them back when the verdict arrives. Real ids end with @<model> (see worker.records), so without this the
    judge would know exactly which generator wrote each sample. Samples of one source chunk are shuffled, so
    a model's answers are not always in the same position."""
    judged: dict[str, set] = defaultdict(set)  # id -> judges that already returned a verdict for it
    for f in sorted((root / "judged").glob("*.jsonl")):
        for row in map(json.loads, f.open(encoding="utf-8")):
            judged[row["id"]].add(row.get("judge") or f.stem.split("-")[1])  # old files: id's second token
    queued: dict[str, set] = defaultdict(set)  # id -> judges with an unfinished batch holding it
    for bid, b in _batches(root, "judge_batches").items():
        if (root / "judged" / f"{bid}.jsonl").exists():
            continue
        blind = b.get("id_map") or {s["id"]: s["id"] for j in b["jobs"] for s in j["samples"]}
        for j in b["jobs"]:
            for s in j["samples"]:
                queued[blind[s["id"]]].add(b["model"])
    gens = _batches(root, "batches")
    by_job: dict[tuple[str, str], dict] = {}  # (job_id, judge) -> job
    for f in sorted((root / "checked").glob("*.jsonl")):
        sources = {j["job_id"]: j for j in gens[f.stem]["jobs"]}
        for row in map(json.loads, f.open(encoding="utf-8")):
            if row["problems"] or row.get("skip") or row.get("missing"):
                continue
            done = judged.get(row["id"], set()) | queued.get(row["id"], set())
            for judge in judges:
                if judge in done:
                    continue
                src = sources[row["job_id"]]
                job = by_job.setdefault((row["job_id"], judge), {"job_id": row["job_id"], "source": src["source"],
                                                                 "facts": src.get("facts", ""), "samples": []})
                job["samples"].append({**{k: row.get(k) for k in ("id", "question", "reasoning", "answer", "premise",
                                                                  "persona", "complexity")},
                                       **{k: row[k] for k in ("qtype", "difficulty") if k in row}})  # eval v3
    (root / "judge_batches").mkdir(exist_ok=True)
    made = 0
    for judge in judges:
        cur, n_samples = [], 0
        for job in [j for k, j in sorted(by_job.items()) if k[1] == judge] + [None]:
            full = cur and (job is None or len(cur) >= 32
                            or (max_samples and n_samples + len(job["samples"]) > max_samples)
                            or sum(context.tokens(j["source"]) for j in cur) + context.tokens(job["source"])
                            > batch_tokens)
            if full:
                bjobs, blind = [], {}
                for j in cur:  # blind the ids and shuffle, so the judge cannot tell or guess the generator
                    samples = []
                    rng = random.Random(f"{j['job_id']}/{judge}")
                    order = list(range(len(j["samples"])))
                    rng.shuffle(order)
                    for k in order:
                        s = j["samples"][k]
                        code = f"s{len(blind) + 1}"
                        blind[code] = s["id"]
                        samples.append({**s, "id": code})
                    bjobs.append({**j, "samples": samples})
                bid = f"judge-{judge}-{hashlib.sha1(json.dumps([bjobs, blind], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]}"
                (root / "judge_batches" / f"{bid}.json").write_text(json.dumps(
                    {"batch_id": bid, "kind": "judge", "model": judge, "attempt": 1, "jobs": bjobs,
                     "id_map": blind}, ensure_ascii=False), encoding="utf-8")
                made += 1
                cur, n_samples = [], 0
            if job is not None:
                cur.append(job)
                n_samples += len(job["samples"])
    return made


def slot_states(root: Path, judge: str | None = None, code_only: bool = False) -> dict[tuple[str, str], dict]:
    """(slot_key, model) -> {"state": pass|fail|pending|skip, "attempt", "rows", "reason"}, latest attempt.

    Keyed by model as well as slot, because the pilot runs the same slot on several models to compare them:
    merged, one model's bad sample would fail the other's good one and the pass rates would be meaningless.
    `judge` keeps a shadow judge's verdicts (a second judge on the same samples) out of the pass/fail states;
    old files without a judge field count as the file name's judge model. `code_only` (no LLM judge configured):
    a code-clean sample passes without a verdict; a spot-check verdict of fail still fails it."""
    verdicts = {}
    for f in sorted((root / "judged").glob("*.jsonl")):
        for v in map(json.loads, f.open(encoding="utf-8")):
            if judge and (v.get("judge") or f.stem.split("-")[1]) != judge:
                continue
            verdicts[v["id"]] = v
    by_slot: dict[tuple[str, str], dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for f in sorted((root / "checked").glob("*.jsonl")):  # sorted: build is reproducible
        for row in map(json.loads, f.open(encoding="utf-8")):
            by_slot[(row["slot_key"], row.get("model", ""))][row["attempt"]].append(row)
    out = {}
    for key, attempts in by_slot.items():
        n = max(attempts)
        rows = attempts[n]
        reasons = [p for r in rows for p in r["problems"]]
        reasons += [verdicts[r["id"]]["reason"] for r in rows
                    if r["id"] in verdicts and verdicts[r["id"]]["verdict"] == "fail"]
        if any(r.get("skip") for r in rows):
            state = "skip"
        elif reasons:
            state = "fail"
        elif code_only or all(r["id"] in verdicts for r in rows):
            state = "pass"
        else:
            state = "pending"
        out[key] = {"state": state, "attempt": n, "rows": rows, "reason": "; ".join(reasons)[:300]}
    return out


def plan_retries(root: Path, max_attempts: int, judge: str | None = None, code_only: bool = False) -> int:
    """Failed slots with attempts left -> new generation batches with only those slots, each told what was
    wrong last time. retries.jsonl remembers what was already scheduled, so nothing is scheduled twice."""
    done_path = root / "retries.jsonl"
    scheduled = {line.strip() for line in done_path.open(encoding="utf-8")} if done_path.exists() else set()
    gens = _batches(root, "batches")
    plan = {(j["job_id"], s["slot"]): (b, j, s) for b in gens.values() for j in b["jobs"] for s in j["slots"]}
    groups: dict[tuple[str, str, int], dict[str, dict]] = defaultdict(dict)
    new_keys = []
    for (key, model), st in slot_states(root, judge, code_only).items():
        tag = f"{key}#{model}@{st['attempt'] + 1}"
        if st["state"] != "fail" or st["attempt"] >= max_attempts or tag in scheduled:
            continue
        job_id, slot = key.rsplit("/", 1)
        b, j, s = plan[(job_id, int(slot))]
        g = groups[(b["bucket"], model, st["attempt"] + 1)]  # the row's model, not the batch's: see slot_states
        g.setdefault(job_id, {**j, "slots": []})["slots"].append({**s, "avoid": st["reason"]})
        new_keys.append(tag)
    n = 0
    for (bucket, model, attempt), js in groups.items():
        # call-sized like first attempts (2026-11-08: one 129-job retry batch kept truncating)
        for chunk in pack(list(js.values()), context.config()):
            b = make_batch(bucket, model, chunk, attempt)
            (root / "batches" / f"{b['batch_id']}.json").write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
            n += 1
    with done_path.open("a", encoding="utf-8") as f:
        f.writelines(k + "\n" for k in new_keys)
    return n


def passed(root: Path, judge: str | None = None, code_only: bool = False) -> list[dict]:
    """Every sample of every slot that passed all gates (both parts of a twin)."""
    return [r for st in slot_states(root, judge, code_only).values() if st["state"] == "pass" for r in st["rows"]]

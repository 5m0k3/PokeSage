"""data/processed/<wikis> + dossiers + Smogon -> data/merged/unstructured/, one copy of each fact.

Source ranking (how reliable and complete each one is for the games we cover):
  1  Bulbapedia (pages and the dossiers built from it), Smogon for competitive strategy: copied whole
  2  Serebii: only what rank 1 lacks
  3  StrategyWiki, then Fandom: only what ranks 1-2 lack

"Lacks" is decided per section (H2, or H3 inside a long H2) by novelty.py: a section is kept when under
half of its word 5-grams already appear in accepted text and it adds at least 40 new words. A page whose
topic already has a rank-1 page (Fandom's Drifloon next to dossiers/pokemon/drifloon.md) contributes its
new sections as a supplement linked to that page; a page with no counterpart is written whole when most of
it is new, else just its new sections. Every decision is logged in merge_decisions.csv.

Every document gets the same metadata (front matter, and a row in index.jsonl): source, rank, topics and
`use` (both | rag | eval), which says whether it may feed fine-tuning samples (see README.md).
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from pokesage.process.common import FRESH, MERGED, PROCESSED, front_matter, log, slug, write_csv

from pokesage.process.scope import drop_empty_headings

from . import review
from .novelty import Index, content, new_sentences, sections

OUT = MERGED / "unstructured"
OWNED = {"dossiers", "strategy"}  # written by their own builders (kb/dossiers.py, process/smogon.py): never wiped here
NEW_MAX, MIN_NEW_WORDS, WHOLE_PAGE, COPY = 0.5, 15, 0.6, 0.9  # 15 words: a one-line trivia point still counts

BULBA_FOLDER = {"mechanics": "mechanics", "game": "games", "walkthrough": "walkthroughs", "npc": "characters",
                "reference": "reference", "glitch": "tricks/glitches", "trainer_class": "characters/trainer-classes"}
FANDOM_ENTITY = {"species": "pokemon", "location": "location", "item": "item", "move": "move"}
SW_GAME_PAGES = re.compile(r"^(?:controls|gameplay|pokedex|completing-the-pokedex|tms?|items|moves|characters|"
                           r"raising-champions|version-differences|differences|basics|pokemon|abilities|natures|"
                           r"breeding|contests|battle-tower|battle-frontier|post-game|postgame|trading|species-strategies.*)$")
SW_TRICKS = re.compile(r"secret|glitch|trick|cheat|easter-egg|exploit")
SW_SKIP = re.compile(r"^(?:table-of-contents|walkthrough-summary|index)$")
SEREBII_SKIP = {"serialcode"}  # event lists whose entries were images: only boilerplate is left
# Bulbapedia pages left out after the sanity check (docs/merging.md): banned-word regex lists, character-encoding
# tables (private-use code points) and a glitch list whose markup didn't survive conversion.
DOSSIER_SOURCE = re.compile(r"\]\((https://bulbapedia(?:[^()\s]|\([^()\s]*\))+)\)")  # allows one (...) group: Gear_Grind_(move)
BULBA_DROP = re.compile(r"^(?:list-of-censored-words.*|.*character-encoding.*|"
                        r"list-of-glitch-trainers-in-trainer-house-caused-by-the-unown-method)$", re.I)
BULBA_NO_TABLES = {"type-type-chart"}  # its header row lost the type names; battle/type_chart_by_gen.csv has the chart
TEMPLATE_LINE = re.compile(r"^\{\{.*\}\}\**$", re.M)  # an unconverted wiki template on its own line

TOPIC_HEADINGS = [
    ("trivia", re.compile(r"(?i)\btrivia\b")),
    ("lore", re.compile(r"(?i)\b(?:biology|behavio(?:u)?r|physiology|habitat|origin|history|legend|lore|mythology|"
                        r"profile|personality|backstory|story)\b")),
    ("tips", re.compile(r"(?i)\b(?:tips?|strateg(?:y|ies)|how to|guide|recommended|best)\b")),
    ("tricks", re.compile(r"(?i)\b(?:secrets?|glitch(?:es)?|tricks?|cheats?|easter eggs?|exploits?)\b")),
    ("stats", re.compile(r"(?i)\b(?:base stats|stats|type effectiveness|learnset)\b")),
]
FOLDER_TOPICS = {"mechanics": ["mechanics"], "games": ["game"], "walkthroughs": ["walkthrough"], "tricks": ["tricks"],
                 "characters": ["character", "lore"], "reference": ["reference"], "strategy": ["strategy"],
                 "dossiers/pokemon": ["pokemon", "stats"], "dossiers/move": ["mechanics", "stats"],
                 "dossiers/ability": ["mechanics"], "dossiers/item": ["mechanics"], "dossiers/location": ["location"],
                 "dossiers/trainer": ["character"], "dossiers/character": ["character", "lore"],
                 "characters/trainer-classes": ["character"], "supplements": []}


# ------------------------------------------------------------------ documents
def parse(text: str) -> tuple[dict[str, Any], str]:
    """Front matter written by process/common.front_matter (JSON values, lists as "  - x") -> (fields, body)."""
    if not text.startswith("---\n"):
        return {}, text
    head, _, body = text[4:].partition("\n---\n")
    fields: dict[str, Any] = {}
    key = None
    for line in head.split("\n"):
        if line.startswith("  - ") and key:
            fields.setdefault(key, []).append(_value(line[4:]))
        elif ":" in line:
            key, _, v = line.partition(":")
            v = v.strip()
            fields[key] = _value(v) if v else []
    return fields, body


def _value(v: str) -> Any:
    """JSON values (process/common.front_matter); the dossiers also write bare ones ("kind: pokemon", "ndex: 6")."""
    try:
        return json.loads(v)
    except ValueError:
        return v


def table_share(body: str) -> float:
    lines = [l for l in body.split("\n") if l.strip()]
    return sum(l.lstrip().startswith("|") for l in lines) / max(len(lines), 1)


def topics_of(folder: str, body: str) -> list[str]:
    base = next((v for k, v in FOLDER_TOPICS.items() if folder == k or folder.startswith(k + "/")), [])
    heads = " ".join(l for l in body.split("\n") if l.startswith("#"))
    return list(dict.fromkeys(base + [t for t, rx in TOPIC_HEADINGS if rx.search(heads)]))


def is_formula(fields: dict[str, Any]) -> bool:
    """A formula dossier (kb/formulas.py): `kind: formula` as built, `doc_type: formula` once the metadata pass ran."""
    return "formula" in (fields.get("kind"), fields.get("doc_type"))


def use_of(fields: dict[str, Any], body: str) -> str:
    """eval: about games likely newer than the base model (held out of fine-tuning, decision D5);
    rag: mostly tables (better looked up than memorised); both: everything else."""
    if fields.get("fresh") or FRESH & set(fields.get("games") or []):
        return "eval"
    if is_formula(fields):  # formula dossiers: a lookup for the agent and tools, not training data
        return "rag"
    return "rag" if table_share(body) > 0.6 else "both"


class Writer:
    def __init__(self, rules: list[dict[str, Any]] | None = None) -> None:
        self.index: list[dict[str, Any]] = []
        self.used: set[Path] = set()
        self.rules = rules or []
        self.reviewed: list[list[str]] = []  # [page, action, written path, tables] for merge_decisions.csv

    def path(self, folder: str, name: str) -> Path:
        base = slug(name) or "page"
        p, i = OUT / folder / f"{base}.md", 2
        while p in self.used:
            p, i = OUT / folder / f"{base}-{i}.md", i + 1
        self.used.add(p)
        return p

    def write(self, folder: str, name: str, fields: dict[str, Any], body: str, rank: int,
              supplements: str = "") -> Path | None:
        """Write one document, after your review rules (configs/merge_review.yaml); None if a rule drops it."""
        planned = f"{folder}/{slug(name) or 'page'}.md"
        r = review.apply(self.rules, planned, body)
        if r.action:
            self.reviewed.append([planned, r.action, r.path or "", "; ".join(r.tables)])
        if r.path is None:
            return None
        folder, name, body = str(Path(r.path).parent), Path(r.path).stem, tidy(r.body)
        topics = topics_of(folder, body) + (["reference"] if r.tables else [])
        fields = {**fields, "rank": rank, "topics": list(dict.fromkeys(topics)), "use": use_of(fields, body),
                  "supplements": supplements or None, "tables": [f"structured/reference/{t}" for t in r.tables] or None}
        p = self.path(folder, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = front_matter(fields) + body.strip() + "\n"
        p.write_text(text, encoding="utf-8")
        self.record(p, fields, body, text)
        return p

    def record(self, p: Path, fields: dict[str, Any], body: str, text: str) -> None:
        rel = str(p.relative_to(OUT))
        folder = str(Path(rel).parent)
        self.index.append({"path": rel, "source": fields.get("source", ""), "rank": fields.get("rank"),
                           "title": fields.get("title") or fields.get("name") or p.stem,
                           "games": fields.get("games") or [], "gens": fields.get("gens") or [],
                           "topics": fields.get("topics") or topics_of(folder, body),
                           "use": fields.get("use") or use_of(fields, body),
                           "supplements": fields.get("supplements") or "", "tables": fields.get("tables") or [],
                           "tokens_est": len(text) // 4})


def docs(folder: Path) -> Iterator[tuple[Path, dict[str, Any], str]]:
    for p in sorted(folder.rglob("*.md")):
        fields, body = parse(p.read_text(encoding="utf-8"))
        yield p, fields, body


# ------------------------------------------------------------------ placement of lower-ranked pages
def game_of(fields: dict[str, Any]) -> str:
    return (fields.get("games") or ["misc"])[0]


def place(source: str, p: Path, fields: dict[str, Any]) -> tuple[str, str]:
    """(target folder, counterpart path relative to OUT or ""), or ("", "") to skip the page."""
    if source == "serebii":
        return ("", "") if p.stem in SEREBII_SKIP else (f"games/{game_of(fields)}", "")
    if source == "strategywiki":
        page = p.stem
        if SW_SKIP.match(page):
            return "", ""
        if SW_TRICKS.search(page):
            return "tricks/secrets", ""
        return (f"games/{game_of(fields)}" if SW_GAME_PAGES.match(page) else f"walkthroughs/{game_of(fields)}"), ""
    # fandom
    group = p.parent.name
    if group in FANDOM_ENTITY:
        kind = FANDOM_ENTITY[group]
        counterpart = f"dossiers/{kind}/{slug(fields.get('title', p.stem))}.md"
        return f"supplements/{kind}", counterpart if (OUT / counterpart).exists() else ""
    if group == "mechanics":
        counterpart = f"mechanics/{slug(fields.get('title', p.stem))}.md"
        return "mechanics", counterpart if (OUT / counterpart).exists() else ""
    return f"walkthroughs/{game_of(fields)}", ""


def assemble(kept: list[tuple[str, str]]) -> str:
    """Kept sections back into one body; an H3 piece of a split H2 gets its parent heading back once."""
    out, parent_done = [], set()
    for head, text in kept:
        if " › " in head and not text.startswith("## "):
            parent = head.split(" › ")[0]
            if parent not in parent_done and parent != "(intro)":
                out.append(f"## {parent}")
            parent_done.add(parent)
        out.append(text)
    return "\n\n".join(out)


def tidy(body: str) -> str:
    """Last cleanup before writing: leftover template lines, tables flattened into one huge line, empty headings."""
    body = TEMPLATE_LINE.sub("", body)
    body = "\n".join(l for l in body.split("\n")
                     if l.lstrip().startswith("|") or len(l) < 3000 or l.count("; ") < 20)
    return drop_empty_headings(body)


def same_text(body: str) -> int:
    """Hash of a body without its title line, to spot a page that is a verbatim copy of a dossier."""
    return hash(re.sub(r"^# .*\n", "", body.strip()).strip())


def known_words(p: Path) -> set[str]:
    """Content words of a page's body. The front matter stays out: the metadata pass rewrites it (games, topics),
    and counting it made the sentence dedupe depend on whether the merge had already run once."""
    return content(parse(p.read_text(encoding="utf-8"))[1])


def merge_source(source: str, rank: int, index: Index, w: Writer, decisions: list[list[Any]], stats: Counter) -> None:
    for p, fields, body in docs(PROCESSED / source):
        if p.name == "excluded.csv":
            continue
        folder, counterpart = place(source, p, fields)
        title = fields.get("title") or p.stem
        if not folder:
            decisions.append([source, title, "(page)", "", "", "dropped: navigation or empty page", ""])
            stats[f"{source}:pages_dropped"] += 1
            continue
        secs = sections(body)
        if counterpart:  # adding to a known page: drop sentences that only paraphrase it (novelty.new_sentences)
            known = known_words(OUT / counterpart)
            secs = [(h, new_sentences(t, known)) for h, t in secs]
            secs = [(h, t) for h, t in secs if t]
        scored = [(h, t, *index.score(t)) for h, t in secs]
        kept = [(h, t) for h, t, c, new in scored if c < NEW_MAX and new >= MIN_NEW_WORDS]
        words_all = sum(len(t.split()) for _, t in secs) or 1
        words_kept = sum(len(t.split()) for _, t in kept)
        whole = not counterpart and words_kept / words_all > WHOLE_PAGE
        if whole:  # the page as written, minus sections that are near-verbatim copies of accepted text
            out_body = f"# {title}\n\n" + assemble([(h, t) for h, t, c, _ in scored if c < COPY])
            kept = [(h, t) for h, t, c, _ in scored if c < COPY]
        elif kept:
            out_body = f"# {title}\n\n" + assemble(kept)
        else:
            out_body = ""
        target = ""
        if out_body:
            name = f"{Path(counterpart).stem if counterpart else p.stem}.{source}" if folder.startswith("supplements") else p.stem
            written = w.write(folder, name, {**fields, "source": source}, out_body, rank, counterpart)
            target = str(written.relative_to(OUT)) if written else "(dropped in review)"
            index.add(out_body)
            stats[f"{source}:pages_whole" if whole else f"{source}:pages_partial"] += 1
        else:
            stats[f"{source}:pages_dropped"] += 1
        for h, t, c, new in scored:
            keep = (h, t) in kept
            decisions.append([source, title, h, f"{c:.2f}", new, "kept" if keep else "dropped", target if keep else counterpart])
            stats[f"{source}:sections_{'kept' if keep else 'dropped'}"] += 1


def build() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    for child in OUT.iterdir():  # rebuild everything except the folders other builders own
        if child.name not in OWNED:
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    review.prepare()
    w, index, stats, decisions = Writer(review.load_rules()), Index(), Counter(), []
    dossier_texts: set[int] = set()
    dossier_urls: set[str] = set()  # the Bulbapedia pages dossiers were built from

    # Rank 1: dossiers and Smogon are already in place (indexed only); Bulbapedia pages are copied whole.
    for sub in ("dossiers", "strategy"):
        for p, fields, body in docs(OUT / sub):
            folder = str(p.parent.relative_to(OUT))
            fields = {"source": "bulbapedia" if sub == "dossiers" else "smogon", "rank": 1, **fields}
            if "champions" in str(p):
                fields["fresh"] = True
            w.record(p, fields, body, p.read_text(encoding="utf-8"))
            if sub == "dossiers" and not is_formula(fields):
                # Formula dossiers take a few sections from many pages: those pages stay (only a dossier built from
                # a whole page replaces it).
                index.add(body)
                dossier_texts.add(same_text(tidy(body)))
                dossier_urls.update(DOSSIER_SOURCE.findall(str(fields.get("sources", ""))))
            stats[f"{sub}:docs"] += 1
    for p, fields, body in docs(PROCESSED / "bulbapedia"):
        group = p.relative_to(PROCESSED / "bulbapedia").parts[0]
        folder = BULBA_FOLDER[group] + (f"/{game_of(fields)}" if group in ("walkthrough", "game") else "")
        # A page a dossier was built from is that dossier plus less (Festival Plaza, filed as a mechanic): the dossier stays.
        copy = same_text(tidy(body)) in dossier_texts or fields.get("url") in dossier_urls
        if BULBA_DROP.match(p.stem) or copy:
            why = "dropped: sanity check" if BULBA_DROP.match(p.stem) else "dropped: same page as its dossier"
            decisions.append(["bulbapedia", fields.get("title") or p.stem, "(page)", "", "", why, ""])
            stats["bulbapedia:dropped"] += 1
            continue
        if p.stem in BULBA_NO_TABLES:
            body = "\n".join(l for l in body.split("\n") if not l.lstrip().startswith("|"))
        w.write(folder, p.stem, fields, body, 1)
        index.add(body)
        stats["bulbapedia:docs"] += 1
    log.info("merge unstructured: rank 1 indexed (%d sampled 5-grams)", len(index.seen))

    for source, rank in (("serebii", 2), ("strategywiki", 3), ("fandom", 3)):
        merge_source(source, rank, index, w, decisions, stats)
        log.info("merge unstructured: %s done %s", source, {k: v for k, v in stats.items() if k.startswith(source)})


    decisions += [["review", page, "(page)", "", "", f"review: {action}", target or tables] for page, action, target, tables in w.reviewed]
    stats.update({f"review:{k}": v for k, v in Counter(a for _, a, _, _ in w.reviewed).items()})
    stats["review:tables_written"] = len({t for *_, ts in w.reviewed for t in ts.split("; ") if t})
    write_csv(OUT / "merge_decisions.csv", ["source", "page", "section", "containment", "new_words", "decision", "target"],
              decisions)
    with open(OUT / "index.jsonl", "w", encoding="utf-8") as fh:
        for row in sorted(w.index, key=lambda r: r["path"]):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["index_rows"] = len(w.index)
    stats.update({f"use:{k}": v for k, v in Counter(r["use"] for r in w.index).items()})
    stats.update({f"topic:{k}": v for k, v in Counter(t for r in w.index for t in r["topics"]).items()})
    tokens: Counter = Counter()
    for r in w.index:
        tokens[r["path"].split("/")[0]] += r["tokens_est"]
    stats["tokens_by_folder"] = dict(tokens)
    log.info("merge unstructured: %s", {k: v for k, v in stats.items() if not k.startswith("topic:")})
    return dict(stats)

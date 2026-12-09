"""Text tools (roadmap 5.3): search the wiki corpus, and find the next step in a walkthrough.

`search_knowledge` wraps `Retriever.search`. It returns the chunk hits (ids, parent ids, headers, a snippet) and the
top `k` parent sections' text; the agent then promotes the parents it needs into the evidence the Composer reads
(roadmap 2, step 6). `low_confidence` comes from signals that are not a raw score, because fused (RRF) scores are
rank-based and mean nothing on their own: see `signals()`; which signals count was measured on the tune split.

`walkthrough_next` finds the section a player just finished on the game's walkthrough part pages and returns it plus
the next two `##` sections, so the transition is visible.
"""

from __future__ import annotations

import difflib
import json
import re
from functools import cache

from pydantic import Field

from pokesage import settings
from pokesage.kb import games
from pokesage.tools import normalize as nz
from pokesage.tools.registry import Args, FnTool, ToolFail

DOCS = nz.duck.ROOT / "data" / "merged" / "unstructured"


@cache
def retriever():
    from pokesage.retrieval.retriever import Retriever
    return Retriever.from_config()


def signals(res) -> dict[str, bool]:
    """Warning signs on a search result, none of them a raw score:
    one_side      the top hit was found by only one of the two searches (dense or keyword)
    no_entity     the question names a Pokémon/move/place, and none of the top 3 hits is from its page
    small_margin  the top two fused scores are within 5% of each other (no clear winner)"""
    hits = res.hits
    if not hits:
        return {"no_hits": True}
    top = hits[0]
    ents = {e.lower() for e in (res.query.entities if res.query else set())}
    fused = sorted((h.fused for h in hits), reverse=True)
    return {
        "one_side": top.dense is None or top.sparse is None,
        "no_entity": bool(ents) and not any((h.chunk.get("entity") or "").lower() in ents for h in hits[:3]),
        "small_margin": len(fused) > 1 and fused[0] > 0 and (fused[0] - fused[1]) / fused[0] < 0.05,
    }


class SearchArgs(Args):
    query: str = Field(description="What to look for, in wiki words (e.g. 'Kadabra evolution trade')")
    games: list[str] | None = Field(None, description="only text about these games (any spelling)")
    gens: list[int] | None = Field(None, description="only text about these generations")
    # no doc_types filter: the model guessed hidden storage labels and the hard filter dropped the right page
    # (progress.md 2026-11-18; a visible, soft facet is a listed future improvement)
    k: int | None = Field(None, ge=1, le=10, description="parent sections returned (default: configs/tools.yaml)")


def search_knowledge(a: SearchArgs):
    filters: dict = {}
    if a.games:
        ids = [g for x in a.games if (g := nz.game(x))]
        if not ids:
            raise ToolFail("unsupported_game", f"unknown games {a.games!r}", f"games: {', '.join(games.ALL_GAMES)}")
        filters["games"] = ids
    if a.gens:
        filters["gens"] = [str(g) for g in a.gens]
    k = a.k or settings.load("tools").search_parents
    try:
        res = retriever().search(a.query, filters or None)
    except RuntimeError as e:   # both searches failed
        raise ToolFail("service_down", str(e)) from e
    sig = signals(res)
    used = set(json.loads(settings.load("tools").low_confidence_signals))
    hits = [{"chunk_id": h.chunk_id, "parent_id": h.chunk["section_id"] or h.chunk_id, "doc": h.chunk["doc"],
             "header": h.chunk["header"], "snippet": h.chunk["text"][:240],
             "found_by": [s for s in ("dense", "sparse") if getattr(h, s) is not None]} for h in res.hits]
    parents = [{"parent_id": c["section_id"] or c["chunk_id"], "doc": c["doc"], "header": c["header"],
                "text": ((c["root"] + "\n\n") if c["root"] else "") + c["text"], "tokens": c["tokens"]}
               for c in res.contexts[:k]]
    return {"query": a.query, "filters": filters, "hits": hits, "parents": parents,
            "low_confidence": any(sig.get(s) for s in used) or sig.get("no_hits", False), "signals": sig,
            "degraded": res.degraded}, "retrieval"


# ---------------------------------------------------------------- walkthrough_next
class WalkArgs(Args):
    game: str
    last_place: str = Field(description="where the player is or what they just finished: a place, a Gym, a leader, "
                                        "or 'the 4th Gym'")


def numbered_parts(folder: Path) -> list[Path]:
    """Only `...-part-<digits>.md` pages are the ordered walkthrough; a second series (roman `-part-ii`) is ignored."""
    return [p for p in folder.glob("*-part-*.md") if re.search(r"-part-\d+\.md$", p.name)] if folder.exists() else []


@cache
def sections(game: str) -> list[dict]:
    """The game's walkthrough as one ordered list of `##` sections (part pages in part order), each with its `###`
    sub-headings and text."""
    folder = DOCS / "walkthroughs" / game
    pages = sorted(numbered_parts(folder), key=lambda p: int(re.search(r"-part-(\d+)\.md$", p.name).group(1)))

    out = []
    for p in pages:
        body = p.read_text(encoding="utf-8")
        body = body.split("\n---\n", 2)[-1] if body.startswith("---") else body
        for part in re.split(r"^## ", body, flags=re.M)[1:]:
            head, _, text = part.partition("\n")
            subs = re.findall(r"^###+ (.+)$", text, flags=re.M)
            out.append({"heading": head.strip(), "subs": [s.strip() for s in subs], "text": text.strip(),
                        "page": str(p.relative_to(DOCS))})
    return out


ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8}


def match(secs: list[dict], place: str) -> tuple[list[int], str] | None:
    """(indexes of the matched `##` sections, how they matched). Order: exact heading; a heading containing the words;
    "the 4th Gym"; a fuzzy heading match; the section whose text says the name most often. A place the route
    passes twice ("Route 10 (North)" in Gold/Silver) gives every visit; the caller returns each with its next step."""
    q = place.strip().lower()
    q = re.sub(r"^(?:(?:(?:i've|i have|i|we|just|finished|beat|beaten|beating|did|done with|completed|cleared"
               r"|defeated|after|the)\s+)+)", "", q)   # leading filler words, repeated until none is left
    heads = [(i, s["heading"].lower(), [x.lower() for x in s["subs"]]) for i, s in enumerate(secs)]
    found = [i for i, h, subs in heads if q == h or q in subs]
    if found:
        return found, "exact heading"
    found = [i for i, h, subs in heads if len(q) > 3 and (q in h or any(q in x for x in subs))]
    if found:
        return found, "heading contains the words"
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)?\b|\b(" + "|".join(ORDINAL) + r")\b", q)
    if m and "gym" in q:
        n = int(m.group(1)) if m.group(1) else ORDINAL[m.group(2)]
        # a Gym's own heading ends in "Gym" ("Cerulean Gym"); "Gym Badges, Explained" is not a Gym
        gyms = [i for i, h, subs in heads if any(re.search(r"\bgym$", x) for x in [h, *subs])]
        if 0 < n <= len(gyms):
            return [gyms[n - 1]], f"Gym number {n} in route order"
    best = max(((difflib.SequenceMatcher(None, q, x).ratio(), i) for i, h, subs in heads for x in [h, *subs]),
               default=(0, None))
    if best[0] >= 0.8:
        return [best[1]], f"fuzzy heading match ({best[0]:.2f})"
    words = [w for w in re.findall(r"[a-zé']+", q) if len(w) > 2 and w not in {"gym", "the", "leader", "city", "route"}]
    if words:
        scores = [(sum(s["text"].lower().count(w) for w in words), i) for i, s in enumerate(secs)]
        top = max(scores)
        if top[0] > 0:
            return [top[1]], "section text mentions it most"
    return None


def walkthrough_next(a: WalkArgs):
    game = nz.game(a.game)
    secs = sections(game) if game else []
    if not secs:
        have = sorted(p.name for p in (DOCS / "walkthroughs").iterdir() if numbered_parts(p))
        raise ToolFail("unsupported_game", f"no ordered walkthrough for {a.game!r}", f"games: {', '.join(have)}")
    hit = match(secs, a.last_place)
    if not hit:
        raise ToolFail("not_found", f"{a.last_place!r} not found in the {game} walkthrough",
                       "headings near the start: " + ", ".join(s["heading"] for s in secs[:12]))
    found, how = hit

    def cut(s, n):
        return {"heading": s["heading"], "sub_headings": s["subs"][:12], "text": s["text"][:n], "page": s["page"]}

    def visit(i):
        nxt = [cut(s, 700) for s in secs[i + 1:i + 3]]
        return {"matched": cut(secs[i], 1200), "next": nxt, "next_place": nxt[0]["heading"] if nxt else None}
    out = {"game": game, "matched_by": how, **visit(found[0])}
    if len(found) > 1:   # later visits: heading, page and next place only, to keep the result small
        out["other_visits"] = [{"page": secs[i]["page"], "next_place": v["next_place"]}
                               for i in found[1:4] for v in [visit(i)]]
    return out, "walkthroughs (part pages)"


TOOLS = [
    FnTool("search_knowledge", "Search the Pokémon wiki corpus; returns chunk hits and the top parent sections, with "
           "a low_confidence flag.", SearchArgs, search_knowledge),
    FnTool("walkthrough_next", "The walkthrough section a player is at in a game, and the next two steps.", WalkArgs,
           walkthrough_next, uses_data=False),
]

"""Plan every LLM call before making any: which document, which questions (persona × tier slots), which model.

Python decides the slots, not the generator: left to itself a model writes the same polite trivia question
every time. The plan is deterministic (seeded), so re-running it gives the same batches, and each batch's id
is a hash of its content, so a batch already generated is never generated again, even after a config change
elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import zlib
from collections import defaultdict
from pathlib import Path

from pokesage.ingest.common import DATA_DIR

from . import context, facts

SYNTH = DATA_DIR / "synth"
STRONG_TIERS, STRONG_PERSONAS = {"L4_strategic_cot"}, {"P5_skeptic_trickster"}


def allocate(weights: list[float], total: int, floor: int, cap: int) -> list[int]:
    """Integers per document: proportional to weight, each between floor and cap, summing exactly to total.
    The floor is dropped when there are more documents than samples (the lightest then get 0)."""
    n = len(weights)
    if not n:
        return []
    if floor * n > total:
        floor = 0
    total = min(total, cap * n)
    clamp = lambda s: [min(cap, max(floor, s * w)) for w in weights]  # noqa: E731
    lo, hi = 0.0, cap / max(min((w for w in weights if w > 0), default=1), 1e-9)
    for _ in range(100):  # bisect the scale so the clamped shares add up to the total
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(clamp(mid)) < total else (lo, mid)
    x = clamp(hi)
    counts = [int(v) for v in x]
    order = sorted(range(n), key=lambda i: (-(x[i] - counts[i]), -weights[i], i))
    for i in order:  # largest remainder until the total is exact
        if sum(counts) >= total:
            break
        if counts[i] < cap:
            counts[i] += 1
    return counts


def _cells(doc_type: str, cfg: dict) -> list[tuple[str, str, float]]:
    full_p = {k.split("_")[0]: k for k in cfg["personas"]}
    full_t = {k.split("_")[0]: k for k in cfg["tiers"]}
    out = []
    for p, tiers in (cfg["matrix"].get(doc_type) or cfg["matrix"]["supplement"]).items():
        for t in tiers:
            out.append((full_p[p], full_t[t], cfg["personas"][full_p[p]] * cfg["tiers"][full_t[t]]))
    return out


def fit(cfg: dict, n_by_type: dict[str, int]) -> dict[str, list[tuple[str, str, float]]]:
    """Cell weights per doc type, scaled so that over all slots the persona and tier shares come as close to
    the config's as the matrix allows (iterative proportional fitting). Without this, the matrix skews the
    mix: L4 is only allowed for a few doc types, so plain weights give ~6% L4 instead of 15%."""
    cells = {t: _cells(t, cfg) for t in n_by_type}
    total = sum(n_by_type.values())
    a = {p: 1.0 for p in cfg["personas"]}
    b = {t: 1.0 for t in cfg["tiers"]}
    for _ in range(200):
        for axis, scale, shares in ((0, a, cfg["personas"]), (1, b, cfg["tiers"])):
            got: dict[str, float] = {}
            for dt, cs in cells.items():
                ws = [w * a[p] * b[t] for p, t, w in cs]
                for c, w in zip(cs, ws):
                    got[c[axis]] = got.get(c[axis], 0) + n_by_type[dt] * w / sum(ws)
            for k in scale:
                if got.get(k):
                    scale[k] *= (shares[k] / sum(shares.values()) * total / got[k]) ** 0.5  # damped: stays stable
    return {dt: [(p, t, w * a[p] * b[t]) for p, t, w in cs] for dt, cs in cells.items()}


def slots(job_id: str, cells: list[tuple[str, str, float]], n: int, has_aliases: bool, cfg: dict) -> list[dict]:
    """n question slots for one chunk, drawn from the doc type's weighted cells. A (P4, L3) cell becomes a
    temporal twin: two questions about the same fact in two generations, written together, worth 2 of the n.
    Half of the P5 traps have a true premise, so the model learns to confirm surprising facts as well as
    refute wrong ones."""
    rng = random.Random(cfg["seed"] * 1_000_003 + zlib.crc32(job_id.encode()))
    out, left = [], n
    while left > 0:
        p, t, _ = rng.choices(cells, weights=[c[2] for c in cells])[0]
        twin = p == "P4_cross_gen_historian" and t == "L3_temporal_or_trap" and left >= 2
        alias_p = {"P2_competitive_theorycrafter": 0.6, "P1_casual_playthrough": 0.25}.get(p, 0.1)
        out.append({"slot": len(out) + 1, "persona": p, "complexity": t,
                    "use_alias": has_aliases and rng.random() < alias_p, "twin": twin,
                    "premise": (rng.choice(["false", "true"]) if p == "P5_skeptic_trickster" else None)})
        left -= 2 if twin else 1
    return out


def bucket_of(path: str, cfg: dict) -> str | None:
    for name, b in cfg["buckets"].items():
        if any(path == f or path.startswith(f + "/") for f in b["folders"]):
            return name
    return None


def held_out_only(games: list[str] | None, cfg: dict) -> bool:
    """Is every game a document covers held out (decision D5)? 253 `use: both` pages were Z-A only."""
    return bool(games) and set(games) <= set(cfg["holdout_games"])


def documents(cfg: dict) -> dict[str, list[dict]]:
    """`use: both` documents per bucket, with their stripped text (index.jsonl order: stable)."""
    out: dict[str, list[dict]] = {b: [] for b in cfg["buckets"]}
    for line in (context.DOCS / "index.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        b = bucket_of(row["path"], cfg)
        if row.get("use") != "both" or not b:
            continue
        fields, body = context.load(row["path"])
        if held_out_only(fields.get("games"), cfg):
            continue  # a Z-A-only page (Urbain, Z-A trainer classes): stripping its game name leaves Z-A facts
        if context.tokens(body) < 40:
            continue  # nothing left after stripping (a page that was all Z-A)
        out[b].append({"path": row["path"], "fields": fields, "body": body})
    return out


def jobs(cfg: dict, docs: dict[str, list[dict]]) -> list[dict]:
    """One job per (document chunk), carrying its slots; documents get samples by sqrt(size)."""
    out: list[dict] = []
    cap_tokens = cfg["run"]["context_tokens"]
    n_by_type: dict[str, int] = {}
    for bucket, items in docs.items():
        b = cfg["buckets"][bucket]
        counts = allocate([math.sqrt(context.tokens(d["body"])) for d in items], b["total"], b["floor"], b["cap"])
        for d, n in zip(items, counts):
            if not n:
                continue
            parts = context.chunks(d["body"], cap_tokens)
            per = allocate([context.tokens(p) for p in parts], n, 0, n)  # spread over chunks by size
            f = d["fields"]
            als = context.doc_aliases(f)
            for i, (part, k) in enumerate(zip(parts, per)):
                if not k:
                    continue
                dt = f.get("doc_type") or ""
                n_by_type[dt] = n_by_type.get(dt, 0) + k
                out.append({"job_id": f"{d['path']}#{i}", "bucket": bucket, "doc": d["path"], "doc_type": dt,
                            "title": f.get("title"), "games": f.get("games"), "gens": f.get("gens"),
                            "aliases": als, "source": part, "part": f"{i + 1}/{len(parts)}", "n": k})
    cells = fit(cfg, n_by_type)
    for j in out:  # second pass: slots need the fitted weights, which need every job's count
        j["slots"] = slots(j["job_id"], cells[j["doc_type"]], j.pop("n"), bool(j["aliases"]), cfg)
        if any(s["complexity"].startswith("L4") for s in j["slots"]):  # strategy needs typing/move/ability facts
            j["facts"] = facts.block(j["source"], j["gens"])
    return out


def route(slot: dict) -> str:
    return "strong" if slot["complexity"] in STRONG_TIERS or slot["persona"] in STRONG_PERSONAS else "default"


def pilot_root(name: str | None) -> Path:
    """data/synth for the full run; data/synth/pilot for the original pilot; a named pilot's configured dir."""
    if not name:
        return SYNTH
    if name == "pilot":
        return SYNTH / "pilot"
    return SYNTH / context.config()[f"pilot_{name}"]["dir"]


def pilot_slice(cfg: dict, all_jobs: list[dict], pm: dict | None = None) -> list[dict]:
    """The model-comparison pilot's jobs: ~`pilot_models.samples` samples of the FULL plan, every bucket at
    least `floor`, whole jobs picked so the calls look like the full run's, greedily so the global tier counts
    land close to `targets` (harder than the full run: L1/L2 separate nothing, they pass everywhere).

    Deterministic, so re-running `manifest` gives the same batches: every model in `pilot_models.models` then
    gets the SAME slots and the comparison is paired (slot by slot), not two random samples. `pm` is the named
    pilot's config block (default `pilot_models`); its optional `buckets` limits the slice to those buckets."""
    pm = pm or cfg["pilot_models"]
    names = [b for b in cfg["buckets"] if b in pm.get("buckets", cfg["buckets"])]
    counts = dict(zip(names, allocate([math.sqrt(cfg["buckets"][b]["total"]) for b in names],
                                      pm["samples"], pm["floor"], 12)))
    rng = random.Random(cfg["seed"] + 1)
    cand = {b: [j for j in all_jobs if j["bucket"] == b] for b in names}
    for b in names:
        rng.shuffle(cand[b])
    got_t: dict[str, int] = defaultdict(int)
    got_b: dict[str, int] = defaultdict(int)
    seen_games: set[str] = set()  # spread over games: a job naming a game not yet covered wins ties
    chosen: list[dict] = []
    for b in names:  # the config's bucket order (the plan's A2 -> A8)
        while got_b[b] < counts[b] and cand[b]:
            best, best_key = None, None
            for j in cand[b]:
                n = sum(2 if s["twin"] else 1 for s in j["slots"])
                over = got_b[b] + n - counts[b]
                if over > max(3, counts[b] // 3):
                    continue  # a whole job would overshoot this bucket too much; look for a smaller one
                fill = sum(max(0, pm["targets"].get(s["complexity"][:2], 0) - got_t[s["complexity"][:2]])
                           for s in j["slots"])
                novel = bool(set(j.get("games") or []) - seen_games)
                key = (fill, novel, -over, -n)  # missing tier targets first, then a new game, least overshoot, smaller
                if best is None or key > best_key:
                    best, best_key = j, key
            if best is None:
                break
            cand[b].remove(best)
            chosen.append(best)
            seen_games |= set(best.get("games") or [])
            got_b[b] += sum(2 if s["twin"] else 1 for s in best["slots"])
            for s in best["slots"]:
                got_t[s["complexity"][:2]] += 2 if s["twin"] else 1
    return chosen


def batches(cfg: dict, all_jobs: list[dict], models: dict[str, list[str]], routes: bool = True) -> list[dict]:
    """Pack jobs into calls: same bucket and model, up to batch_tokens of source and batch_jobs jobs.
    A job whose slots go to two routes becomes two jobs (same source, different slots). With `routes` off
    (a named pilot) every slot of every job goes to every model in models["default"], undivided."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for j in all_jobs:
        if routes:
            for r in ("default", "strong"):
                sl = [s for s in j["slots"] if route(s) == r]
                for model in models[r] if sl else []:
                    groups.setdefault((j["bucket"], model), []).append({**j, "slots": sl})
        else:
            for model in models["default"]:
                groups.setdefault((j["bucket"], model), []).append({**j, "slots": j["slots"]})
    return [make_batch(bucket, model, chunk, attempt=1) for (bucket, model), js in groups.items()
            for chunk in pack(js, cfg)]


def pack(js: list[dict], cfg: dict) -> list[list[dict]]:
    """Jobs in order -> call-sized groups: up to batch_tokens of source and batch_jobs jobs (a single job
    bigger than batch_tokens still gets its own call). Shared by first attempts and retries."""
    out: list[list[dict]] = []
    cur: list[dict] = []
    for j in js + [None]:
        full = cur and (j is None or len(cur) >= cfg["run"]["batch_jobs"] or
                        sum(context.tokens(x["source"]) for x in cur) + context.tokens(j["source"])
                        > cfg["run"]["batch_tokens"])
        if full:
            out.append(cur)
            cur = []
        if j is not None:
            cur.append(j)
    return out


def make_batch(bucket: str, model: str, js: list[dict], attempt: int) -> dict:
    body = json.dumps({"model": model, "jobs": js, "attempt": attempt}, sort_keys=True, ensure_ascii=False)
    prefix = "retry-" if attempt > 1 else ""
    return {"batch_id": f"{prefix}{bucket}-{model}-{hashlib.sha1(body.encode()).hexdigest()[:10]}",
            "kind": "generate", "bucket": bucket, "model": model, "attempt": attempt, "jobs": js}


def write(out_dir: Path, items: list[dict]) -> None:
    """Write batch files; remove first-attempt batch files that are no longer planned (retries are kept)."""
    d = out_dir / "batches"
    d.mkdir(parents=True, exist_ok=True)
    keep = {b["batch_id"] for b in items}
    for p in d.glob("*.json"):
        if p.stem not in keep and not p.stem.startswith("retry-"):
            p.unlink()
    for b in items:
        p = d / f"{b['batch_id']}.json"
        if not p.exists():
            p.write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")


def build(pilot: str | None = None) -> dict:
    cfg = context.config()
    docs = documents(cfg)
    all_jobs = jobs(cfg, docs)
    routes = True
    if pilot == "pilot":  # the original pilot: a slice of documents, strong slots on every compared model
        rng = random.Random(cfg["seed"])
        chosen = set()
        for bucket in docs:
            paths = sorted({j["doc"] for j in all_jobs if j["bucket"] == bucket})
            chosen |= set(rng.sample(paths, min(cfg["pilot_docs"], len(paths))))
        all_jobs = [j for j in all_jobs if j["doc"] in chosen]
        models = {"default": [cfg["models"]["default"]], "strong": cfg["models"]["pilot_compare"]}
    elif pilot == "eval":  # the eval set (evalset.py): its own documents and root; the main batches are untouched
        from . import evalset
        all_jobs, models, routes = evalset.jobs(cfg), {"default": [cfg["models"]["default"]]}, False
    elif pilot in ("eval3", "eval3p"):  # eval v3 prose (evalset.jobs3): MiMo only, no route split
        from . import evalset
        pc = cfg[f"pilot_{pilot}"]
        all_jobs, models, routes = evalset.jobs3(cfg, pc), {"default": [pc["writer"]]}, False
    elif pilot:  # a named pilot (configs `pilot_<name>`): the SAME slots on every model, no route split
        all_jobs = pilot_slice(cfg, all_jobs, cfg[f"pilot_{pilot}"])
        models = {"default": list(cfg[f"pilot_{pilot}"]["models"])}
        routes = False
    else:  # the full run
        models = {"default": [cfg["models"]["default"]], "strong": [cfg["models"]["strong"]]}
    out_dir = pilot_root(pilot)
    items = batches(cfg, all_jobs, models, routes)
    write(out_dir, items)
    samples: dict[str, int] = {}
    tiers: dict[str, int] = defaultdict(int)
    for b in items:
        for j in b["jobs"]:
            for s in j["slots"]:
                n = 2 if s["twin"] else 1
                samples[b["model"]] = samples.get(b["model"], 0) + n
                tiers[s["complexity"][:2]] += n
    stats = {"dir": str(out_dir), "jobs": len(all_jobs), "batches": len(items), "samples_by_model": samples,
             "tiers": dict(tiers),
             # keyed by the jobs' own buckets: the eval's are strata, so `docs` keys would all read 0
             "docs_by_bucket": {k: len({j['doc'] for j in all_jobs if j['bucket'] == k})
                                for k in dict.fromkeys(j["bucket"] for j in all_jobs)}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats

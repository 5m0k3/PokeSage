"""The eval set (Phase 3): questions with reviewed gold answers, in data/eval/{test,dev}.jsonl.

Knowledge strata (LLM-written, gold reviewed by hand, graded by a judge), reported separately (docs/dataset_a.md):
  held_out          `use: eval` docs (Legends: Z-A, Champions): games the fine-tuned model never saw
  fresh_seen_doc    new questions on training pages, told what training already asked
  fresh_unseen_doc  pages training has no sample from
Each stratum is spread over source buckets by `pilot_eval.buckets` / `held_out_buckets`. Skill strata
(`skill_*`, code-written and code-graded) come from skills.py.

v2 (2026-11-11) reuses the reviewed v1 rows that fit the quotas and generates only the gaps:

    python -m pokesage.synth.evalset keep              # v1 rows -> eval_gen2/v1/, kept rows -> reviews/kept-*.jsonl
    python -m pokesage.synth manifest --pilot eval     # plans the gaps only (root: data/synth/eval_gen2)
    python -m pokesage.synth run --pilot eval --workers 32
    python -m pokesage.synth.evalset select            # filter, pick exact counts, write blind maps (new rows only)
    python -m pokesage.synth.skills                    # code-written skill rows (`v3`: eval v3 dev/test/train, R1)
    python -m pokesage.synth.evalset freeze            # needs every verdict; applies fixes; writes data/eval/

Eval v3 prose (R3, plan 36; docs/eval_v3.md): `synth manifest/run --pilot eval3`, then select3 -> Claude confirms
(reviews/claude-overrides-<split>.jsonl) -> verdicts3 -> calib3 (the calibration read) -> freeze3 -> data/eval/v3/.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import sys
import zlib
from collections import Counter, defaultdict

from pokesage.ingest.common import DATA_DIR
from pokesage.merge.novelty import content

from . import context, facts, manifest, validate, worker
from .build import contaminated


def split_of(doc: str, pe: dict, train_per_mille: int = 0) -> str:
    """A page belongs wholly to one split, so near-identical questions never straddle dev and test. `train` (eval v3
    skill rows only) uses a salted hash, so an id not carved to train keeps the dev/test split it always had."""
    if train_per_mille and zlib.crc32(f"train:{doc}".encode()) % 1000 < train_per_mille:
        return "train"
    return "dev" if zlib.crc32(doc.encode()) % 1000 < pe["dev_per_mille"] else "test"


def _training() -> tuple[set[str], dict[str, list[str]]]:
    """Documents with planned training slots, and the questions training already asks per document."""
    planned, asked = set(), defaultdict(list)
    for p in (manifest.SYNTH / "batches").glob("*.json"):
        if not p.stem.startswith("retry-"):
            planned |= {j["doc"] for j in json.loads(p.read_text(encoding="utf-8"))["jobs"]}
    for f in (manifest.SYNTH / "checked").glob("*.jsonl"):
        for r in map(json.loads, f.open(encoding="utf-8")):
            if r.get("question") and not r.get("skip"):
                asked[r["doc"]].append(r["question"])
    return planned, asked


def _pools(cfg: dict) -> dict:
    """(split, stratum) -> bucket -> the pages a question may come from."""
    pe, matrix = cfg["pilot_eval"], cfg["matrix"]
    planned, _ = _training()
    out: dict = defaultdict(lambda: defaultdict(list))
    for line in (context.DOCS / "index.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["use"] == "eval" and r["doc_type"] in matrix and (b := manifest.bucket_of(r["path"], cfg)):
            fields, body = context.parse((context.DOCS / r["path"]).read_text(encoding="utf-8"))
            if context.tokens(body) >= 40:
                out[split_of(r["path"], pe), "held_out"][b].append({"path": r["path"], "fields": fields, "body": body})
    for b, ds in manifest.documents(cfg).items():
        for d in ds:
            if d["fields"].get("doc_type") in matrix:
                stratum = "fresh_seen_doc" if d["path"] in planned else "fresh_unseen_doc"
                out[split_of(d["path"], pe), stratum][b].append(d)
    return out


def _spread(weights: dict, total: int, have: dict) -> dict[str, int]:
    names = [b for b in weights if have.get(b)]
    return dict(zip(names, manifest.allocate([weights[b] for b in names], total, 0, total)))


def quotas(cfg: dict, pools: dict) -> dict[tuple[str, str, str], int]:
    """(split, stratum, bucket) -> questions. Held-out: its count over `held_out_buckets`. Fresh: seen + unseen
    together over `buckets`; the unseen count then comes out of each bucket's total in proportion (only item,
    smogon and supplement have pages training never sampled), and seen gets the rest."""
    pe, out = cfg["pilot_eval"], {}
    for split, c in pe["counts"].items():
        if "held_out" in c:
            out.update({(split, "held_out", b): n for b, n in
                        _spread(pe["held_out_buckets"], c["held_out"], pools[split, "held_out"]).items()})
        seen, unseen = pools[split, "fresh_seen_doc"], pools[split, "fresh_unseen_doc"]
        both = {b: seen.get(b) or unseen.get(b) for b in pe["buckets"]}
        totals = _spread(pe["buckets"], c.get("fresh_seen_doc", 0) + c.get("fresh_unseen_doc", 0), both)
        names = [b for b in totals if unseen.get(b)]
        un = dict(zip(names, manifest.allocate([totals[b] for b in names], c.get("fresh_unseen_doc", 0), 0,
                                               max([totals[b] for b in names], default=0))))
        for b, t in totals.items():
            for stratum, n in (("fresh_unseen_doc", min(un.get(b, 0), t)), ("fresh_seen_doc", t - min(un.get(b, 0), t))):
                if n:
                    out[split, stratum, b] = n
    return {k: v for k, v in out.items() if v}


def _unit(r: dict) -> str:
    """A frozen row's slot ("doc#chunk/slot"): both halves of a twin share it."""
    return r["id"].split("@")[0].rsplit(".", 1)[0]


def _kept(root) -> list[dict]:
    paths = sorted((root / "reviews").glob("kept-*.jsonl"))
    assert paths, "run `python -m pokesage.synth.evalset keep` first"
    return [json.loads(x) for p in paths for x in p.open(encoding="utf-8")]


def keep() -> dict:
    """Copy the frozen v1 set to eval_gen2/v1/, then keep at random up to each (split, stratum, bucket) quota of it,
    tier mix as close to `pilot_eval.tiers` as the rows allow. Kept rows keep their reviewed (and fixed) gold."""
    cfg = context.config()
    pe, root = cfg["pilot_eval"], manifest.pilot_root("eval")
    (root / "v1").mkdir(parents=True, exist_ok=True)
    (root / "reviews").mkdir(exist_ok=True)
    q, rng, stats = quotas(cfg, _pools(cfg)), random.Random(cfg["seed"] + 17), {}
    for split in pe["counts"]:
        src = root / "v1" / f"{split}.jsonl"
        if not src.exists():  # once: freeze rewrites data/eval/
            shutil.copy(DATA_DIR / "eval" / f"{split}.jsonl", src)
        cells: dict = defaultdict(lambda: defaultdict(list))
        for r in map(json.loads, src.open(encoding="utf-8")):
            b = manifest.bucket_of(r["doc"], cfg)
            cells[r["stratum"], b][_unit(r)].append({**r, "bucket": b, "complexity": r["tier"]})
        out = []
        for (stratum, b), units in sorted(cells.items(), key=str):
            out += pick(list(units.values()), q.get((split, stratum, b), 0), pe["tiers"], rng)
        rows = [{k: v for k, v in r.items() if k != "complexity"} for r in out]
        (root / "reviews" / f"kept-{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        stats[split] = {"kept": len(rows), **{f"{k[0]}/{k[1]}": v for k, v in
                                              sorted(Counter((r["stratum"], r["bucket"]) for r in rows).items())}}
    return stats


def gaps(cfg: dict, pools: dict | None = None) -> dict[tuple[str, str, str], int]:
    """Questions still needed per (split, stratum, bucket): quota minus kept v1 rows."""
    kept = Counter((r["split"], r["stratum"], r["bucket"]) for r in _kept(manifest.pilot_root("eval")))
    return {k: n - kept[k] for k, n in quotas(cfg, pools or _pools(cfg)).items() if n > kept[k]}


def jobs(cfg: dict) -> list[dict]:
    """Generation jobs for the gaps only, over-generated by `over_generate`: at most 3 questions per fresh page and
    4 per held-out page, never on a page a kept v1 row already uses."""
    pe, rng = cfg["pilot_eval"], random.Random(cfg["seed"] + 11)
    ecfg = {**cfg, "tiers": pe["tiers"]}
    _, asked = _training()
    pools = _pools(cfg)
    used = {r["doc"] for r in _kept(manifest.pilot_root("eval"))}
    plan: list[tuple[str, dict, int]] = []
    for (split, stratum, b), gap in sorted(gaps(cfg, pools).items()):
        want = round(gap * pe["over_generate"])
        every = sorted(pools[split, stratum][b], key=lambda d: d["path"])
        ds = [d for d in every if d["path"] not in used] or every  # a tiny bucket (9 held-out mechanics pages)
        if stratum == "held_out":
            plan += [(stratum, d, n) for d, n in zip(ds, manifest.allocate(
                [math.sqrt(context.tokens(d["body"])) for d in ds], want, 0, 4)) if n]
        else:
            rng.shuffle(ds)
            ds = ds[:max(1, math.ceil(want / 2))]
            plan += [(stratum, d, n) for d, n in zip(ds, manifest.allocate([1.0] * len(ds), want, 1, 3)) if n]
    out: list[dict] = []
    n_by_type: Counter = Counter()
    for stratum, d, n in plan:
        parts = context.chunks(d["body"], cfg["run"]["context_tokens"])
        f = d["fields"]
        for i, (part, k) in enumerate(zip(parts, manifest.allocate([context.tokens(p) for p in parts], n, 0, n))):
            if k:
                n_by_type[f["doc_type"]] += k
                out.append({"job_id": f"{d['path']}#{i}", "bucket": stratum, "doc": d["path"], "doc_type": f["doc_type"],
                            "title": f.get("title"), "games": f.get("games"), "gens": f.get("gens"),
                            "aliases": context.doc_aliases(f), "source": part, "part": f"{i + 1}/{len(parts)}", "n": k,
                            "held_out": stratum == "held_out", "already_asked": asked.get(d["path"], [])[:30]})
    cells = manifest.fit(ecfg, dict(n_by_type))
    for j in out:
        j["slots"] = manifest.slots(j["job_id"], cells[j["doc_type"]], j.pop("n"), bool(j["aliases"]), ecfg)
        if any(s["complexity"].startswith("L4") for s in j["slots"]):
            j["facts"] = facts.block(j["source"], j["gens"])
    return out


# --- Eval v3, judge-graded part (R3, plan 36; docs/eval_v3.md). Root: `pilot_eval3.dir` (pilot: `pilot_eval3p`).
ORIGIN = {"fresh_seen_doc": "seen", "fresh_unseen_doc": "unseen", "held_out": "held_out"}
D_TIER = {"D1": "L1_atomic", "D2": "L2_multi_attribute", "D3": "L3_temporal_or_trap"}  # validate's rules per tier
PERSONA = {"declarative": "P6_lore_completionist", "temporal": "P4_cross_gen_historian",
           "legality": "P3_mechanics_lawyer", "conceptual": "P3_mechanics_lawyer",
           "strategic": "P2_competitive_theorycrafter", "experiential": "P1_casual_playthrough",
           "compositional": "P1_casual_playthrough", "epistemic": "P5_skeptic_trickster"}
WRITER_BANNED = ("deepseek", "qwen", "gpt-", "openai/", "glm", "z-ai/")  # DeepSeek/Qwen3.8: teachers; Qwen: agent; Luna, GLM: judges
LINKABLE = ("pokemon", "move", "ability", "item", "location", "trainer")  # pages a multi-page job may add


def _title_re(title: str) -> re.Pattern:
    return re.compile(rf"(?<![\w-]){re.escape(title)}(?![\w-])")


def multi_page_job(anchor: dict, pool: dict[str, list[dict]], k: int, rng: random.Random, ctx_tokens: int) -> dict | None:
    """One job over k linked pages: the anchor plus k-1 pages whose title the anchor's text names. Every page comes
    from `pool`, which holds one (split, origin) cell's pages, so a fact never straddles dev and test."""
    names = [d for b in LINKABLE for d in pool.get(b, [])
             if d["path"] != anchor["path"] and len(d["fields"].get("title") or "") >= 5]
    linked = [d for d in names if _title_re(d["fields"]["title"]).search(anchor["body"])]
    rng.shuffle(linked)
    by_title = {d["fields"]["title"]: d for d in linked if d["fields"]["title"] != anchor["fields"].get("title")}
    linked = list(by_title.values())  # two pages with one title (dossier + list page) would be one fact twice
    if len(linked) < k - 1:
        return None
    pages = [anchor] + linked[:k - 1]
    per = ctx_tokens // k
    texts = []
    for d in pages:  # the anchor's chunk that names a partner; a partner's lead chunk (its "At a glance")
        cs = context.chunks(d["body"], per)
        pick_ = next((c for c in cs if any(_title_re(x["fields"]["title"]).search(c) for x in pages[1:])), cs[0]) \
            if d is anchor else cs[0]
        texts.append(f'<page title="{d["fields"].get("title")}" path="{d["path"]}">\n{pick_}\n</page>')
    f = anchor["fields"]
    paths = [d["path"] for d in pages]
    return {"job_id": f"multi:{hashlib.sha1('+'.join(paths).encode()).hexdigest()[:10]}#0", "doc": anchor["path"],
            "docs": paths, "doc_type": f.get("doc_type"), "title": " + ".join(d["fields"].get("title") or "" for d in pages),
            "games": f.get("games"), "gens": f.get("gens"), "aliases": context.doc_aliases(f),
            "source": "\n\n".join(texts), "part": "1/1"}


def jobs3(cfg: dict, pc: dict, pools: dict | None = None, asked: dict | None = None,
          taken: frozenset[str] = frozenset()) -> list[dict]:
    """Eval v3 prose jobs: `pc.prose` (split -> qtype -> [D1, D2, D3]) x `over_generate`, each slot with its qtype,
    difficulty and origin. Compositional slots are multi-page (2-3 linked pages, always D3); every other slot
    shares a single page with at most one other slot. `pc.pilot` = n: a slice of whole jobs covering every
    cell, at least 8 of them multi-page. `taken`: job ids already in the root (a top-up never reuses one)."""
    wid = worker.or_models()[pc["writer"]]["id"].lower()
    if any(f in wid for f in WRITER_BANNED):  # rule 4: never a Dataset A/C writer, the agent's family or a judge
        raise ValueError(f"eval v3 writer {pc['writer']} ({wid}) is a training writer, the agent family or a judge")
    pools = pools if pools is not None else _pools(cfg)
    asked = asked if asked is not None else _training()[1]
    ctx = cfg["run"]["context_tokens"]
    origins = {o: w for o, w in pc["origin"].items()}
    jobs: dict[str, dict] = {t: {"job_id": t, "slots": [None, None]} for t in taken}  # full: never picked again
    for split, cells in pc["prose"].items():
        rng = random.Random(f"{cfg['seed']}/eval3{pc.get('salt', '')}/{split}")
        for qtype, counts in cells.items():
            buckets = pc["qtype_buckets"].get(qtype) or list(cfg["buckets"])
            cell_pool = {o: [d for b in buckets for d in pools.get((split, s), {}).get(b, [])]
                         for s, o in ORIGIN.items()}
            allowed = [o for o in origins if cell_pool[o]]
            for d_i, n in enumerate(counts):
                diff = f"D{d_i + 1}"
                for _ in range(math.ceil(n * pc["over_generate"])):
                    j = None
                    while j is None:  # an origin that can't fill this cell (no linked held-out pages) is dropped
                        if not allowed:
                            raise RuntimeError(f"no page for {split}/{qtype}/{diff}")
                        origin = rng.choices(allowed, weights=[origins[o] for o in allowed])[0]
                        j = _find3(qtype, cell_pool[origin], pools[split, next(s for s, o in ORIGIN.items() if o == origin)],
                                   jobs, rng, ctx)
                        if j is None:
                            allowed.remove(origin)
                    slot = {"persona": PERSONA[qtype], "use_alias": False, "twin": False,
                            "complexity": "L4_strategic_cot" if diff == "D3" and qtype == "strategic" else D_TIER[diff],
                            "premise": rng.choice(["false", "true"]) if qtype == "epistemic" else None,
                            "qtype": qtype, "difficulty": diff, "origin": origin}
                    j = jobs.setdefault(j["job_id"], {**j, "bucket": origin, "held_out": origin == "held_out",
                                                      "already_asked": asked.get(j["doc"], [])[:30], "slots": []})
                    j["slots"].append({"slot": len(j["slots"]) + 1, **slot})
    out = [j for j in jobs.values() if j["job_id"] not in taken]
    for j in out:
        if any(s["complexity"].startswith("L4") for s in j["slots"]):
            j["facts"] = facts.block(j["source"], j["gens"])
    if pc.get("pilot"):
        out = _pilot3(out, pc["pilot"], random.Random(cfg["seed"] + 36))
    return out


def topup3() -> dict:
    """Extra generation batches for cells the pool left short (`pilot_eval3.topup`: prose, qtype_buckets, salt),
    ADDED to the eval3 root: `manifest` would delete batches no longer planned, losing finished rows. Run it with
    `python -m pokesage.synth.evalset topup3`, then `python -m pokesage.synth run --pilot eval3`."""
    cfg = context.config()
    pc = {**cfg["pilot_eval3"], **cfg["pilot_eval3"]["topup"]}
    root = manifest.pilot_root("eval3")
    taken = frozenset(j["job_id"] for p in (root / "batches").glob("*.json")
                      for j in json.loads(p.read_text(encoding="utf-8"))["jobs"])
    js = jobs3(cfg, pc, taken=taken)
    new = 0
    for b in manifest.batches(cfg, js, {"default": [pc["writer"]]}, routes=False):
        path = root / "batches" / f"{b['batch_id']}.json"
        if not path.exists():
            path.write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
            new += 1
    return {"jobs": len(js), "slots": sum(len(j["slots"]) for j in js), "new_batches": new,
            "cells": dict(Counter(f"{s['qtype']}/{s['difficulty']}" for j in js for s in j["slots"]))}


def _find3(qtype: str, cands: list[dict], pool: dict, jobs: dict, rng: random.Random, ctx: int) -> dict | None:
    """A job with room for one more slot: a new multi-page job, or a page chunk holding fewer than 2 slots."""
    for _ in range(50):
        d = rng.choice(cands)
        if qtype == "compositional":
            j = multi_page_job(d, pool, rng.choice([2, 3]), rng, ctx)
            if j and j["job_id"] not in jobs:
                return j
            continue
        cs = context.chunks(d["body"], ctx)
        i = zlib.crc32(d["path"].encode()) % len(cs)  # one chunk per page, stable
        j = jobs.get(f"{d['path']}#{i}") or {
            "job_id": f"{d['path']}#{i}", "doc": d["path"], "doc_type": d["fields"].get("doc_type"),
            "title": d["fields"].get("title"), "games": d["fields"].get("games"), "gens": d["fields"].get("gens"),
            "aliases": context.doc_aliases(d["fields"]), "source": cs[i], "part": f"{i + 1}/{len(cs)}"}
        if len(j.get("slots", [])) < 2:
            return j
    return None


def _pilot3(js: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Whole jobs, round-robin over (qtype, difficulty) cells, starting with 8 multi-page jobs."""
    js = sorted(js, key=lambda j: j["job_id"])
    rng.shuffle(js)
    multi = [j for j in js if j.get("docs")][:8]
    cells: dict = defaultdict(list)
    for j in js:
        if j not in multi:
            cells[j["slots"][0]["qtype"], j["slots"][0]["difficulty"]].append(j)
    out, got = list(multi), sum(len(j["slots"]) for j in multi)
    while got < n and any(cells.values()):
        for key in sorted(cells):
            if cells[key] and got < n:
                out.append(cells[key].pop())
                got += len(out[-1]["slots"])
    return out


def pick(units: list[list[dict]], n: int, tiers: dict[str, float], rng: random.Random) -> list[dict]:
    """Exactly n samples (fewer only if units run out): tier quotas first, then whatever fits. A twin stays whole."""
    units = list(units)
    rng.shuffle(units)
    total = sum(tiers.values())
    quota = {t[:2]: round(n * w / total) for t, w in tiers.items()} if total else {}
    got, out, seen = Counter(), [], []
    for strict in (True, False):
        for u in units:
            tier = u[0]["complexity"][:2]
            qs = [content(r["question"]) for r in u]
            if u[0] in out or len(out) + len(u) > n or (strict and got[tier] + len(u) > quota.get(tier, 0)) \
                    or any(contaminated(q, seen) for q in qs):
                continue
            out += u
            got[tier] += len(u)
            seen += qs
    return out


def select() -> dict:
    """New rows for each gap: not near a training, template or kept question; tier mix topping up the kept rows'."""
    cfg = context.config()
    pe, root = cfg["pilot_eval"], manifest.pilot_root("eval")
    kept = _kept(root)
    train = [content(r["question"]) for f in (manifest.SYNTH / "checked").glob("*.jsonl")
             for r in map(json.loads, f.open(encoding="utf-8")) if r.get("question") and not r.get("skip")]
    tpl = manifest.SYNTH / "templates.jsonl"
    train += [content(json.loads(x)["question"]) for x in tpl.open(encoding="utf-8")] if tpl.exists() else []
    train += [content(r["question"]) for r in kept]
    train = [t for t in train if t]
    units: dict[str, list[dict]] = defaultdict(list)
    for r in validate.passed(root, None, code_only=True):
        units[r["slot_key"]].append(r)
    dropped, pools = 0, defaultdict(list)
    for u in units.values():
        if any(contaminated(content(r["question"]), train) for r in u):
            dropped += len(u)
        else:
            pools[split_of(u[0]["doc"], pe), u[0]["bucket"], manifest.bucket_of(u[0]["doc"], cfg)].append(u)
    kept_tiers = Counter((r["split"], r["stratum"], r["bucket"], r["tier"]) for r in kept)
    q = quotas(cfg, _pools(cfg))
    share = sum(pe["tiers"].values())
    rng, stats = random.Random(cfg["seed"] + 13), {"dropped_near_training": dropped}
    (root / "reviews").mkdir(exist_ok=True)
    for split in pe["counts"]:
        rows = []
        for (sp, stratum, b), gap in sorted(gaps(cfg).items()):
            if sp != split:
                continue
            # what each tier still lacks in this cell once the kept rows are counted
            left = {t: max(0.0, q[sp, stratum, b] * w / share - kept_tiers[sp, stratum, b, t[:2]])
                    for t, w in pe["tiers"].items()}
            rows += pick(pools[split, stratum, b], gap, left if sum(left.values()) else pe["tiers"], rng)
        stats[split] = dict(Counter(f"{r['bucket']}/{manifest.bucket_of(r['doc'], cfg)}" for r in rows))
        rng.shuffle(rows)
        (root / "reviews" / f"blind-eval-{split}.map.json").write_text(
            json.dumps({f"s{i}": r["id"] for i, r in enumerate(rows, 1)}, indent=0), encoding="utf-8")
    return stats


def freeze() -> dict:
    """Every selected new sample needs a verdict; a fail needs a fix in reviews/eval-fixes.jsonl
    ({"split","code","question"?,"reasoning"?,"answer"?,"used_alias"?,"accept"?}). Edited rows are re-checked by code.
    Writes kept v1 rows + reviewed new rows (grader "judge") + skills rows (grader "code")."""
    cfg = context.config()
    root = manifest.pilot_root("eval")
    kept = _kept(root)
    rows = {r["id"]: r for f in (root / "checked").glob("*.jsonl") for r in map(json.loads, f.open(encoding="utf-8"))}
    jobs_by = {j["job_id"]: j for p in (root / "batches").glob("*.json")
               for j in json.loads(p.read_text(encoding="utf-8"))["jobs"]}
    fixes = {}
    fx = root / "reviews" / "eval-fixes.jsonl"
    if fx.exists():
        fixes = {(v["split"], v["code"]): v for v in map(json.loads, fx.open(encoding="utf-8"))}
    stats: dict = {}
    for split in cfg["pilot_eval"]["counts"]:
        skills_file = root / f"skills-{split}.jsonl"
        assert skills_file.exists(), "run `python -m pokesage.synth.skills` first"
        codes = json.loads((root / "reviews" / f"blind-eval-{split}.map.json").read_text(encoding="utf-8"))
        verdicts = {v["code"]: v for v in map(json.loads, (root / "reviews" / f"session-verdicts-eval-{split}.jsonl")
                                              .open(encoding="utf-8"))}
        out = [{**r, "grader": "judge"} for r in kept if r["split"] == split]
        bad = []
        for code, rid in codes.items():
            v, r, fix = verdicts.get(code), dict(rows[rid]), fixes.get((split, code))
            if v is None or (v["verdict"] == "fail" and not fix):
                bad.append(f"{code}: no verdict" if v is None else f"{code}: fail without a fix")
                continue
            for k in ("question", "reasoning", "answer", "used_alias"):
                r[k] = fix[k] if fix and k in fix else r.get(k, "")
            j = jobs_by[r["job_id"]]
            if fix:  # `accept`: a check a human overruled (a corrected typo that the source itself misspells)
                p = validate.problems(r, validate.grounding(j), j["games"], j["gens"], j.get("held_out", False))
                if p := [x for x in p if x not in fix.get("accept", [])]:
                    bad.append(f"{code}: fix fails code checks: {p}")
            out.append({"id": rid, "split": split, "stratum": r["bucket"], "question": r["question"], "reasoning": r["reasoning"],
                        "answer": r["answer"], "evidence": r.get("evidence", ""), "tier": r["complexity"][:2],
                        "persona": r["persona"], "premise": r.get("premise"), "twin_part": r.get("twin_part", 0),
                        "doc": r["doc"], "games": r.get("games"), "gens": r.get("gens"), "edited": bool(fix),
                        "bucket": manifest.bucket_of(r["doc"], cfg), "grader": "judge"})
        assert not bad, f"{split}: {len(bad)} unresolved: {bad[:20]}"
        out += [json.loads(x) for x in skills_file.open(encoding="utf-8")]
        (DATA_DIR / "eval" / f"{split}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
        stats[split] = {"rows": len(out), "edited": sum(x.get("edited", False) for x in out),
                        "gold_pending": sum(bool(x.get("gold_pending")) for x in out), **Counter(x["stratum"] for x in out)}
    return stats


DATASET_A = [manifest.SYNTH / "final" / "train_shuffled.jsonl", manifest.SYNTH / "final" / "val.jsonl"]
V3_OUT = DATA_DIR / "eval" / "v3"


def near_a(questions: list[str], a_questions: list[str], threshold: float | None, store=None) -> list[bool]:
    """Too close to a Dataset A question (plan 33 B3: every Dataset C seed comes from A): word Jaccard >= 0.6, or
    pplx question-vector cosine >= `threshold` (E17; None = Jaccard only). Vectors come from the pplx query store,
    filled beforehand by `python -m pokesage.retrieval.embed preembed --config configs/retrieval.yaml FILES`; a
    missing vector raises (KeyError), never a silent skip."""
    a_sets = [c for c in map(content, a_questions) if c]
    near = [contaminated(content(q), a_sets) for q in questions]
    if threshold is not None:
        import numpy as np

        from pokesage.retrieval.embedder import PrecomputedEmbedder
        e = store or PrecomputedEmbedder(DATA_DIR / "index" / "pplx" / "queries")
        sims = np.asarray(e.embed(questions)) @ np.asarray(e.embed(a_questions)).T  # unit vectors: dot = cosine
        near = [n or bool(m >= threshold) for n, m in zip(near, sims.max(axis=1))]
    return near


def _a_questions() -> list[str]:
    return [r["question"] for p in DATASET_A for r in map(json.loads, p.open(encoding="utf-8")) if r.get("question")]


def select3(a_questions: list[str] | None = None, store=None) -> dict:
    """Exact prose quotas per split x qtype x difficulty from the screened pool: Luna passes first, a Luna fail
    only where a cell runs out (it then needs Claude's verdict); nothing near Dataset A or near another picked
    question. Writes blind maps and the Claude confirm list (every picked Luna fail + 10 picked passes, mixed)."""
    cfg = context.config()
    pc, pe = cfg["pilot_eval3"], {"dev_per_mille": cfg["eval_v3"]["dev_per_mille"]}
    root = manifest.pilot_root("eval3")
    luna = _luna(root, pc["judge"])
    cands: dict = defaultdict(list)
    pending = 0
    for st in validate.slot_states(root, pc["judge"]).values():
        r = next((x for x in st["rows"] if not x.get("missing")), None)
        if r is None or r.get("skip") or r["problems"]:
            continue
        if r["id"] not in luna:
            pending += 1
            continue
        cands[split_of(r["doc"], pe), r["qtype"], r["difficulty"]].append(r)
    rows = [r for c in cands.values() for r in c]
    near = near_a([r["question"] for r in rows], a_questions if a_questions is not None else _a_questions(),
                  pc.get("decontam_cosine"), store)
    drop = {r["id"] for r, n in zip(rows, near) if n}
    rng, stats = random.Random(cfg["seed"] + 37), {"pending_screen": pending, "dropped_near_a": len(drop)}
    (root / "reviews").mkdir(exist_ok=True)
    for split, cells in pc["prose"].items():
        out, short, seen = [], {}, []
        for qtype, counts in cells.items():
            for d_i, n in enumerate(counts):
                pool = [r for r in cands[split, qtype, f"D{d_i + 1}"] if r["id"] not in drop]
                rng.shuffle(pool)
                got = 0
                for r in sorted(pool, key=lambda r: luna[r["id"]]["verdict"] != "pass"):  # passes first (stable)
                    if got == n:
                        break
                    if not contaminated(q := content(r["question"]), seen):
                        out.append(r)
                        seen.append(q)
                        got += 1
                if got < n:
                    short[f"{qtype}/D{d_i + 1}"] = n - got
        rng.shuffle(out)
        codes = {f"s{i}": r["id"] for i, r in enumerate(out, 1)}
        fails = [c for c, rid in codes.items() if luna[rid]["verdict"] == "fail"]
        passes = [c for c in codes if c not in fails]
        confirm = fails + rng.sample(passes, min(10, len(passes)))
        rng.shuffle(confirm)
        (root / "reviews" / f"blind-eval3-{split}.map.json").write_text(json.dumps(codes, indent=0), encoding="utf-8")
        (root / "reviews" / f"confirm-eval3-{split}.json").write_text(json.dumps(confirm), encoding="utf-8")
        stats[split] = {"selected": len(out), "luna_fails_selected": len(fails), "to_confirm": len(confirm),
                        "short": short, "origin": dict(Counter(r["origin"] for r in out))}
    return stats


def _luna(root, judge: str) -> dict[str, dict]:
    out = {}
    for f in sorted((root / "judged").glob("*.jsonl")):
        for v in map(json.loads, f.open(encoding="utf-8")):
            if v.get("judge") == judge:
                out[v["id"]] = v
    return out


def verdicts3(split: str) -> dict:
    """Final verdicts for one split's picked rows: Claude's (reviews/claude-overrides-{split}.jsonl,
    {"code","verdict","reason","wrong_claim"}) where given, else Luna's. Refuses while any code on the confirm list
    lacks Claude's verdict. Writes reviews/session-verdicts-eval-{split}.jsonl for freeze3."""
    cfg = context.config()
    root = manifest.pilot_root("eval3")
    rv = root / "reviews"
    codes = json.loads((rv / f"blind-eval3-{split}.map.json").read_text(encoding="utf-8"))
    confirm = json.loads((rv / f"confirm-eval3-{split}.json").read_text(encoding="utf-8"))
    path = rv / f"claude-overrides-{split}.jsonl"
    claude = {v["code"]: v for v in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
    if missing := [c for c in confirm if c not in claude]:
        raise ValueError(f"{split}: {len(missing)} codes still need Claude's verdict: {missing[:20]}")
    luna = _luna(root, cfg["pilot_eval3"]["judge"])
    out = [{**(claude.get(c) or {"code": c, "verdict": luna[rid]["verdict"], "reason": luna[rid]["reason"]}),
            "by": "claude" if c in claude else "luna"} for c, rid in codes.items()]
    (rv / f"session-verdicts-eval-{split}.jsonl").write_text(
        "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in out), encoding="utf-8")
    agree = sum(claude[c]["verdict"] == luna[codes[c]]["verdict"] for c in confirm)
    return {"rows": len(out), "claude_checked": len(confirm), "claude_agrees_with_luna": agree,
            "luna_pass_but_claude_fail": sum(luna[codes[c]]["verdict"] == "pass" and claude[c]["verdict"] == "fail"
                                             for c in confirm),
            "fails": sum(v["verdict"] == "fail" for v in out)}


def _rows3(split: str) -> list[dict]:
    """The reviewed prose rows of one split, fixes applied (as v2's freeze): every code needs a verdict, a fail
    needs a fix in reviews/eval-fixes.jsonl, and a fixed row must pass the code checks again."""
    cfg = context.config()
    root = manifest.pilot_root("eval3")
    rv = root / "reviews"
    rows = {r["id"]: r for f in (root / "checked").glob("*.jsonl") for r in map(json.loads, f.open(encoding="utf-8"))}
    jobs_by = {j["job_id"]: j for p in (root / "batches").glob("*.json")
               for j in json.loads(p.read_text(encoding="utf-8"))["jobs"]}
    fx = rv / "eval-fixes.jsonl"
    fixes = {(v["split"], v["code"]): v for v in map(json.loads, fx.open(encoding="utf-8"))} if fx.exists() else {}
    codes = json.loads((rv / f"blind-eval3-{split}.map.json").read_text(encoding="utf-8"))
    verdicts = {v["code"]: v for v in map(json.loads, (rv / f"session-verdicts-eval-{split}.jsonl").open(encoding="utf-8"))}
    out, bad = [], []
    for code, rid in codes.items():
        v, r, fix = verdicts.get(code), dict(rows[rid]), fixes.get((split, code))
        if v is None or (v["verdict"] == "fail" and not fix):
            bad.append(f"{code}: no verdict" if v is None else f"{code}: fail without a fix")
            continue
        for k in ("question", "reasoning", "answer", "used_alias"):
            r[k] = fix[k] if fix and k in fix else r.get(k, "")
        j = jobs_by[r["job_id"]]
        if fix and (p := [x for x in validate.problems(r, validate.grounding(j), j["games"], j["gens"],
                                                         j.get("held_out", False)) if x not in fix.get("accept", [])]):
            bad.append(f"{code}: fix fails code checks: {p}")
        stratum = next(s for s, o in ORIGIN.items() if o == r["origin"])
        out.append({"id": rid, "split": split, "stratum": stratum, "question": r["question"], "reasoning": r["reasoning"],
                    "answer": r["answer"], "evidence": r.get("evidence", ""), "tier": r["complexity"][:2],
                    "persona": r["persona"], "premise": r.get("premise"), "twin_part": 0, "doc": r["doc"],
                    "docs": r.get("docs") or [r["doc"]], "games": r.get("games"), "gens": r.get("gens"),
                    "edited": bool(fix), "bucket": manifest.bucket_of(r["doc"], cfg), "grader": "judge",
                    "qtype": r["qtype"], "difficulty": r["difficulty"], "origin": r["origin"]})
    assert not bad, f"{split}: {len(bad)} unresolved: {bad[:20]}"
    return out


def _skills3(split: str) -> list[dict]:
    return [json.loads(x) for x in (manifest.SYNTH / "eval_v3" / f"skills-{split}.jsonl").open(encoding="utf-8")]


def calib3(n: int = 450) -> dict:
    """The calibration read's rows (E7/E18): n of the reviewed dev + test rows (prose and code), stratified by
    split x qtype x difficulty x grader. Picked before any base run, so base outcomes never choose rows."""
    cfg = context.config()
    rows = [r for split in ("dev", "test") for r in _rows3(split) + _skills3(split)]
    cells: dict = defaultdict(list)
    for r in rows:
        cells[r["split"], r["qtype"], r["difficulty"], r["grader"]].append(r)
    keys = sorted(cells)
    rng = random.Random(cfg["seed"] + 38)
    out = []
    for k, m in zip(keys, manifest.allocate([len(cells[k]) for k in keys], n, 0, max(map(len, cells.values())))):
        out += rng.sample(cells[k], min(m, len(cells[k])))
    rng.shuffle(out)
    path = manifest.pilot_root("eval3") / "calib.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    return {"rows": len(out), "judge": sum(r["grader"] == "judge" for r in out), "path": str(path)}


def freeze3() -> dict:
    """data/eval/v3/{dev,test}.jsonl (reviewed prose + R1's code rows), pages.txt (every page a prose row used,
    for R5's decontamination) and gold_tools.jsonl. Refuses to overwrite: a frozen eval is never changed."""
    cfg = context.config()
    if V3_OUT.exists() and any(V3_OUT.iterdir()):
        raise FileExistsError(f"{V3_OUT} already holds a frozen eval v3; it is never rewritten")
    prose = cfg["pilot_eval3"]["prose"]
    out, pages, stats = {}, set(), {}
    for split in ("dev", "test"):
        rows = _rows3(split)
        got = Counter((r["qtype"], r["difficulty"]) for r in rows)
        want = Counter({(q, f"D{i + 1}"): n for q, c in prose[split].items() for i, n in enumerate(c) if n})
        assert got == want, f"{split}: prose cells differ from the quota: {dict(want - got)} short, {dict(got - want)} over"
        pages |= {p for r in rows for p in r["docs"]}
        out[split] = rows + _skills3(split)
        stats[split] = {"rows": len(out[split]), "judge": len(rows), "edited": sum(r["edited"] for r in rows),
                        **Counter(r["difficulty"] for r in out[split])}
    V3_OUT.mkdir(parents=True, exist_ok=True)
    for split, rows in out.items():
        (V3_OUT / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
    (V3_OUT / "pages.txt").write_text("\n".join(sorted(pages)) + "\n", encoding="utf-8")
    shutil.copy(manifest.SYNTH / "eval_v3" / "gold_tools.jsonl", V3_OUT / "gold_tools.jsonl")
    stats["pages"] = len(pages)
    return stats

if __name__ == "__main__":
    cmds = {"keep": keep, "select": select, "freeze": freeze, "select3": select3, "topup3": topup3, "calib3": calib3, "freeze3": freeze3,
            "verdicts3": lambda: {s: verdicts3(s) for s in ("dev", "test")}}
    print(json.dumps(cmds[sys.argv[1]](), indent=2))

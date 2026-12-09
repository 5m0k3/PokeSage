"""Question vectors for Mac runs on the Qwen index (roadmap v2 rule 8; docs/indexing.md "Question vectors").

No model runs on the Mac, so fixed questions (eval v3's calibration rows, Dataset C's seeds) are embedded on a Colab
GPU with Qwen3-Embedding-0.6B and looked up by text hash afterwards (configs/retrieval_qwen_precomputed.yaml):

    python scripts/query_vectors.py bundle --config configs/retrieval_qwen_precomputed.yaml FILES...
        -> dist/pokesage_queries.zip + dist/pokesage_colab_queries.ipynb (run on a Colab T4, download the output)
    python scripts/query_vectors.py check --config configs/retrieval_qwen_precomputed.yaml --zip dist/queries_output.zip FILES...
        -> probe parity, then appends the new vectors to the store, then the coverage of FILES (exit 1 if any miss)

FILES are jsonl with a `question` field. Each text is the config's instruction + the question, hashed exactly as
the retriever looks it up. The bundle also carries 100 questions the store already has (v2 dev): their new
vectors must match the stored ones (cosine >= 0.9999, F22), so a different model, instruction or runtime is
caught before any vector is used. Promoted from temp_files/scripts/make_query_bundle.py (R3, plan 36).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from pokesage.retrieval import embedder as E
from pokesage.retrieval.embed import append_store
from pokesage.retrieval.retriever import ROOT, load_config

PROBE_SRC = ROOT / "data" / "eval" / "dev.jsonl"
MIN_COS = 0.999        # hard floor: below it the model, instruction or pooling differs (those read ~0.8-0.95)
EXACT_COS = 0.9999     # at or above: identical. Between the two: fp16 / batch-padding noise, judged by retrieval
MIN_SAME_TOP7 = 95     # of 100 probes: identical top-7 parent sections with the stored vs the new vector
# The rule (user, 2026-11-26, after the first Colab run read min 0.99956 / max 1.00051 against the written 0.9999)


def _texts(cfg, files: list[Path]) -> list[str]:
    """instruction + question for every question in FILES, in order, without repeats."""
    out: dict[str, None] = {}
    for f in files:
        for line in Path(f).open(encoding="utf-8"):
            if line.strip() and (q := json.loads(line).get("question")):
                out[cfg.dense.instruction + q] = None
    return list(out)


def _have(cfg) -> set[str]:
    return set((ROOT / cfg.embedder.path / "text_hashes.txt").read_text().split())


def notebook(drive_dir: str = "r3") -> dict:
    """The Colab notebook; it reads and writes Drive's Pokesage/Files/<drive_dir>/ (the folder holding the bundle)."""
    cells = [c.replace("Pokesage/Files/r3", f"Pokesage/Files/{drive_dir}") for c in CELLS]
    return {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": c.splitlines(keepends=True)} for c in cells],
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def bundle(cfg, files: list[Path], out: Path, probe_src: Path = PROBE_SRC, n_probe: int = 100, drive_dir: str = "r3") -> dict:
    have = _have(cfg)
    probes = sorted((t for t in _texts(cfg, [probe_src]) if E.text_hash(t) in have), key=E.text_hash)[:n_probe]
    if len(probes) < n_probe:
        raise ValueError(f"only {len(probes)} probe questions in the store; need {n_probe}")
    new = [t for t in _texts(cfg, files) if E.text_hash(t) not in have]
    out.mkdir(parents=True, exist_ok=True)
    stored = E.PrecomputedEmbedder(ROOT / cfg.embedder.path)
    pvec = np.asarray([stored.vectors[stored.row[E.text_hash(t)]] for t in probes], dtype=np.float16)
    buf = io.BytesIO()
    np.save(buf, pvec)
    meta = {"probes": len(probes), "new": len(new), "instruction": cfg.dense.instruction,
            "model": cfg.embedder.model, "store": str(cfg.embedder.path), "files": [str(f) for f in files]}
    with zipfile.ZipFile(out / "pokesage_queries.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("queries.jsonl", "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in probes + new))
        z.writestr("probe_vectors.npy", buf.getvalue())   # the notebook checks parity itself before embedding
        z.writestr("probe_hashes.txt", "\n".join(E.text_hash(t) for t in probes) + "\n")
        z.writestr("bundle_meta.json", json.dumps(meta, indent=1))
    nb = notebook(drive_dir)
    (out / "pokesage_colab_queries.ipynb").write_text(json.dumps(nb, indent=1))
    return {"probes": len(probes), "new": len(new), "zip": str(out / "pokesage_queries.zip")}


def same_top7(cfg, texts: list[str], old: np.ndarray, new: np.ndarray) -> int:
    """How many texts get the identical top-7 parent sections on the configured index with the old vector and
    with the new one (full hybrid search: BM25 side, fusion and rerank included)."""
    from pokesage.retrieval.retriever import Retriever

    class Fixed:  # the retriever embeds instruction + question; hand it the vector under test instead
        vec: list[float] = []

        def embed(self, _texts):
            return [self.vec]

    r = Retriever.from_config(cfg)
    r.embedder = Fixed()
    same = 0
    for t, a, b in zip(texts, old, new):
        q = t[len(cfg.dense.instruction):]
        ids = []
        for v in (a, b):
            r.embedder.vec = v.tolist()
            ids.append([c["section_id"] for c in r.search(q).contexts])
        same += ids[0] == ids[1]
    return same


def check(cfg, zip_path: Path, files: list[Path], min_cos: float = MIN_COS, probe_src: Path = PROBE_SRC,
          top7=same_top7) -> dict:
    """Probe parity first (nothing is written if it fails), then append, then coverage of FILES."""
    with zipfile.ZipFile(zip_path) as z:
        vecs = np.load(io.BytesIO(z.read("embeddings.npy"))).astype(np.float32)
        hashes = z.read("text_hashes.txt").decode().split()
    if len(hashes) != len(vecs):
        raise ValueError(f"{len(vecs)} vectors but {len(hashes)} hashes")
    norms = np.linalg.norm(vecs, axis=1)
    if not (np.isfinite(vecs).all() and 0.99 < norms.min() and norms.max() < 1.01):
        raise ValueError("vectors are not finite unit vectors")
    folder = ROOT / cfg.embedder.path
    stored = E.PrecomputedEmbedder(folder)
    probe_texts = {E.text_hash(t): t for t in _texts(cfg, [probe_src])}
    probe = [i for i, h in enumerate(hashes) if h in stored.row and h in probe_texts]  # rerun-safe: rows appended
    # by an earlier `check` are in the store too, but only the probe questions are compared
    if not probe:
        raise ValueError("no probe rows: the bundle must carry stored questions")
    cos = [float(np.dot(vecs[i], np.asarray(stored.vectors[stored.row[hashes[i]]], dtype=np.float32))) for i in probe]
    if min(cos) < min_cos:
        raise ValueError(f"probe parity failed: lowest cosine {min(cos):.6f} < {min_cos} (model, instruction or "
                         f"runtime differs from the store's)")
    same = None
    if min(cos) < EXACT_COS:  # fp16 noise zone: does it change what the searches return?
        ts = [probe_texts[hashes[i]] for i in probe]
        old = np.asarray([stored.vectors[stored.row[hashes[i]]] for i in probe], dtype=np.float32)
        same = top7(cfg, ts, old, vecs[probe])
        if same < MIN_SAME_TOP7 * len(probe) / 100:
            raise ValueError(f"probe parity failed: identical top-7 for {same}/{len(probe)} probes "
                             f"(< {MIN_SAME_TOP7}%); lowest cosine {min(cos):.6f}")
    added = append_store(folder, hashes, vecs)
    have = _have(cfg)
    qs = _texts(cfg, files)
    missing = [t for t in qs if E.text_hash(t) not in have]
    return {"probes": len(probe), "min_cos": round(min(cos), 6), "same_top7": same, "added": added,
            "questions": len(qs), "missing": len(missing)}


CELLS = ['''# 1. Setup: GPU, libraries, Drive. Every step prints what it did; a failure prints a traceback and a hint.
import os, sys, time, json, traceback, subprocess
T0 = time.time()
def log(msg): print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)
log(f"python {sys.version.split()[0]}")
try:
    import torch
    assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU, then Run all again"
    log(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}, "
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
except Exception:
    traceback.print_exc(); raise
r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.51", "accelerate"],
                   capture_output=True, text=True)
log(f"pip install rc={r.returncode}" + (f"\\n{r.stderr[-2000:]}" if r.returncode else ""))
import transformers; log(f"transformers {transformers.__version__}")
from google.colab import drive
drive.mount("/content/drive")
DIR = "/content/drive/MyDrive/Pokesage/Files/r3/"   # <- edit only if you put the bundle elsewhere
IN = DIR + "pokesage_queries.zip"
if not os.path.exists(IN):
    raise FileNotFoundError(f"{IN} not found. Is the Drive the one that owns Pokesage/Files/r3? "
                            f"{DIR} holds: {sorted(os.listdir(DIR)) if os.path.isdir(DIR) else 'NO SUCH FOLDER'}")
log(f"found {IN} ({os.path.getsize(IN) / 1e6:.2f} MB)")
''', '''# 2. Load Qwen3-Embedding-0.6B exactly as the chunks and the stored questions were embedded; check the model card
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")  # left padding: last token is real
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cuda").eval()
except Exception:
    traceback.print_exc(); print("HINT: a download error is usually transient: rerun this cell"); raise
log(f"model loaded; dtype {next(model.parameters()).dtype}; GPU mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

@torch.inference_mode()
def embed(texts):
    enc = tokenizer(texts, padding=True, truncation=True, max_length=2048, return_tensors="pt").to("cuda")
    out = model(**enc).last_hidden_state[:, -1]          # last-token pooling
    return F.normalize(out, p=2, dim=1)                   # unit length

I = "Instruct: Given a web search query, retrieve relevant passages that answer the query\\nQuery:"
v = embed([I + "What is the capital of China?", I + "Explain gravity", "The capital of China is Beijing.",
           "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects "
           "and is responsible for the movement of planets around the sun."])
got, want = (v[:2] @ v[2:].T).cpu().tolist(), [[0.7646, 0.1414], [0.1355, 0.6000]]
worst = max(abs(got[i][j] - want[i][j]) for i in range(2) for j in range(2))
log(f"model-card check: scores {[[round(x, 4) for x in r] for r in got]}, want {want}, largest difference {worst:.4f}")
assert worst <= 0.03, "the model does not reproduce the model card's scores: STOP and send this output"
''', '''# 3. Read the bundle: the texts to embed + the 100 probe questions with the Mac store's vectors for them
import zipfile, hashlib, numpy as np, io
z = zipfile.ZipFile(IN)
log(f"bundle files: {z.namelist()}")
meta = json.loads(z.read("bundle_meta.json"))
log(f"bundle meta: {meta}")
texts = [json.loads(l)["text"] for l in z.read("queries.jsonl").decode("utf-8").splitlines() if l.strip()]
probe_vecs = np.load(io.BytesIO(z.read("probe_vectors.npy"))).astype(np.float32)
probe_hashes = z.read("probe_hashes.txt").decode().split()
h = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:20]
hashes = [h(t) for t in texts]
log(f"{len(texts)} texts ({meta['probes']} probes + {meta['new']} new); first text: {texts[0][:120]!r}")
assert len(texts) == meta["probes"] + meta["new"], "text count does not match bundle_meta.json"
assert hashes[:len(probe_hashes)] == probe_hashes, "probe order mismatch: rebuild the bundle on the Mac"
assert all(t.startswith(meta["instruction"]) for t in texts), "a text lacks the instruction: rebuild the bundle"
''', '''# 4. Parity FIRST (F22): re-embed the 100 probes and compare with the Mac store's vectors (cosine >= 0.9999)
pv = embed(texts[:len(probe_hashes)]).float().cpu().numpy()
cos = (pv * probe_vecs).sum(axis=1)
log(f"probe cosine: min {cos.min():.6f}, median {np.median(cos):.6f}, max {cos.max():.6f}")
# Rule (user, 2026-11-26): below 0.999 = a different model/instruction/pooling -> stop. 0.999-0.9999 = fp16 and
# batch-padding noise: continue; the Mac's `check` then requires identical top-7 searches for >= 95/100 probes.
noisy = [(i, float(c), texts[i][len(meta['instruction']):][:80]) for i, c in enumerate(cos) if c < 0.9999]
bad = [x for x in noisy if x[1] < 0.999]
if bad:
    print(f"PARITY FAIL: {len(bad)} probes below 0.999 (first 10):")
    for b in bad[:10]: print("  ", b)
    print("HINT: a cosine this low means a different model revision, instruction or pooling, not rounding. "
          "STOP and send this whole output.")
    raise SystemExit("parity failed")
log(f"parity OK: {len(noisy)} probes in the 0.999-0.9999 noise band (the Mac checks their searches)")
''', '''# 5. Embed every text (probes included, so the Mac check repeats parity), save, zip to Drive
out = np.zeros((len(texts), 1024), dtype=np.float16)
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))    # similar lengths together: little padding
t1 = time.time()
for k in range(0, len(order), 128):
    idx = order[k:k + 128]
    try:
        out[idx] = embed([texts[i] for i in idx]).half().cpu().numpy()
    except Exception:
        traceback.print_exc(); print(f"HINT: batch {k // 128} failed (texts {idx[:3]}...); an OOM means lower 128"); raise
    if (k // 128) % 5 == 0:
        log(f"embedded {min(k + 128, len(order))}/{len(order)} ({time.time() - t1:.0f}s)")
norms = np.linalg.norm(out.astype(np.float32), axis=1)
log(f"norms min {norms.min():.4f} max {norms.max():.4f}; finite {np.isfinite(out).all()}")
assert np.isfinite(out).all() and 0.99 < norms.min() and norms.max() < 1.01, "bad vectors: send this output"
buf = io.BytesIO(); np.save(buf, out)
OUT = DIR + "queries_output.zip"
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zo:
    zo.writestr("embeddings.npy", buf.getvalue())
    zo.writestr("text_hashes.txt", "\\n".join(hashes) + "\\n")
    zo.writestr("embed_meta.json", json.dumps({"model": MODEL_NAME, "dim": 1024, "dtype": "float16", "pooling": "last",
        "rows": len(texts), "probe_min_cos": float(cos.min()), "device": torch.cuda.get_device_name(0),
        "bundle": meta, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
log(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB); flushing Drive (a mounted-Drive write can lag minutes)...")
drive.flush_and_unmount()
log("Drive flushed. DONE: tell Claude 'vectors are on Drive'.")
# On the Mac (Claude runs it): rclone copy, then python scripts/query_vectors.py check --config ... --zip ... FILES
''']


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["bundle", "check"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--zip", type=Path, default=ROOT / "dist" / "queries_output.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--drive-dir", default="r3", help="Drive folder under Pokesage/Files/ that holds the bundle")
    ap.add_argument("files", nargs="+", type=Path)
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = bundle(cfg, a.files, a.out, drive_dir=a.drive_dir) if a.cmd == "bundle" else check(cfg, a.zip, a.files)
    print(json.dumps(res, indent=1))
    return 1 if res.get("missing") else 0


if __name__ == "__main__":
    sys.exit(main())

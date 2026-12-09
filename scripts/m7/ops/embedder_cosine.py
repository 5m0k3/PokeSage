"""Phase 1 step 06 (runbook 1b-embedder-cosine), run on the box in the serve venv with the embedder server up.

20 dev questions whose vectors came in the bundle (made on Colab with the reference model) are embedded again by the
live server (CPU llama-server, or the GPU fallback); rule: every cosine >= 0.999 -> keep this embedder.
Vectors that step 03 appended came from the live server itself, so only the bundle's own rows count: pass the
bundle's row count (the store's text_hashes.txt line count inside the bundle tarball).
  .venv-serve/bin/python scripts/m7/ops/embedder_cosine.py BUNDLE_ROWS
"""
import json
import sys
from pathlib import Path

import numpy as np

from pokesage.retrieval import embedder as E
from pokesage.retrieval.embed import load_config

cfg = load_config(Path("configs/retrieval_qwen.yaml"))
folder = Path(cfg.embedder.path)
bundle_rows = int(sys.argv[1])
row = {h: i for i, h in enumerate((folder / "text_hashes.txt").read_text().split())}
stored = np.load(folder / "embeddings.npy", mmap_mode="r")

texts = []
for line in open("data/eval/dev.jsonl"):
    t = cfg.dense.instruction + json.loads(line)["question"]
    if row.get(E.text_hash(t), bundle_rows) < bundle_rows:   # a bundle row, not one step 03 appended
        texts.append(t)
    if len(texts) == 20:
        break
assert len(texts) == 20, f"only {len(texts)} dev questions have bundle vectors"

live = np.array(E.HttpEmbedder(cfg.embedder.url, cfg.embedder.model, timeout=60.0).embed(texts))
ref = E.unit([stored[row[E.text_hash(t)]] for t in texts])
cos = (E.unit(live) * ref).sum(axis=1)
print(f"embedder cosine on 20 dev questions: min {cos.min():.5f} mean {cos.mean():.5f} "
      f"-> {'PASS (>= 0.999)' if cos.min() >= 0.999 else 'FAIL (< 0.999)'}")
sys.exit(0 if cos.min() >= 0.999 else 1)

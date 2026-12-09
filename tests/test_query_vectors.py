"""scripts/query_vectors.py: Colab question vectors for Mac runs on the Qwen index (R3, plan 36)."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import query_vectors as qv  # noqa: E402

from pokesage.retrieval.embedder import text_hash  # noqa: E402
from pokesage.retrieval.retriever import load_config  # noqa: E402


def _setup(tmp_path, n_probe=3):
    """A store holding the probe questions, a config pointing at it, and an eval file with one known + two new."""
    cfg = load_config(ROOT / "configs" / "retrieval_qwen_precomputed.yaml")
    cfg.embedder.path = tmp_path / "store"
    cfg.embedder.path.mkdir()
    probes = [f"probe question {i}" for i in range(n_probe)]
    rng = np.random.default_rng(0)
    v = rng.normal(size=(n_probe, 1024)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    np.save(cfg.embedder.path / "embeddings.npy", v.astype(np.float16))
    (cfg.embedder.path / "text_hashes.txt").write_text("\n".join(text_hash(cfg.dense.instruction + q) for q in probes) + "\n")
    src = tmp_path / "dev.jsonl"
    src.write_text("".join(json.dumps({"question": q}) + "\n" for q in probes))
    f = tmp_path / "calib.jsonl"
    f.write_text("".join(json.dumps({"question": q}) + "\n" for q in ["probe question 0", "new a", "new b"]))
    return cfg, src, f, v


def _output(tmp_path, cfg, texts, vecs):
    """What the Colab notebook returns: embeddings.npy + text_hashes.txt in a zip."""
    buf = io.BytesIO()
    np.save(buf, vecs.astype(np.float16))
    z = tmp_path / "out.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("embeddings.npy", buf.getvalue())
        zf.writestr("text_hashes.txt", "\n".join(text_hash(t) for t in texts) + "\n")
    return z


def test_bundle_uses_config_instruction(tmp_path):
    cfg, src, f, _ = _setup(tmp_path)
    res = qv.bundle(cfg, [f], tmp_path / "dist", probe_src=src, n_probe=3)
    texts = [json.loads(x)["text"] for x in zipfile.ZipFile(tmp_path / "dist" / "pokesage_queries.zip")
             .read("queries.jsonl").decode().splitlines()]
    assert res == {"probes": 3, "new": 2, "zip": str(tmp_path / "dist" / "pokesage_queries.zip")}
    assert cfg.dense.instruction.startswith("Instruct:") and all(t.startswith(cfg.dense.instruction) for t in texts)
    assert texts[-2:] == [cfg.dense.instruction + "new a", cfg.dense.instruction + "new b"]  # the known one not again
    z = zipfile.ZipFile(tmp_path / "dist" / "pokesage_queries.zip")
    meta = json.loads(z.read("bundle_meta.json"))
    assert meta["probes"] == 3 and meta["instruction"] == cfg.dense.instruction
    pv = np.load(io.BytesIO(z.read("probe_vectors.npy"))).astype(np.float32)
    assert pv.shape == (3, 1024) and np.allclose(np.linalg.norm(pv, axis=1), 1, atol=1e-2)   # the store's own vectors
    import ast
    for cell in json.loads((tmp_path / "dist" / "pokesage_colab_queries.ipynb").read_text())["cells"]:
        ast.parse("".join(cell["source"]))   # the notebook can't run on the Mac: at least it must parse
    with pytest.raises(ValueError, match="probe"):
        qv.bundle(cfg, [f], tmp_path / "dist", probe_src=src, n_probe=4)


def test_check_refuses_low_cosine(tmp_path):
    cfg, src, f, v = _setup(tmp_path)
    texts = [cfg.dense.instruction + q for q in ["probe question 0", "probe question 1", "new a"]]
    bad = np.vstack([v[0], v[2], v[2]])                       # probe 1 got probe 2's vector: a shifted row
    with pytest.raises(ValueError, match="parity"):
        qv.check(cfg, _output(tmp_path, cfg, texts, bad), [f], probe_src=src)
    assert len((cfg.embedder.path / "text_hashes.txt").read_text().split()) == 3   # nothing appended


def test_check_noise_band_is_decided_by_retrieval(tmp_path):
    cfg, src, f, v = _setup(tmp_path)
    texts = [cfg.dense.instruction + q for q in ["probe question 0", "probe question 1", "new a"]]
    noisy = v[:2] + 0.025 * np.eye(1024, dtype=np.float32)[5:7]    # cosine ~0.9999-: inside the noise band
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    z = _output(tmp_path, cfg, texts, np.vstack([noisy, np.eye(1024, dtype=np.float32)[:1]]))
    with pytest.raises(ValueError, match="identical top-7 for 1/2"):
        qv.check(cfg, z, [f], probe_src=src, top7=lambda *a: 1)
    assert qv.check(cfg, z, [f], probe_src=src, top7=lambda *a: 2)["same_top7"] == 2


def test_check_appends_aligned(tmp_path):
    cfg, src, f, v = _setup(tmp_path)
    texts = [cfg.dense.instruction + q for q in ["probe question 0", "new a", "new b"]]
    new = np.eye(1024, dtype=np.float32)[:2]
    res = qv.check(cfg, _output(tmp_path, cfg, texts, np.vstack([v[0], new])), [f], probe_src=src)
    assert res["added"] == 2 and res["missing"] == 0 and res["min_cos"] >= 0.9999
    again = qv.check(cfg, _output(tmp_path, cfg, texts, np.vstack([v[0], new])), [f], probe_src=src)
    assert again["added"] == 0 and again["probes"] == 1   # rerun-safe: appended rows are not taken for probes
    from pokesage.retrieval.embedder import PrecomputedEmbedder
    got = PrecomputedEmbedder(cfg.embedder.path).embed([cfg.dense.instruction + "new b"])
    assert np.allclose(got[0], new[1], atol=1e-3)


def test_notebook_points_at_the_requested_drive_folder():
    """R4: the same notebook serves each batch; only the Drive folder changes."""
    text = json.dumps(qv.notebook("r4"))
    assert "Pokesage/Files/r4/" in text and "Pokesage/Files/r3" not in text
    assert "Pokesage/Files/r3/" in json.dumps(qv.notebook())   # the default is unchanged

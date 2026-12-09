"""runs/<run_id>/manifest.json: everything needed to say exactly what produced a run (roadmap 3.5).

It stores each config's full text (not only its hash), so load_manifest can re-create the configs a run used,
byte for byte, after the files in configs/ have moved on.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pokesage.ingest.common import PROJECT_ROOT
from pokesage.settings import CONFIGS, MODELS, parse


def index_manifest(config: Path = CONFIGS / "retrieval.yaml") -> dict | None:
    """The live retrieval index's manifest (<store.path>/<set>.manifest.json, named by the retrieval config)."""
    import yaml
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    p = PROJECT_ROOT / cfg["store"]["path"] / f"{cfg['set']}.manifest.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    m.pop("self_check", None)  # a long result table; the build's checksum and model identify the index
    return m


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args: str, root: Path = PROJECT_ROOT) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_sha(root: Path = PROJECT_ROOT) -> str:
    """HEAD's sha; in a bundle (no .git) the GIT_SHA file scripts/m7/bundle.sh wrote (it refuses a dirty tree)."""
    f = root / "GIT_SHA"
    return _git("rev-parse", "HEAD", root=root) or (f.read_text().strip() if f.exists() else "")


def write_manifest(run_dir: Path, *, system: str, models: dict[str, str], prompts: list[str],
                   eval_files: list[Path] = (), totals: dict | None = None, extra: dict | None = None,
                   started: str | None = None, configs_dir: Path = CONFIGS,
                   retrieval_config: Path = CONFIGS / "retrieval.yaml") -> dict:
    """Write (or rewrite at the end of a run, with totals) the manifest. Returns it."""
    configs = {}
    for name in [*MODELS, "retrieval"]:  # retrieval too: the retriever settings shape every RAG answer
        p = retrieval_config if name == "retrieval" else configs_dir / f"{name}.yaml"
        if p.exists():
            text = p.read_text(encoding="utf-8")
            configs[name] = {"sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}
    index = index_manifest(retrieval_config)
    m = {
        "run_id": run_dir.name, "system": system,
        "git": {"sha": git_sha(), "dirty": bool(_git("status", "--porcelain"))},
        "configs": configs,
        "prompts": sorted(set(prompts)),
        "models": models,                      # alias -> backend/model id
        "index": index,                        # embedding model, tokenizer, table, chunk checksum
        "eval_files": {str(p): sha256(Path(p)) for p in eval_files},
        "started": started or datetime.now(timezone.utc).isoformat(),
        "ended": datetime.now(timezone.utc).isoformat() if totals is not None else None,
        "totals": totals,
        **(extra or {}),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return m


def load_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def restore_configs(run_dir: Path, out_dir: Path) -> dict:
    """Write the run's configs into out_dir exactly as they were, and return them parsed (validated)."""
    m = load_manifest(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed = {}
    for name, c in m["configs"].items():
        if hashlib.sha256(c["text"].encode()).hexdigest() != c["sha256"]:
            raise ValueError(f"manifest config {name} does not match its hash")
        (out_dir / f"{name}.yaml").write_text(c["text"], encoding="utf-8")
        if name in MODELS:  # retrieval.yaml has its own loader (pokesage/retrieval)
            parsed[name] = parse(name, c["text"])
    return parsed

"""Fetch a few folders of a git repo at a pinned commit, without the whole history.

Why git instead of downloading files over HTTP?
  - A git commit SHA is a perfect version stamp: "PokeAPI @ 3f2a1c..." means
    exactly one set of bytes forever. That's the plan's "pin every source".
  - One command gets hundreds of files; no per-file request loop to babysit.

The three flags that keep it small:
  --depth 1         only the latest commit, no history
  --filter=blob:none  don't download file contents until they're needed
  sparse-checkout   only materialise the folders we asked for
For PokeAPI this turns a multi-hundred-MB repo into ~40 MB of CSVs.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from .common import CACHE_DIR, log


def _git(*args: str, cwd: Path) -> str:
    log.debug("git %s", " ".join(args))
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def sparse_checkout(repo: str, ref: str, paths: list[str]) -> tuple[Path, str]:
    """Check out `paths` of `repo` at `ref` into a temp dir. Returns (dir, commit_sha).

    The caller copies what it needs out and then deletes the dir, so the only
    lasting copy of the data is the snapshot in data/raw/.
    """
    tmp_root = CACHE_DIR / "git"
    tmp_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="clone-", dir=tmp_root))

    try:
        _git("init", "--quiet", cwd=work)
        _git("remote", "add", "origin", repo, cwd=work)
        # --no-cone lets us list sub-folders like data/v2/csv directly.
        _git("sparse-checkout", "set", "--no-cone", *[p.rstrip("/") + "/" for p in paths], cwd=work)
        # Fetching by name works for both branches ("master") and full SHAs, so
        # pinning a commit in the config needs no code change.
        _git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", ref, cwd=work)
        _git("checkout", "--quiet", "FETCH_HEAD", cwd=work)
        commit = _git("rev-parse", "HEAD", cwd=work)
        commit_date = _git("show", "-s", "--format=%cI", "HEAD", cwd=work)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)  # don't leave a half clone behind (e.g. typo in ref)
        raise
    log.info("checked out %s @ %s (%s)", repo, commit[:10], commit_date)
    (work / ".commit_date").write_text(commit_date)
    return work, commit

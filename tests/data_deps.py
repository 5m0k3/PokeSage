"""Tests that need git-ignored data (the merged corpus, eval sets, the search index: wiki-derived, not redistributed)
skip in a fresh clone instead of failing (plan 58 follow-up). Used by tests/conftest.py:
- missing_data(exc): the repo-relative path when a test failed only because a git-ignored file under data/ is missing;
  a missing *tracked* file, or any other error, is not excused.
- @pytest.mark.needs_data("data/..."): for tests that fail indirectly (empty loaders, a subprocess) when data is missing.
"""
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HINT = "build it from the sources: see data/README.md"
EVAL_SETS = ("data/eval/dev.jsonl", "data/eval/test.jsonl", "data/eval/adversarial.jsonl", "data/eval/out_of_scope.jsonl",
             "data/eval/v3/dev.jsonl")
BUILT = ("data/merged/structured/entities.csv", "data/index/lancedb", *EVAL_SETS)   # what a fake-box phase reads


def _ignored(rel: str) -> bool:
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "--no-index", rel], capture_output=True)
    return r.returncode == 0


def missing_data(exc: BaseException | None) -> str | None:
    seen = set()
    while exc is not None and id(exc) not in seen:   # the FileNotFoundError may sit under a wrapping error
        seen.add(id(exc))
        if isinstance(exc, FileNotFoundError) and exc.filename:
            p = Path(exc.filename)
            p = p if p.is_absolute() else REPO / p
            try:
                rel = p.resolve().relative_to(REPO.resolve()).as_posix()
            except ValueError:
                return None   # outside the repo (tmp_path etc.): a real failure
            return rel if rel.startswith("data/") and not p.exists() and _ignored(rel) else None
        exc = exc.__cause__ or exc.__context__
    return None


def first_missing(paths) -> str | None:
    return next((p for p in paths if not (REPO / p).exists()), None)

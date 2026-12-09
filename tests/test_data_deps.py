"""tests/data_deps.py: only a missing *git-ignored* file under data/ excuses a test; everything else still fails."""
import pytest

from data_deps import REPO, first_missing, missing_data

GONE = "data/merged/structured/zz_never_built.csv"   # matches data/merged/** in .gitignore


def fnf(path):
    return FileNotFoundError(2, "No such file or directory", str(path))


def test_missing_ignored_data_file_is_excused():
    assert missing_data(fnf(REPO / GONE)) == GONE
    assert missing_data(fnf(GONE)) == GONE   # a relative path, as the loaders open them


def test_wrapped_error_is_followed():
    try:
        try:
            raise fnf(REPO / GONE)
        except FileNotFoundError as e:
            raise RuntimeError("loader failed") from e
    except RuntimeError as e:
        assert missing_data(e) == GONE


@pytest.mark.parametrize("exc", [
    fnf(REPO / "data/README_never_written.md"),   # under data/ but not ignored: a tracked file is really missing
    fnf("/tmp/zz_elsewhere/x.csv"),                # outside the repo
    fnf(REPO / "pokesage/zz_missing.py"),          # in the repo, not data
    fnf(REPO / "data/README.md"),                  # exists: the error came from something else
    ValueError("bad row"),
    None])
def test_everything_else_still_fails(exc):
    assert missing_data(exc) is None


def test_first_missing():
    assert first_missing(["data/README.md", GONE]) == GONE
    assert first_missing(["data/README.md"]) is None

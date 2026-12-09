"""Coverage of the M7 failure-mode table (docs/m7_failure_modes.md, plan 22 task 6b): every row names a test that
exists, and every alert id health.py can raise has a row, so a new alert can't ship without its pre-mortem line and a
row can't point at a test nobody wrote (3 rows did until plan 23)."""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "docs/m7_failure_modes.md"


def rows():
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in TABLE.read_text().splitlines()
            if re.match(r"\| F\d+ ", l)]


pytestmark = pytest.mark.skipif(not TABLE.exists(), reason="docs/m7_failure_modes.md not in this checkout")


def test_every_failure_row_has_an_existing_test():
    defined = {m for f in (REPO / "tests").glob("test_*.py") for m in re.findall(r"^def (test_\w+)", f.read_text(), re.M)}
    missing = [(r[0], r[-1]) for r in rows() if r[-1] not in defined]
    assert len(rows()) >= 50 and not missing, missing


def test_every_alert_id_in_code_is_in_the_table():
    code = (REPO / "scripts/m7/ops/health.py").read_text()
    ids = set(re.findall(r'alerts\.append\(\(f?"([a-z0-9-]+)', code))
    table = " ".join(r[6] for r in rows())
    assert ids and not [i for i in sorted(ids) if i not in table], ids

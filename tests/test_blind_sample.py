"""scripts/blind_sample.py: the seeded packet the chat reads blind (docs/dataset_c_runbook.md, blind-read protocol)."""
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_blind_sample_is_seeded_and_shows_no_judge_verdict(tmp_path):
    rows = [{"id": f"c5/q{i}/s2a/1", "shape": "s2a_final", "messages": [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": f"question {i}"},
        {"role": "assistant", "content": '{"answer": "a"}', "reasoning_content": "think"}]} for i in range(30)]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / "screen.jsonl").write_text('{"id": "c5/q1/s2a/1", "verdict": "fail", "reason": "SECRET-VERDICT"}\n')
    out = tmp_path / "packet.md"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "blind_sample.py"), "c5", str(data), "5", str(out)], check=True, cwd=ROOT)
    text = out.read_text()
    assert re.findall(r"## \d+\. `(.*?)`", text) == random.Random(7).sample(sorted(r["id"] for r in rows), 5)
    assert "SECRET-VERDICT" not in text and "SYS" not in text

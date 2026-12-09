"""Add stdin to one section of docs/finetuning_logs.md, newest first (user, 2026-11-23): inserted right after that
section's `<!-- start:NAME -->` marker, or under a table's header and separator rows when the section is a table;
under an exclusive lock (the watcher, the resource logger and the operator write to the same file).
  echo "text" | python3 scripts/m7/ops/logmd.py SECTION      sections: summaries | events | resources
"""
import fcntl
import os
import sys
from pathlib import Path

DOC = Path(os.environ.get("LOGMD_DOC") or Path(__file__).resolve().parents[3] / "docs/finetuning_logs.md")
marker = f"<!-- start:{sys.argv[1]} -->\n"
text = sys.stdin.read().rstrip("\n") + "\n"
with open(DOC, "r+", encoding="utf-8") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    doc = fh.read()
    assert doc.count(marker) == 1, f"{marker.strip()} must appear once in {DOC}"
    i = doc.index(marker) + len(marker)
    head, rest = doc[:i], doc[i:]
    if rest.startswith("|"):   # a table: the new row goes under its header and separator
        header, sep, rest = rest.split("\n", 2)
        head += header + "\n" + sep + "\n"
    fh.seek(0)
    fh.write(head + text + rest)
    fh.truncate()

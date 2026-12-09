"""Blind-read sampler for R4 (docs/dataset_c_runbook.md).
Samples k ids with random.Random(7).sample(sorted(ids), k) and prints/saves
only question, sources/notes, think, and answer/tool_calls (no teacher or GLM verdict).

Usage:
    .venv/bin/python scripts/blind_sample.py PART DATA_JSONL K OUT_MD [RUN_DIR]
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path


def strip_teacher(s: str) -> str:
    return re.sub(r"(?:deepseek-cc|qwen-cc)", "<teacher>", s)


def main() -> None:
    part, data_path, k, out_path = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    run_dir = Path(sys.argv[5]) if len(sys.argv) > 5 else data_path.parent
    rows = [json.loads(l) for l in data_path.open(encoding="utf-8") if l.strip()]
    if part == "c1":
        rows = [r for r in rows if r.get("train_think")]
    by_id = {r["id"]: r for r in rows}
    ids = sorted(by_id)
    picked = random.Random(7).sample(ids, min(k, len(ids)))

    jobs = {}
    jf = run_dir / "jobs.jsonl"
    if jf.exists():
        for l in jf.open(encoding="utf-8"):
            if l.strip():
                j = json.loads(l)
                jobs[j["id"]] = j

    lines = [f"# Blind read sample: {part} ({len(picked)} of {len(ids)} rows, seed=7)\n"]
    for idx, rid in enumerate(picked, 1):
        r = by_id[rid]
        lines.append(f"## {idx}. `{strip_teacher(rid)}`\n")
        if part == "c1":
            j = jobs.get(rid) or {}
            lines.append(f"**Question:** {r['question']}\n")
            lines.append(f"**Gold answer:** {r['gold']}\n")
            lines.append(f"**Notes:**\n```\n{j.get('source', '')}\n```\n")
            lines.append(f"**Think:**\n```\n{r.get('reasoning', '')}\n```\n")
        elif part == "c2":
            sid = rid.split("/", 1)[1]
            j = jobs.get(sid) or {}
            ans = r["messages"][-1]["content"]
            think = r.get("reasoning", "")
            lines.append(f"**Question:** {r['question']}  *(train_think={r.get('train_think')}, tier={r.get('tier','')})*\n")
            lines.append(f"**Sources:**\n```\n{j.get('sources', r['messages'][0]['content'])}\n```\n")
            lines.append(f"**Think:**\n```\n{think if think else '(thinking off)'}\n```\n")
            lines.append(f"**Answer JSON:**\n```json\n{ans}\n```\n")
        elif part == "c3":
            user_msg = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            last = r["messages"][-1]
            think = last.get("reasoning_content") or r.get("reasoning", "")
            lines.append(f"**Request (user):**\n```\n{user_msg}\n```\n")
            lines.append(f"**Think:**\n```\n{think if think else '(thinking off)'}\n```\n")
            lines.append(f"**Answer JSON:**\n```json\n{last.get('content', '')}\n```\n")
        else:  # c4 or c5
            msgs = [m for m in r["messages"][:-1] if m["role"] != "system"]
            last = r["messages"][-1]
            think = last.get("reasoning_content", "")
            lines.append("**Conversation + tool outputs:**\n```json\n" + json.dumps(msgs, ensure_ascii=False, indent=1) + "\n```\n")
            lines.append(f"**Think:**\n```\n{think if think else '(thinking off)'}\n```\n")
            lines.append("**Target assistant turn:**\n```json\n" + json.dumps({k_: v for k_, v in last.items() if k_ != "reasoning_content"}, ensure_ascii=False, indent=1) + "\n```\n")
        lines.append("---\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(picked)} rows (of {len(ids)}) -> {out_path}")


if __name__ == "__main__":
    main()

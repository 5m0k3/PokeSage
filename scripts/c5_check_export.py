"""The last check on C5 rows before they may train (docs/dataset_c_runbook.md): every row must render in Qwen3.5-9B's
own chat template with no format problem, and none may come from an eval question or a held-out game.

    .venv/bin/python scripts/c5_check_export.py EXPORT.jsonl [RUN_DIR ...]

The template is the strict one the fake vLLM uses (transformers' Jinja settings and `tojson`): a plain Jinja
environment renders tool specs differently (82 of 149 Q1 rows, 2026-11-28).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]   # tests/: the pinned template and added tokens live with the fakes

from fakebox.fake_vllm import TEMPLATE   # noqa: E402
from pokesage.eval import data as eval_data   # noqa: E402
from pokesage.eval import export as E   # noqa: E402
from pokesage.finetune import data as ft_data   # noqa: E402
from pokesage.finetune import qwen_format   # noqa: E402
from pokesage.synth import context, validate   # noqa: E402

ADDED_PATH = ROOT / "tests" / "fixtures" / "qwen3_5_added_tokens.json"


class StrictQwen35Tokenizer:
    """The real chat template; one token per character except Qwen's added-vocabulary strings."""

    def __init__(self) -> None:
        self.added = json.loads(ADDED_PATH.read_text(encoding="utf-8"))["added_tokens"]
        self.rx = re.compile("(" + "|".join(re.escape(t) for t in sorted(self.added, key=len, reverse=True)) + ")")

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, enable_thinking=True, tokenize=False):
        assert tokenize is False
        return TEMPLATE.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                               enable_thinking=enable_thinking)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.added[p] if p in self.added else ord(c) for p in self.rx.split(text) if p
                for c in ([p] if p in self.added else p)]


def question_id(row: dict) -> str:
    """`c5/<question id>/<node>/<k>` (or `/off`) -> the question id."""
    return row["id"].split("/", 1)[1].rsplit("/", 1 if row.get("shape") == "agent_off" else 2)[0]


def _ledger_summary(run_dirs: list[Path]) -> dict:
    by_model: dict[str, dict] = {}
    for d in run_dirs:
        for lp in (d / "ledger.jsonl", d / "judge" / "ledger.jsonl"):
            if not lp.exists():
                continue
            for line in lp.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                key = f"{r.get('provider', '?')}/{r.get('model', '?')}"
                s = by_model.setdefault(key, {"calls": 0, "cost_usd": 0.0, "input_tokens": 0, "cached_tokens": 0,
                                              "output_tokens": 0, "reasoning_tokens": 0, "hits": 0})
                s["calls"] += 1
                s["cost_usd"] += r.get("cost_usd", 0.0) or 0.0
                s["input_tokens"] += r.get("input_tokens", 0) or 0
                c = r.get("cached_tokens", 0) or 0
                s["cached_tokens"] += c
                s["output_tokens"] += r.get("output_tokens", 0) or 0
                s["reasoning_tokens"] += r.get("reasoning_tokens", 0) or 0
                s["hits"] += 1 if c > 0 else 0
    for s in by_model.values():
        s["cost_usd"] = round(s["cost_usd"], 4)
        s["cache_pct"] = round(100.0 * s["cached_tokens"] / max(s["input_tokens"], 1), 2)
        s["hit_rate_pct"] = round(100.0 * s["hits"] / max(s["calls"], 1), 2)
    return by_model


def _node_stats(run_dirs: list[Path]) -> dict:
    import statistics
    by_node: dict[str, list[int]] = {}
    for d in run_dirs:
        for a in E._spans(d):
            node = a.get("node")
            if node not in E.OUTPUT:
                continue
            out = a.get("langfuse.observation.output") or {}
            is_tool = bool(out.get("tool_calls"))
            key = f"{node}_{'tool' if is_tool else 'final'}"
            tok = context.tokens(out.get("reasoning") or "")
            by_node.setdefault(key, []).append(tok)
    rep = {}
    for k, vals in sorted(by_node.items()):
        s = sorted(vals)
        node, kind = k.rsplit("_", 1)
        lo, hi = E._band(node, kind == "tool")
        rep[k] = {
            "n": len(s),
            "p25": s[len(s) // 4],
            "median": round(statistics.median(s), 1),
            "p75": s[(3 * len(s)) // 4],
            "max": s[-1],
            "band": [lo, hi],
            "in_band": sum(lo <= v <= hi for v in s),
            "below_floor": sum(v < lo for v in s),
            "above_ceil": sum(v > hi for v in s),
        }
    return rep


def _accuracy_breakdown(run_dirs: list[Path]) -> dict:
    seeds = {r["id"]: r for r in eval_data.rows(str(ROOT / "data" / "synth" / "c" / "c5_seeds.jsonl"))}
    out = {}
    for d in run_dirs:
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in (d / "results.jsonl").open(encoding="utf-8") if l.strip()]
        buckets = {"all": [], "knowledge": [], "skill": [], "smogon": [], "non_smogon_know": []}
        for r in rows:
            buckets["all"].append(r)
            if r["grader"] == "judge":
                buckets["knowledge"].append(r)
                doc = (seeds.get(r["id"]) or {}).get("doc") or ""
                buckets["smogon" if "strategy/smogon/" in doc else "non_smogon_know"].append(r)
            else:
                buckets["skill"].append(r)
        sys_rep = {}
        for k, xs in buckets.items():
            if not xs:
                continue
            sys_rep[k] = {
                "n": len(xs),
                "strict_ok": sum(x["verdict"] == "correct" for x in xs),
                "lenient_ok": sum(bool(x["lenient"]) for x in xs),
                "strict_pct": round(100.0 * sum(x["verdict"] == "correct" for x in xs) / len(xs), 1),
                "ungraded": sum(x["verdict"] == "ungraded" for x in xs),
                "errors": sum(bool(x["error"]) for x in xs),
            }
        out[man["system"] + ":" + d.name] = sys_rep
    return out


def check(rows: list[dict], seeds: dict[str, dict]) -> dict:
    """The row checks. seeds: question id -> its seed row, for the held-out-game test."""
    tok = StrictQwen35Tokenizer()
    ev = eval_data.eval_ids()
    check_counts: Counter[str] = Counter()
    render_errors: list[str] = []
    za_rows: list[str] = []
    fallbacks = off_rows = think_toks = ans_toks = over_32k = eval_leaks = bad_index = truncated = 0

    for r in rows:
        qid, last = question_id(r), r["messages"][-1]
        eval_leaks += qid in ev
        said = (last.get("content") or "") + (last.get("reasoning_content") or "")
        if (qid in seeds and E._held_out_seed(seeds[qid])) or context.holdout().search(said):
            za_rows.append(r["id"])
        try:
            answer = json.loads(last.get("content") or "").get("answer")
        except (ValueError, AttributeError):
            answer = None
        truncated += isinstance(answer, str) and bool(validate.answer_truncation_problems(answer))
        bad_index += r.get("index") != "pplx"
        for p in qwen_format.check_row(r, added_vocab=qwen_format.ADDED_VOCAB):
            check_counts[p] += 1
        off_rows += not r.get("thinking")
        try:
            items = ft_data.render_turns(r, tok)
            fallbacks += not r.get("thinking") and len(items) > 1
            for it in items:
                t = sum(b - a for a, b in it["think_spans"])
                think_toks += t
                ans_toks += sum(x != -100 for x in it["labels"]) - t
            over_32k += sum(context.tokens((m.get("content") or "") + (m.get("reasoning_content") or ""))
                            for m in r["messages"]) > 32768
        except Exception as e:
            render_errors.append(f"{r['id']}: {e}")

    return {
        "exported_rows": len(rows),
        "by_group": dict(Counter(r.get("node_group") for r in rows)),
        "by_shape": dict(Counter(r.get("shape") for r in rows)),
        "thinking_on": len(rows) - off_rows,
        "thinking_off": off_rows,
        "thinking_off_fallback_pct": round(100.0 * fallbacks / max(off_rows, 1), 2),
        "check_row_counts": dict(check_counts),
        "render_errors": len(render_errors),
        "render_error_samples": render_errors[:5],
        "approx_rows_over_32k": over_32k,
        "eval_leaks": eval_leaks,
        "za_rows": za_rows,
        "answer_truncation_problems": truncated,
        "non_pplx_index": bad_index,
        "w_think_char_proxy": round(ft_data.w_think(think_toks, ans_toks, 0.10), 4),
    }


def main() -> None:
    export_path = Path(sys.argv[1])
    run_dirs = [Path(p) for p in sys.argv[2:]]
    rows = [json.loads(line) for line in export_path.open(encoding="utf-8") if line.strip()]
    seeds = {r["id"]: r for r in eval_data.rows(str(ROOT / "data" / "synth" / "c" / "c5_seeds.jsonl"))}
    print(json.dumps({
        **check(rows, seeds),
        "ledger_by_model": _ledger_summary(run_dirs),
        "node_think_stats": _node_stats(run_dirs),
        "accuracy_breakdown": _accuracy_breakdown(run_dirs),
    }, indent=2))


if __name__ == "__main__":
    main()

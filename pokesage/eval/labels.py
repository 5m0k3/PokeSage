"""Human-confirmed labels and judge selection (roadmap 6.2). Used live in M3; built and tested offline in M2.

Labels file (data/eval/labels/labels.jsonl): one line per labelled answer
  {id, answer_sha, answer, label, abstained, false_premise_corrected, labeller: "opus"|"user", note}
Opus drafts every label blind; the user confirms or overrides. A "user" line beats an "opus" line for the same answer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pokesage.agents.contract import Answer
from pokesage.cache.base import Cache
from pokesage.eval.stats import cohen_kappa
from pokesage.judges.llm import LLMJudge
from pokesage.llm import guards

LABELS = Path(__file__).resolve().parents[2] / "data" / "eval" / "labels" / "labels.jsonl"


def answer_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_candidate(model: str) -> None:
    """No model grades work it helped shape (roadmap v2 rule 4): never the agent's family (Qwen), never a Dataset C
    teacher (DeepSeek, Qwen3.8-Flash), never Claude (no Claude in automation). GPT-6 Luna judges eval v3 (plan 36)."""
    m = model.lower()
    if guards.banned(m) or m.startswith(("deepseek", "qwen")) or "/deepseek" in m or "/qwen" in m:
        raise ValueError(f"{model} may not judge: the agent's family, a Dataset C teacher or Claude")


def load_labels(path: Path = LABELS) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            x = json.loads(line)
            key = (x["id"], x["answer_sha"])
            if key not in out or x.get("labeller") == "user":   # the user's label wins over Opus's draft
                out[key] = x
    return out


def select(labels: dict, rows: dict[str, dict], clients: dict, cache: Cache) -> dict[str, dict]:
    """Per candidate model: Cohen's kappa against the labels (gold-first prompt) and the share of verdicts that stay
    the same when the reference and the answer swap places (bias check)."""
    out = {}
    for model, client in clients.items():
        check_candidate(model)
        items = list(labels.values())
        first = [LLMJudge(client, cache, "gold_first", model).grade(rows[x["id"]], _ans(x)).label for x in items]
        second = [LLMJudge(client, cache, "answer_first", model).grade(rows[x["id"]], _ans(x)).label for x in items]
        out[model] = {"n": len(items), "kappa": cohen_kappa([x["label"] for x in items], first),
                      "swap_agreement": sum(a == b for a, b in zip(first, second)) / len(items)}
    return out


def _ans(label: dict) -> Answer:
    return Answer(answer_type="answer", answer=label["answer"], confidence="high")


# ---- router answer key (M5): what intent(s) a row's metadata implies, so the router is scored without a new label pass
_STRATUM_INTENTS = {"skill_table_fact": {"fact"}, "skill_legality": {"legality"}, "skill_multi_hop": {"multi_hop", "fact"},
                    "skill_clarify": {"fact"}, "skill_walkthrough_next": {"walkthrough"}, "skill_damage": {"calculation"},
                    "skill_stat": {"calculation"}, "skill_turn_order": {"calculation"}, "skill_catch": {"calculation"},
                    "skill_version_fact": {"fact"}, "skill_multi_hop3": {"multi_hop", "fact"},
                    "skill_team": {"multi_hop", "fact"}, "skill_damage_ko": {"calculation"}}
_BUCKET_INTENTS = {"walkthrough": {"walkthrough", "mechanic", "fact", "knowledge"}, "smogon": {"strategy"}, "mechanic": {"mechanic", "knowledge"},
                   "out_of_scope": {"out_of_scope"},
                   "pokemon": {"fact", "knowledge", "strategy"},   # hand check: usage questions about a species are strategy
                   **dict.fromkeys(("move", "ability", "item"), {"fact", "knowledge"}),
                   **dict.fromkeys(("location", "trainer", "npc", "character", "game", "supplement", "trick"),
                                   {"knowledge", "fact"})}


def expected_intents(row: dict) -> set[str]:
    """Acceptable router intents for a row: stratum first (skills), then bucket. Unknown -> {"knowledge"}, the
    router's own default, so a new bucket is never silently scored as a miss."""
    return set(_STRATUM_INTENTS.get(row.get("stratum"))
               or _BUCKET_INTENTS.get(row.get("bucket")) or {"knowledge"})


def game_dependent_expected(row: dict) -> bool:
    """Only the clarify skill asks a question whose answer depends on a game the user did not name."""
    return row.get("stratum") == "skill_clarify"

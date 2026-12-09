"""scripts/c5_check_export.py: the last check on C5 rows before they may train (strict Qwen 3.5 template)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c5_check_export as C   # noqa: E402
from pokesage.eval import data as eval_data   # noqa: E402
from pokesage.finetune import data as ft_data   # noqa: E402
from test_finetune_data import FakeTok   # noqa: E402

QID = "dossiers/pokemon/x.md#0/1.0@m.1"
TOOLS = [{"type": "function", "function": {"name": "get_pokemon", "description": "Types <b> & stats",
                                           "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}}}]


def row(shape="s2a_tool", rid=f"c5/{QID}/s2a/1", turn=None):
    turn = turn or {"role": "assistant", "content": "", "reasoning_content": "Look it up.",
                    "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_pokemon", "arguments": {"name": "X"}}}]}
    return {"id": rid, "part": "C5", "shape": shape, "thinking": True, "tools": TOOLS, "index": "pplx", "node_group": "s2a",
            "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "What is X?"}, turn]}


def test_question_id_drops_the_part_prefix_and_the_node_suffix():
    assert C.question_id(row()) == QID
    assert C.question_id(row(shape="agent_off", rid=f"c5/{QID}/off")) == QID


def test_an_eval_id_is_counted_as_a_leak(monkeypatch):
    assert C.check([row()], {})["eval_leaks"] == 0
    monkeypatch.setattr(eval_data, "eval_ids", lambda: frozenset({QID}))
    assert C.check([row()], {})["eval_leaks"] == 1


def test_rows_render_exactly_as_the_strict_template_does():
    got = ft_data.render_turns(row(), C.StrictQwen35Tokenizer())
    assert got == ft_data.render_turns(row(), FakeTok())


def test_held_out_games_and_cut_answers_are_reported():
    ans = {"answer_type": "answer", "answer": "It is found in the ", "assumptions": []}
    cut = row(shape="s2a_final", turn={"role": "assistant", "content": json.dumps(ans), "reasoning_content": "Done."})
    rep = C.check([cut], {QID: {"question": "Where is X in Legends: Z-A?", "games": ["Legends: Z-A"]}})
    assert rep["za_rows"] == [cut["id"]] and rep["answer_truncation_problems"] == 1 and rep["render_errors"] == 0

"""Phase 1 step 04 (runbook 1b-template-parity), run on the box in the train venv. Tokenizer only.

For 20 val rows (10 with reasoning, 10 without) and both renderings, the training text from data.render must equal the
pinned model's chat template applied to the whole conversation (what the served model is trained to continue). Also
checks the prompt ids equal what vLLM sends (the prompt encoded alone); the completion ids are what the model
generates after it, token by token.
  .venv-train/bin/python scripts/m7/ops/template_parity.py [VAL_JSONL]
"""
import json
import sys

from pokesage.finetune.data import render, thinking_for


def check(pick: list[dict], tok) -> int:
    """Rows x renderings that don't match (printed); 0 = parity."""
    bad = 0
    for rendering in ("all_on", "split"):
        for r in pick:
            t = thinking_for(r, rendering)
            try:
                ids, labels = render(r, tok, t)
            except ValueError as e:   # all_on on a no-reasoning row is fine; anything else is a finding
                print(f"FAIL {rendering} think={t} {r['id'][:60]}: {e}"); bad += 1; continue
            ours = tok.decode(ids)
            theirs = tok.apply_chat_template(r["messages"], tokenize=False, enable_thinking=t).rstrip("\n")
            text_ok = ours == theirs
            # serving tokenizes the prompt alone, then the model generates; so compare against the prompt-only encoding,
            # not the whole-text one (that merges '\n'+'\n' at the <think> boundary into '\n\n', which serving never sees)
            prompt = tok.apply_chat_template(r["messages"][:-1], add_generation_prompt=True, enable_thinking=t, tokenize=False)
            n = labels.count(-100)
            ids_ok = ids[:n] == tok.encode(prompt, add_special_tokens=False)
            if not (text_ok and ids_ok):
                bad += 1
                i = next((k for k, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
                print(f"FAIL {rendering} think={t} text={text_ok} ids={ids_ok} {r['id'][:60]}\n"
                      f"  ours  …{ours[max(0, i - 80):i + 80]!r}\n  theirs…{theirs[max(0, i - 80):i + 80]!r}")
    return bad


if __name__ == "__main__":
    from transformers import AutoTokenizer
    model, rev = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # configs/finetune.yaml pins
    tok = AutoTokenizer.from_pretrained(model, revision=rev)
    rows = [json.loads(line) for line in open(sys.argv[1] if len(sys.argv) > 1 else "data/synth/final/val.jsonl")]
    pick = [r for r in rows if r["reasoning"]][:10] + [r for r in rows if not r["reasoning"]][:10]
    bad = check(pick, tok)
    print(f"template parity: {2 * len(pick) - bad}/{2 * len(pick)} match ({len(pick)} rows x all_on, split)")
    sys.exit(1 if bad else 0)

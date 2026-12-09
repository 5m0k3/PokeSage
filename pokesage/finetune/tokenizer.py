"""Qwen3.5-9B's real tokenizer on the Mac, without transformers or model weights (R5, plan 44 Task 1).

Only `tokenizer.json` is fetched (≈ 13 MB, pinned revision). The chat template is the strict one the fake vLLM renders
(transformers' Jinja settings and `tojson`), so `data.render_turns` gets exactly the text vLLM builds when serving.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data" / "models" / "qwen3_5_tokenizer" / "tokenizer.json"
URL = "https://huggingface.co/Qwen/Qwen3.5-9B/resolve/{revision}/tokenizer.json"


def fetch(revision: str, dest: Path = DEFAULT) -> Path:
    """Download tokenizer.json at `revision` once; an existing file is kept."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        urllib.request.urlretrieve(URL.format(revision=revision), tmp)
        tmp.replace(dest)
    return dest


class QwenTokenizer:
    """The two methods `data.render_turns` / `data.prepare` call, backed by the Rust tokenizer."""

    def __init__(self, path: Path = DEFAULT) -> None:
        from tokenizers import AddedToken, Tokenizer
        if str(ROOT / "tests") not in sys.path:   # the pinned template lives with the fakes (as scripts/c5_check_export.py)
            sys.path.append(str(ROOT / "tests"))
        from fakebox.fake_vllm import TEMPLATE
        self.tok, self.template = Tokenizer.from_file(str(path)), TEMPLATE
        # transformers also adds tokenizer_config.json's added_tokens_decoder (7 audio/TTS tokens tokenizer.json lacks)
        added = json.loads((ROOT / "tests" / "fixtures" / "qwen3_5_added_tokens.json").read_text())["added_tokens"]
        for s, i in sorted(added.items(), key=lambda x: x[1]):
            if self.tok.token_to_id(s) is None:
                self.tok.add_special_tokens([AddedToken(s, special=True, normalized=False)])
            if self.tok.token_to_id(s) != i:
                raise ValueError(f"added token {s!r}: id {self.tok.token_to_id(s)} != {i} (tokenizer_config)")

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, enable_thinking=True, tokenize=False):
        assert tokenize is False
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    enable_thinking=enable_thinking)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids

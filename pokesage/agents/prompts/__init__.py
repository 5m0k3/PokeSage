"""Prompt files: one per prompt, <name>.md with YAML front matter (name, version, owner_node, variables,
output_schema) and the prompt as the body. A loaded prompt's identity is name@version#<sha256(body)[:8]>; every LLM
call records it, so any result traces back to the exact prompt text. Git is the source of truth (roadmap 3.4)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).parent
FRONT = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.S)
VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    owner_node: str
    variables: tuple[str, ...]
    output_schema: str | None
    body: str

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}#{hashlib.sha256(self.body.encode()).hexdigest()[:8]}"

    def render(self, **values: str) -> str:
        """The body with {{var}} filled. A missing or unexpected variable is an error, not an empty string."""
        missing = set(self.variables) - set(values)
        extra = set(values) - set(self.variables)
        if missing or extra:
            raise ValueError(f"prompt {self.name}: missing {sorted(missing)}, unexpected {sorted(extra)}")
        return VAR.sub(lambda m: str(values[m.group(1)]), self.body)


def load(name: str, pinned: dict[str, str] | None = None, root: Path = HERE) -> Prompt:
    """prompts/<name>.md. `pinned` (configs/agents.yaml `prompts`) must match the file's version if it names it."""
    m = FRONT.match((root / f"{name}.md").read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"prompt {name}: no front matter")
    meta, body = yaml.safe_load(m.group(1)), m.group(2)
    p = Prompt(name=meta["name"], version=str(meta["version"]), owner_node=meta["owner_node"],
               variables=tuple(meta.get("variables") or ()), output_schema=meta.get("output_schema"), body=body)
    if p.name != name:
        raise ValueError(f"prompt file {name}.md says name {p.name}")
    used = set(VAR.findall(body))
    if used != set(p.variables):
        raise ValueError(f"prompt {name}: body uses {sorted(used)}, front matter declares {sorted(p.variables)}")
    if pinned and name in pinned and pinned[name] != p.version:
        raise ValueError(f"prompt {name}: file is {p.version}, configs/agents.yaml pins {pinned[name]}")
    return p

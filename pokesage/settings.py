"""Typed loaders for the configs (configs/llm.yaml, agents.yaml, tools.yaml, eval.yaml, tracing.yaml, finetune.yaml).

Each file is validated on load, the same way as configs/retrieval.yaml: an unknown or misspelt key is an error,
so a typo can't silently fall back to a default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from pokesage.ingest.common import PROJECT_ROOT

CONFIGS = PROJECT_ROOT / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- llm.yaml
class Price(_Strict):
    in_: float = Field(0.0, alias="in")  # "in" is a Python keyword
    cached: float | None = None
    out: float = 0.0

    def rates(self) -> dict:
        return {"in": self.in_, "cached": self.in_ if self.cached is None else self.cached, "out": self.out}


class BatchOn(_Strict):
    """How `--batch` sends this alias: the provider's batch endpoint, and its batch $/M (replies carry no per-call cost)."""
    provider: str
    rates: Price


class Alias(_Strict):
    backend: str
    model: str
    thinking: bool = False
    max_tokens: int = 4096
    terms: Literal["ok", "no", "unknown"] = "unknown"  # may this model's output train another model (roadmap 6.5)?
    thinking_off: dict | None = None  # per-model override of the backend's thinking_off (Luna: reasoning_effort)
    thinking_on: dict | None = None   # per-model override of the backend's thinking_on (judge GLM: effort high)
    timeout_s: float | None = None   # per-call HTTP timeout; wins over the file-wide timeout_s (thinking-on answers take minutes)
    sampling: dict = {}   # sent in the request body: temperature, top_p, top_k, presence_penalty (plan 15, A1)
    echo_reasoning: bool = False   # send earlier turns' reasoning back (DeepSeek thinking-mode tool calls 400 without it)
    batch: BatchOn | None = None   # used by `eval grade --batch` and `eval.export --batch` (pokesage/llm/batch.py)
    thinking_budget: int | None = None   # vLLM thinking_token_budget per call when thinking is on (plan 55, R12 B)
    # S2 nodes whose thinking differs from the alias's (plan 55, R12 #8); a typo'd node name is an error
    node_thinking: dict[Literal["router", "planner", "knowledge", "data", "strategist", "calc", "composer", "critic"],
                        bool] = {}


class Backend(_Strict):
    base_url: str
    key_env: list[str] = []
    tool_calls: Literal["native", "prompted"] = "native"
    structured: Literal["json_schema", "prompt"] = "json_schema"
    window_usd: float | None = None
    week_usd: float | None = None
    thinking_on: dict = {}
    thinking_off: dict = {}
    extra_body: dict = {}   # sent with every request, e.g. OpenRouter provider routing (cheapest bf16 provider)
    schema_with_tools: Literal["response_format", "prompt"] = "response_format"   # "prompt" where response_format blocks tool calls


class SpendCap(_Strict):
    """A total $ limit across every ledger since a date, for backends with no plan windows of their own (OpenRouter)."""
    usd: float
    since: AwareDatetime
    backends: list[str]


class LLMCfg(_Strict):
    aliases: dict[str, Alias | None]
    backends: dict[str, Backend]
    timeout_s: float = 60
    max_retries: int = 2
    prices: dict[str, Price] = {}
    spend_cap: SpendCap | None = None

    def resolve(self, alias: str) -> tuple[Alias, Backend]:
        a = self.aliases.get(alias)
        if a is None:
            raise KeyError(f"alias '{alias}' is not configured in configs/llm.yaml")
        if a.backend not in self.backends:
            raise KeyError(f"alias '{alias}' names unknown backend '{a.backend}'")
        return a, self.backends[a.backend]


# ---------------------------------------------------------------- agents.yaml
class Budgets(_Strict):
    tool_calls: int
    repair_tool_calls: int
    tool_cap: int
    specialist_turns: int
    model_turns: int
    critic_loops: int
    wall_clock_s: float      # a safety fuse, not the stop rule (roadmap 10.2)
    tool_result_chars: int = 30000   # one tool result is cut above this (S2a, M4); cuts are counted in meta


class ThinkingOn(_Strict):
    timeouts_s: dict[str, float]
    wall_clock_s: float


class AgentsCfg(_Strict):
    interaction_mode: Literal["benchmark", "chat"]
    budgets: Budgets
    timeouts_s: dict[str, float]
    nodes: dict[str, bool]
    prompts: dict[str, str] = {}
    thinking_on: ThinkingOn | None = None   # node timeouts and wall-clock fuse when the client thinks
    vllm_off: ThinkingOn | None = None      # the same, thinking off on the vllm backend (shares a queue with thinking on)


# ---------------------------------------------------------------- tools.yaml
class ToolsCfg(_Strict):
    duckdb_path: str
    calc_timeout_s: float = 2.0
    search_parents: int = 7               # parent sections per search_knowledge call (k, roadmap 5.3)
    low_confidence_signals: str = "[]"    # JSON list of knowledge.signals() names that set low_confidence
    data_version: str | None = None


# ---------------------------------------------------------------- eval.yaml
class EvalCfg(_Strict):
    splits: dict[str, str]
    gold_tools: list[str]   # merged by row id; a row id in two files must carry the same gold
    judge_alias: str
    bootstrap_samples: int
    report_dir: str


# ---------------------------------------------------------------- tracing.yaml
class TracingCfg(_Strict):
    runs_dir: str = "runs"
    langfuse: bool = False
    sample_rate: float = 1.0
    mask_content: bool = False


# ---------------------------------------------------------------- finetune.yaml
class FinetuneCfg(_Strict):
    base_model: str
    revision: str
    vllm_version: str
    target_modules: list[str]
    rendering: Literal["all_on", "split"]
    window_sort: bool
    val_data: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    gradient_checkpointing: bool | str
    batch_size: int
    grad_accum: int
    lr: float
    epochs: int
    max_steps: int
    warmup_steps: int
    min_lr_rate: float
    optim: str
    weight_decay: float
    max_len: int
    eval_save_steps: int
    logging_steps: int
    seed: int
    keep_last: int
    rclone_remote: str | None = None
    keep_adapters: bool = False   # copy each checkpoint's adapter to adapters/step-N/ (plan 30 scans)
    stop_at: int | None = None    # end at this step, checkpoint kept, schedule still the full run's (plan 46: 65, 195)
    max_batch_tokens: int = 32768   # padded tokens per micro-batch inside an optimizer step (plan 35)
    w_think_floor: float = 0.10     # think-token loss weight floor (plan 33)
    w_think: float | dict[str, float] | None = None   # fixed think weight (or per part); None = data.w_think formula
    assemble: dict = {}             # Dataset C assembly decisions (R5): see configs/finetune.yaml


MODELS = {"llm": LLMCfg, "agents": AgentsCfg, "tools": ToolsCfg, "eval": EvalCfg, "tracing": TracingCfg,
          "finetune": FinetuneCfg}


def load(name: str, root: Path = CONFIGS):
    """configs/<name>.yaml as its typed model. Raises pydantic.ValidationError on an unknown key or bad value."""
    return parse(name, (root / f"{name}.yaml").read_text(encoding="utf-8"))


def parse(name: str, text: str):
    return MODELS[name](**(yaml.safe_load(text) or {}))


def agents_for(thinking: bool, backend: str | None = None) -> AgentsCfg:
    """configs/agents.yaml; its `thinking_on` block (thinking on) or `vllm_off` block (thinking off on the vllm backend)
    replaces the node timeouts and the wall clock."""
    cfg = load("agents")
    block = cfg.thinking_on if thinking else cfg.vllm_off if backend == "vllm" else None
    if not block:
        return cfg
    return cfg.model_copy(update={"timeouts_s": block.timeouts_s,
                                  "budgets": cfg.budgets.model_copy(update={"wall_clock_s": block.wall_clock_s})})

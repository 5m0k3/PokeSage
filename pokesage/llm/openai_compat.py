"""Any OpenAI-compatible chat-completions server: CommandCode now, vLLM on a rented GPU later (roadmap 3.2).

Uses the openai SDK with its own retries switched off: BaseClient retries, because it has to tell a burst rate
limit (retry) from a plan's spending cap (stop) and from a policy block (stop everything), which the SDK can't.
"""

from __future__ import annotations

import os

import openai

from pokesage.llm import guards
from pokesage.llm.client import BaseClient


class OpenAICompatClient(BaseClient):
    def __init__(self, *, backend_name: str, base_url: str, key_env: list[str], tool_mode: str = "native",
                 structured: str = "json_schema", timeout_s: float = 60, **kw) -> None:
        super().__init__(**kw)
        self.backend_name, self.tool_mode, self.structured = backend_name, tool_mode, structured
        guards.load_env()
        key = next((os.environ[k] for k in key_env if os.environ.get(k)), None)
        if key_env and not key:
            raise RuntimeError(f"no API key for backend {backend_name}: set one of {key_env} in .env")
        self.sdk = openai.OpenAI(base_url=base_url, api_key=key or "none", timeout=timeout_s, max_retries=0,
                                 default_headers={"X-Title": "PokeSage"})

    def _send(self, body: dict) -> dict:
        body = dict(body)
        extra = body.pop("extra_body", None)
        try:
            resp = self.sdk.chat.completions.create(**body, extra_body=extra)
        except openai.APIStatusError as e:
            raise guards.classify(e.status_code, e.response.text) from None
        except (openai.APITimeoutError, openai.APIConnectionError) as e:
            err = RuntimeError(f"API: {type(e).__name__}: {e}")
            err.transient = True
            raise err from None
        return resp.model_dump()

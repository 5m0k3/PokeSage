"""Tracing for every node, LLM call, tool call, retrieval and cache lookup (roadmap 3.5).

One OpenTelemetry TracerProvider per run, with two outputs:
- runs/<run_id>/trace.jsonl, always and complete: the source of truth for reports;
- Langfuse Cloud, when configs/tracing.yaml says so and the LANGFUSE_* keys are in .env, for looking around.
  Langfuse 5.x attaches its exporter to our provider and reads `langfuse.*` span attributes (observation type,
  model, usage, cost). A Langfuse failure never stops the run; failures are counted in Run.export_errors.

Usage:
    run = start_run(system="s0")
    with span("llm", kind="generation", node="composer", model=...) as s:
        ...; s.set(output_tokens=12)
    end_run()
"""

from __future__ import annotations

import json
import logging
import os
import random
import secrets
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode, get_current_span

from pokesage.ingest.common import PROJECT_ROOT

log = logging.getLogger(__name__)
SCOPE = "pokesage"
CONTENT_ATTRS = ("langfuse.observation.input", "langfuse.observation.output")  # dropped from Langfuse when masked
LF = "langfuse.observation."
LOCAL_ONLY = ("sends",)  # raw request/response records for ReplayLLM: JSONL only, stripped from the Langfuse export


class JsonlExporter(SpanExporter):
    """Writes each finished span as one JSON line. Synchronous, so the file is complete when a call returns."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        with self.path.open("a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps({
                    "name": s.name,
                    "trace_id": f"{s.context.trace_id:032x}", "span_id": f"{s.context.span_id:016x}",
                    "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
                    "start": datetime.fromtimestamp(s.start_time / 1e9, timezone.utc).isoformat(),
                    "duration_ms": round((s.end_time - s.start_time) / 1e6, 2),
                    "status": s.status.status_code.name,
                    "attrs": {k: _decode(v) for k, v in (s.attributes or {}).items()},
                }, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS


def _decode(v: Any) -> Any:
    """Langfuse wants JSON strings in some attributes; the local file keeps them as structures."""
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            pass
    return list(v) if isinstance(v, tuple) else v


class _ErrorCounter(logging.Handler):
    """shortcut: counts Langfuse SDK error log lines as export failures; wrap the exporter itself if the count
    ever needs to be exact."""

    def __init__(self, run: "Run") -> None:
        super().__init__(logging.ERROR)
        self.run = run

    def emit(self, record: logging.LogRecord) -> None:
        self.run.export_errors += 1


@dataclass
class Run:
    run_id: str
    dir: Path
    system: str
    provider: TracerProvider
    langfuse: Any = None            # the Langfuse client when exporting there, else None
    langfuse_reason: str = ""       # why Langfuse is off, if it is
    export_errors: int = 0
    started: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def trace_path(self) -> Path:
        return self.dir / "trace.jsonl"


_run: Run | None = None


def current_run() -> Run | None:
    return _run


def new_run_id(system: str) -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{system}-{secrets.token_hex(3)}"


def start_run(system: str, run_id: str | None = None, cfg=None, runs_dir: Path | None = None) -> Run:
    """Open runs/<run_id>/ and the run's tracer. `cfg` is configs/tracing.yaml (loaded if None)."""
    global _run
    if _run is not None:
        end_run()
    from pokesage import settings
    from pokesage.llm.guards import load_env
    cfg = cfg or settings.load("tracing")
    run_id = run_id or new_run_id(system)
    rdir = (runs_dir or PROJECT_ROOT / cfg.runs_dir) / run_id
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonlExporter(rdir / "trace.jsonl")))
    run = Run(run_id=run_id, dir=rdir, system=system, provider=provider)
    load_env()
    if not cfg.langfuse:
        run.langfuse_reason = "off in configs/tracing.yaml"
    elif not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        run.langfuse_reason = "no LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env"
    elif random.random() >= cfg.sample_rate:
        run.langfuse_reason = f"not sampled (sample_rate {cfg.sample_rate})"
    else:
        try:
            run.langfuse = _attach_langfuse(provider, cfg.mask_content)
            logging.getLogger("langfuse").addHandler(_ErrorCounter(run))
        except Exception as e:  # tracing must never stop a run
            run.langfuse_reason = f"langfuse init failed: {e}"
            log.warning("Langfuse off for this run: %s", e)
    _run = run
    return run


def _attach_langfuse(provider: TracerProvider, mask: bool):
    from langfuse import Langfuse
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    # local-only attributes never leave the machine; mask_content also drops questions, evidence and answers
    # (metadata such as model, tokens, cost and prompt id stays)
    drop = (*LOCAL_ONLY, *(CONTENT_ATTRS if mask else ()))

    def strip(*, params):
        return MaskOtelSpansResult(span_patches={k: OtelSpanPatch(delete_attributes=drop) for k in params.spans})

    return Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"], secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                    host=os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL"),
                    tracer_provider=provider,
                    should_export_span=lambda s: s.instrumentation_scope is not None
                    and s.instrumentation_scope.name == SCOPE,
                    mask_otel_spans=strip)


def end_run() -> None:
    """Flush both outputs and close the run's tracer."""
    global _run
    if _run is None:
        return
    try:
        if _run.langfuse is not None:
            _run.langfuse.flush()
        _run.provider.force_flush()
        _run.provider.shutdown()
    except Exception as e:  # a Langfuse outage at shutdown is counted, not raised
        _run.export_errors += 1
        log.warning("trace flush failed: %s", e)
    _run = None


class SpanHandle:
    def __init__(self, otel_span) -> None:
        self._s = otel_span

    def set(self, **attrs: Any) -> None:
        _set(self._s, attrs)


def _set(s, attrs: dict) -> None:
    """Plain attributes for the JSONL, plus the langfuse.* ones Langfuse renders (model, usage, cost, I/O)."""
    for k, v in attrs.items():
        if v is None:
            continue
        if k == "input":
            s.set_attribute(LF + "input", json.dumps(v, ensure_ascii=False, default=str))
        elif k == "output":
            s.set_attribute(LF + "output", json.dumps(v, ensure_ascii=False, default=str))
        else:
            # Langfuse shows plain attributes as metadata ("attributes.<key>"), so no langfuse.*.metadata copy
            s.set_attribute(k, v if isinstance(v, (str, bool, int, float)) else json.dumps(v, default=str))
    if "model" in attrs:
        s.set_attribute(LF + "model.name", attrs["model"])
    if "input_tokens" in attrs or "output_tokens" in attrs:
        s.set_attribute(LF + "usage_details", json.dumps({"input": attrs.get("input_tokens", 0),
                                                         "output": attrs.get("output_tokens", 0),
                                                         "reasoning": attrs.get("reasoning_tokens", 0),
                                                         "cached": attrs.get("cached_tokens", 0)}))
    if attrs.get("cost_usd") is not None:
        s.set_attribute(LF + "cost_details", json.dumps({"total": attrs["cost_usd"]}))
    if attrs.get("error"):
        s.set_attribute(LF + "level", "ERROR")
        s.set_status(Status(StatusCode.ERROR, str(attrs["error"])[:500]))


@contextmanager
def span(name: str, kind: str = "span", **attrs: Any) -> Iterator[SpanHandle]:
    """One timed operation. kind: span | generation (LLM call) | tool | retriever | agent | chain (Langfuse types).
    Every span carries run_id and system; an exception is recorded on the span and re-raised."""
    run = _run
    tracer = (run.provider if run else TracerProvider()).get_tracer(SCOPE)
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as s:
        s.set_attribute("langfuse.observation.type", kind)
        if run:
            s.set_attribute("run_id", run.run_id)
            s.set_attribute("system", run.system)
            s.set_attribute("session.id", run.run_id)  # groups a run's traces in Langfuse
        _set(s, attrs)
        try:
            yield SpanHandle(s)
        except BaseException as e:
            _set(s, {"error": f"{type(e).__name__}: {e}"})
            raise


def current_span_set(**attrs: Any) -> None:
    """Add attributes to whichever span is open (e.g. cache hit or miss from cached_call). No-op outside a span."""
    s = get_current_span()
    if s.is_recording():
        _set(s, attrs)

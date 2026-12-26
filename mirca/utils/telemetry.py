"""MIRCA OpenTelemetry instrumentation.

Usage:
    from mirca.utils.telemetry import init_telemetry, tracer, llm_span

    init_telemetry()   # once at process entry point (reads config.yaml observability section)

    with tracer().start_as_current_span("act_agent.run") as span:
        span.set_attribute("mirca.task_id", task_id)
        ...

Before init_telemetry() is called, tracer() and meter() return noop providers —
all span/metric calls are silently discarded, no exceptions raised.
"""

import os
from contextlib import contextmanager
from typing import Generator

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import StatusCode  # re-exported for convenience

__all__ = [
    "init_telemetry",
    "tracer",
    "meter",
    "llm_span",
    "StatusCode",
    "GEN_AI_SYSTEM",
    "GEN_AI_MODEL",
    "GEN_AI_INPUT_TOKENS",
    "GEN_AI_OUTPUT_TOKENS",
    "GEN_AI_FINISH_REASON",
    "GEN_AI_OPERATION",
]

# GenAI semantic convention attributes (aligned with OTEL gen_ai spec)
GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_MODEL = "gen_ai.request.model"
GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_FINISH_REASON = "gen_ai.response.finish_reasons"
GEN_AI_OPERATION = "gen_ai.operation.name"

_initialized = False


def init_telemetry(
    service_name: str = "mirca",
    otlp_endpoint: str = "",
) -> None:
    """Initialize OTEL TracerProvider and MeterProvider.

    Priority for endpoint: argument → OTEL_EXPORTER_OTLP_ENDPOINT env var.
    When no endpoint is configured, falls back to ConsoleSpanExporter (debug).
    Idempotent: safe to call multiple times.
    """
    global _initialized
    if _initialized:
        return

    resource = Resource.create({"service.name": service_name})

    # ── Tracer ──────────────────────────────────────────────────────────────
    tp = TracerProvider(resource=resource)
    endpoint = (
        otlp_endpoint
        or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
        or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    )
    if endpoint:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        tp.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    else:
        tp.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(tp)

    # ── Meter ───────────────────────────────────────────────────────────────
    readers = []
    metrics_endpoint = (
        otlp_endpoint
        or os.getenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "")
        or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    )
    if metrics_endpoint:
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
        readers.append(
            PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=metrics_endpoint))
        )
    mp = MeterProvider(resource=resource, metric_readers=readers)
    metrics.set_meter_provider(mp)

    _initialized = True


def tracer() -> trace.Tracer:
    """Return the MIRCA tracer.

    Before init_telemetry() is called this returns a noop tracer — spans are
    created but never exported. No RuntimeError is raised.
    """
    return trace.get_tracer("mirca")


def meter() -> metrics.Meter:
    """Return the MIRCA meter.

    Before init_telemetry() is called this returns a noop meter.
    """
    return metrics.get_meter("mirca")


@contextmanager
def llm_span(
    operation: str,
    model: str,
    task_id: str = "",
    phase: str = "",
) -> Generator[trace.Span, None, None]:
    """Context manager wrapping a single LLM call with GenAI semantic attributes.

    Example:
        with llm_span("chat", model="Qwen3.6-35B-A3B", task_id=task_id, phase="act_agent") as span:
            response = client.chat(...)
            span.set_attribute(GEN_AI_INPUT_TOKENS, response.usage.prompt_tokens)
            span.set_attribute(GEN_AI_OUTPUT_TOKENS, response.usage.completion_tokens)
    """
    with tracer().start_as_current_span(f"gen_ai.{operation}") as span:
        span.set_attribute(GEN_AI_SYSTEM, "openai")   # vLLM exposes OpenAI-compatible API
        span.set_attribute(GEN_AI_MODEL, model)
        span.set_attribute(GEN_AI_OPERATION, operation)
        if task_id:
            span.set_attribute("mirca.task_id", task_id)
        if phase:
            span.set_attribute("mirca.phase", phase)
        yield span

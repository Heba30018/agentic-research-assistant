"""Metrics (Prometheus), tracing (OpenTelemetry) and structured JSON logging.

Tracing is a no-op until ``setup_tracing`` is called with an OTLP endpoint, so library code can
create spans unconditionally at near-zero cost.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager

from opentelemetry import trace
from prometheus_client import Counter, Histogram

tracer = trace.get_tracer("research_assistant")

# ---- metrics -----------------------------------------------------------------------------------
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120)

HTTP_REQUESTS = Counter("ra_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram(
    "ra_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=LATENCY_BUCKETS,
)
RETRIEVAL_LATENCY = Histogram(
    "ra_retrieval_duration_seconds",
    "Retrieval latency (incl. reranking)",
    ["mode", "rerank"],
    buckets=LATENCY_BUCKETS,
)
LLM_TOKENS = Counter("ra_llm_tokens_total", "LLM tokens used by the agent", ["model", "kind"])
LLM_COST = Counter("ra_llm_cost_usd_total", "Estimated LLM cost in USD", ["model"])
AGENT_TOOL_CALLS = Histogram(
    "ra_agent_tool_calls", "Tool calls per question", buckets=(0, 1, 2, 3, 4, 5, 6, 8, 10)
)
AGENT_STEP_LIMIT = Counter("ra_agent_step_limit_total", "Questions that hit the step budget")
AGENT_ERRORS = Counter("ra_agent_errors_total", "Agent runs that raised", ["error"])


@contextmanager
def observe(histogram: Histogram, **labels: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        histogram.labels(**labels).observe(time.perf_counter() - start)


# ---- tracing -----------------------------------------------------------------------------------
def setup_tracing(service_name: str, otlp_endpoint: str | None) -> bool:
    """Export spans over OTLP/HTTP (e.g. to Jaeger or an OpenTelemetry Collector)."""
    if not otlp_endpoint:
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    endpoint = otlp_endpoint.rstrip("/") + "/v1/traces"
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    return True


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


# ---- logging -----------------------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the active trace id so logs and traces can be joined."""

    RESERVED = set(vars(logging.makeLogRecord({})))

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if trace_id := current_trace_id():
            payload["trace_id"] = trace_id
        payload.update({k: v for k, v in vars(record).items() if k not in self.RESERVED})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter() if json_logs else logging.Formatter("%(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)

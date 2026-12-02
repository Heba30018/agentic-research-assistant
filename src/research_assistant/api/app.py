"""HTTP API (FastAPI). Run with ``ra serve`` and open http://localhost:8000/docs.

Operational endpoints:
  GET /health   liveness  - the process is up
  GET /ready    readiness - the index is loaded and requests can be served
  GET /metrics  Prometheus metrics
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from research_assistant import __version__
from research_assistant.agent import ResearchAgent
from research_assistant.config import Settings, get_settings
from research_assistant.models import Paper, RetrievedChunk
from research_assistant.observability import (
    AGENT_ERRORS,
    AGENT_STEP_LIMIT,
    AGENT_TOOL_CALLS,
    HTTP_LATENCY,
    HTTP_REQUESTS,
    LLM_COST,
    LLM_TOKENS,
    current_trace_id,
    setup_logging,
    setup_tracing,
    tracer,
)
from research_assistant.service import ResearchService, build_llm, build_service

log = logging.getLogger("research_assistant.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Citation(BaseModel):
    paper_id: str
    page: int
    section: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    tool_calls: list[str]
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    trace_id: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    paper_id: str | None = None


@lru_cache
def get_service() -> ResearchService:
    return build_service(get_settings())


@lru_cache
def get_agent() -> ResearchAgent:
    s = get_settings()
    return ResearchAgent(build_llm(s.chat_model, s), get_service(), s.max_agent_steps)


ServiceDep = Annotated[ResearchService, Depends(get_service)]
AgentDep = Annotated[ResearchAgent, Depends(get_agent)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s.log_level, s.json_logs)
    if setup_tracing("research-assistant", s.otlp_endpoint):
        log.info("tracing enabled", extra={"otlp_endpoint": s.otlp_endpoint})
    yield


app = FastAPI(title="Agentic Research Assistant", version=__version__, lifespan=lifespan)

UNTRACKED = {"/metrics", "/health", "/ready"}


@app.middleware("http")
async def telemetry(request: Request, call_next):
    """Request id, latency/status metrics and one structured access-log line per request."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")  # template, not raw path: bounded cardinality
        if path not in UNTRACKED:
            elapsed = time.perf_counter() - start
            HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            HTTP_LATENCY.labels(request.method, path).observe(elapsed)
            log.info(
                "request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "route": path,
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 1),
                },
            )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/ready")
def ready() -> JSONResponse:
    try:
        service = app.dependency_overrides.get(get_service, get_service)()
        n = len(service.retriever.index)
    except Exception as exc:  # index missing or unreadable
        return JSONResponse({"status": "not ready", "reason": str(exc)}, status_code=503)
    return JSONResponse({"status": "ready", "chunks": n})


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/papers", response_model=list[Paper])
def papers(service: ServiceDep) -> list[Paper]:
    return service.list_papers()


@app.post("/search", response_model=list[RetrievedChunk])
def search(req: SearchRequest, service: ServiceDep) -> list[RetrievedChunk]:
    return service.search(req.query, paper_id=req.paper_id, k=req.k)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, agent: AgentDep, settings: SettingsDep) -> AskResponse:
    with tracer.start_as_current_span("http.ask"):
        trace_id = current_trace_id()
        try:
            r = agent.ask(req.question)
        except Exception as exc:  # surface upstream (LLM/API) failures as 502, not 500
            AGENT_ERRORS.labels(type(exc).__name__).inc()
            log.exception("agent failed")
            raise HTTPException(status_code=502, detail=f"Agent failed: {exc}") from exc

    cost = r.cost_usd(settings.prices)
    model = r.model or "unknown"
    LLM_TOKENS.labels(model, "input").inc(r.input_tokens)
    LLM_TOKENS.labels(model, "output").inc(r.output_tokens)
    if cost is not None:
        LLM_COST.labels(model).inc(cost)
    AGENT_TOOL_CALLS.observe(len(r.tool_calls))
    if r.step_limit_reached:
        AGENT_STEP_LIMIT.inc()

    return AskResponse(
        answer=r.answer,
        citations=[
            Citation(paper_id=c.paper_id, page=c.page, section=c.section) for c in r.contexts
        ],
        tool_calls=[f"{t.name}({t.args})" for t in r.tool_calls],
        latency_s=round(r.latency_s, 3),
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        cost_usd=cost,
        trace_id=trace_id,
    )

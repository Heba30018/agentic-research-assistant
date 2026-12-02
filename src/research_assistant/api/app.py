"""HTTP API (FastAPI). Run with ``ra serve`` and open http://localhost:8000/docs."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from research_assistant import __version__
from research_assistant.agent import ResearchAgent
from research_assistant.config import Settings, get_settings
from research_assistant.models import Paper, RetrievedChunk
from research_assistant.service import ResearchService, build_llm, build_service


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

app = FastAPI(title="Agentic Research Assistant", version=__version__)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/papers", response_model=list[Paper])
def papers(service: ServiceDep) -> list[Paper]:
    return service.list_papers()


@app.post("/search", response_model=list[RetrievedChunk])
def search(req: SearchRequest, service: ServiceDep) -> list[RetrievedChunk]:
    return service.search(req.query, paper_id=req.paper_id, k=req.k)


@app.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    agent: AgentDep,
    settings: SettingsDep,
) -> AskResponse:
    try:
        r = agent.ask(req.question)
    except Exception as exc:  # surface upstream (LLM/API) failures as 502, not 500
        raise HTTPException(status_code=502, detail=f"Agent failed: {exc}") from exc
    return AskResponse(
        answer=r.answer,
        citations=[
            Citation(paper_id=c.paper_id, page=c.page, section=c.section) for c in r.contexts
        ],
        tool_calls=[f"{t.name}({t.args})" for t in r.tool_calls],
        latency_s=round(r.latency_s, 3),
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        cost_usd=r.cost_usd(settings.prices),
    )

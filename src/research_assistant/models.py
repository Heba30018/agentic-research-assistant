"""Core data models shared across ingestion, retrieval, agent and evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Paper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published: str = ""
    pdf_url: str = ""


class Page(BaseModel):
    paper_id: str
    number: int  # 1-based
    text: str


class Chunk(BaseModel):
    id: str
    paper_id: str
    paper_title: str = ""
    section: str = ""
    page: int
    text: str

    def citation(self) -> str:
        return f"[{self.paper_id}, p.{self.page}]"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    source: str = ""  # which retriever produced the final score: bm25 | dense | hybrid | rerank

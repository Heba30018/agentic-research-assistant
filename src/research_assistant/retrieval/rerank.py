"""Second-stage rerankers that rescore the hybrid candidates against the query."""

from __future__ import annotations

from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from research_assistant.models import RetrievedChunk


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[RetrievedChunk], k: int
    ) -> list[RetrievedChunk]: ...


class _Scores(BaseModel):
    scores: list[int] = Field(
        description="One relevance score from 0 (irrelevant) to 10 (directly answers) per passage, "
        "in the same order as the passages."
    )


_SYSTEM = (
    "You rate how useful each passage is for answering the question. Judge only relevance to "
    "the question, not writing quality. Return exactly one integer score per passage."
)


class LLMReranker:
    """Listwise LLM reranker: one call scores all candidates (cheap with a small model)."""

    def __init__(self, llm: BaseChatModel, max_chars: int = 700):
        self.scorer = llm.with_structured_output(_Scores, method="function_calling")
        self.max_chars = max_chars

    def rerank(self, query: str, candidates: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        passages = "\n\n".join(
            f"[{i}] {c.chunk.text[: self.max_chars]}" for i, c in enumerate(candidates)
        )
        result: _Scores = self.scorer.invoke(
            [SystemMessage(_SYSTEM), HumanMessage(f"Question: {query}\n\nPassages:\n{passages}")]
        )
        scores = list(result.scores)[: len(candidates)]
        scores += [0] * (len(candidates) - len(scores))
        # stable sort: ties keep the first-stage order
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [
            RetrievedChunk(chunk=candidates[i].chunk, score=float(scores[i]), source="rerank")
            for i in order[:k]
        ]


class CrossEncoderReranker:
    """Local cross-encoder (install the ``cross-encoder`` extra). No API cost, runs on CPU."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def rerank(self, query: str, candidates: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        return [
            RetrievedChunk(chunk=candidates[i].chunk, score=float(scores[i]), source="rerank")
            for i in order[:k]
        ]

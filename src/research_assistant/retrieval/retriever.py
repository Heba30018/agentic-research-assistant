"""Hybrid retrieval: BM25 + dense embeddings fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

from collections import defaultdict

from research_assistant.config import RetrievalMode
from research_assistant.index.embeddings import Embedder
from research_assistant.index.store import ChunkIndex
from research_assistant.models import RetrievedChunk
from research_assistant.observability import RETRIEVAL_LATENCY, observe, tracer
from research_assistant.retrieval.rerank import Reranker

RRF_K = 60  # standard constant from Cormack et al. (2009)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists of item ids. Robust because it ignores the incomparable raw scores."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            fused[item] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: -kv[1])


class Retriever:
    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        mode: RetrievalMode = "hybrid",
        reranker: Reranker | None = None,
        candidate_k: int = 20,
        top_k: int = 5,
    ):
        if embedder.name != index.embedding_model:
            raise ValueError(
                f"Index was built with {index.embedding_model!r} but query embedder is "
                f"{embedder.name!r}; rebuild the index or change RA_EMBEDDING_MODEL."
            )
        self.index = index
        self.embedder = embedder
        self.mode = mode
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.top_k = top_k

    def _first_stage(self, query: str, k: int, paper_id: str | None) -> list[RetrievedChunk]:
        chunks = self.index.chunks
        if self.mode == "bm25":
            hits, source = self.index.bm25_search(query, k, paper_id), "bm25"
        elif self.mode == "dense":
            qv = self.embedder.embed_query(query)
            hits, source = self.index.dense_search(qv, k, paper_id), "dense"
        else:
            qv = self.embedder.embed_query(query)
            dense = [i for i, _ in self.index.dense_search(qv, k, paper_id)]
            sparse = [i for i, _ in self.index.bm25_search(query, k, paper_id)]
            hits, source = reciprocal_rank_fusion([dense, sparse])[:k], "hybrid"
        return [RetrievedChunk(chunk=chunks[i], score=s, source=source) for i, s in hits]

    def retrieve(
        self, query: str, k: int | None = None, paper_id: str | None = None
    ) -> list[RetrievedChunk]:
        k = k or self.top_k
        rerank = self.reranker is not None
        with (
            tracer.start_as_current_span("retrieval") as span,
            observe(RETRIEVAL_LATENCY, mode=self.mode, rerank=str(rerank).lower()),
        ):
            span.set_attributes(
                {
                    "retrieval.mode": self.mode,
                    "retrieval.k": k,
                    "retrieval.rerank": rerank,
                    "retrieval.paper_id": paper_id or "",
                }
            )
            if not rerank:
                results = self._first_stage(query, k, paper_id)
            else:
                candidates = self._first_stage(query, max(k, self.candidate_k), paper_id)
                with tracer.start_as_current_span("rerank") as rspan:
                    rspan.set_attribute("rerank.candidates", len(candidates))
                    results = self.reranker.rerank(query, candidates, k)
            span.set_attribute("retrieval.results", len(results))
            return results

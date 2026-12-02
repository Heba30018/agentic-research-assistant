"""The research service: one place that the agent tools, MCP server and HTTP API all call."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from research_assistant.config import ChunkStrategy, RetrievalMode, Settings
from research_assistant.index.embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from research_assistant.index.store import ChunkIndex
from research_assistant.ingest.arxiv import load_catalog
from research_assistant.models import Paper, RetrievedChunk
from research_assistant.retrieval.rerank import LLMReranker, Reranker
from research_assistant.retrieval.retriever import Retriever


class ResearchService:
    def __init__(self, retriever: Retriever, catalog: dict[str, Paper]):
        self.retriever = retriever
        self.catalog = catalog

    def search(
        self, query: str, paper_id: str | None = None, k: int | None = None
    ) -> list[RetrievedChunk]:
        return self.retriever.retrieve(query, k=k, paper_id=paper_id or None)

    def list_papers(self) -> list[Paper]:
        ids = {c.paper_id for c in self.retriever.index.chunks}
        return [self.catalog.get(i) or Paper(arxiv_id=i, title=i) for i in sorted(ids)]

    def get_paper(self, paper_id: str) -> Paper | None:
        return self.catalog.get(paper_id)


def format_results(results: list[RetrievedChunk]) -> str:
    if not results:
        return "No relevant passages found."
    blocks = []
    for r in results:
        c = r.chunk
        header = f"{c.citation()} {c.paper_title}" + (f" — {c.section}" if c.section else "")
        blocks.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


# ---- factories ---------------------------------------------------------------------------------
def build_llm(model: str, settings: Settings, temperature: float = 0.0) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.api_key,
        base_url=settings.openai_base_url,
    )


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_model.startswith("hashing"):
        return HashingEmbedder()
    from openai import OpenAI

    client = OpenAI(api_key=settings.api_key, base_url=settings.openai_base_url)
    return OpenAIEmbedder(settings.embedding_model, client=client)


def build_service(
    settings: Settings,
    strategy: ChunkStrategy | None = None,
    mode: RetrievalMode | None = None,
    rerank: bool | None = None,
    reranker: Reranker | None = None,
    embedder: Embedder | None = None,
) -> ResearchService:
    index = ChunkIndex.load(settings.index_dir(strategy))
    rerank = settings.rerank if rerank is None else rerank
    if rerank and reranker is None:
        reranker = LLMReranker(build_llm(settings.chat_model, settings))
    retriever = Retriever(
        index,
        embedder or build_embedder(settings),
        mode=mode or settings.retrieval_mode,
        reranker=reranker if rerank else None,
        candidate_k=settings.candidate_k,
        top_k=settings.top_k,
    )
    return ResearchService(retriever, load_catalog(settings.papers_dir))

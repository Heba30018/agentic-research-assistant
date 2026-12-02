"""LangChain tools the agent can call. Each returns text for the model plus the raw retrieved
chunks as an artifact, so the evaluation can see exactly which context the answer was based on."""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from research_assistant.observability import tracer
from research_assistant.service import ResearchService, format_results


def build_tools(service: ResearchService) -> list[BaseTool]:
    @tool(response_format="content_and_artifact")
    def search_papers(query: str, paper_id: str | None = None) -> tuple[str, list[dict]]:
        """Search the indexed arXiv papers for passages relevant to `query`.

        Use specific, keyword-rich queries. Call several times with different queries for
        multi-part or comparative questions. Optionally restrict to one paper with `paper_id`
        (an arXiv id such as 1706.03762, as returned by list_papers).
        """
        with tracer.start_as_current_span("tool.search_papers") as span:
            span.set_attributes({"tool.query": query, "tool.paper_id": paper_id or ""})
            results = service.search(query, paper_id=paper_id)
        return format_results(results), [r.chunk.model_dump() for r in results]

    @tool(response_format="content_and_artifact")
    def list_papers() -> tuple[str, list[dict]]:
        """List the papers in the knowledge base with their arXiv ids and titles."""
        papers = service.list_papers()
        text = "\n".join(f"{p.arxiv_id}: {p.title}" for p in papers) or "No papers indexed."
        return text, []

    @tool(response_format="content_and_artifact")
    def get_paper_details(paper_id: str) -> tuple[str, list[dict]]:
        """Get title, authors, publication date and abstract of one paper by arXiv id."""
        p = service.get_paper(paper_id)
        if p is None:
            return f"Unknown paper id {paper_id!r}. Use list_papers to see valid ids.", []
        authors = ", ".join(p.authors[:8]) + (" et al." if len(p.authors) > 8 else "")
        return f"{p.title}\n{authors} ({p.published})\n\n{p.abstract}", []

    return [search_papers, list_papers, get_paper_details]

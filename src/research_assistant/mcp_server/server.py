"""MCP server exposing the paper knowledge base to any MCP client (Claude Desktop, Cursor, ...).

Run over stdio with ``ra mcp``. Example client config:

    {"mcpServers": {"arxiv-research": {"command": "ra", "args": ["mcp"],
                                       "cwd": "/path/to/agentic-research-assistant"}}}
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from research_assistant.service import ResearchService, format_results


def create_server(service: ResearchService) -> MCPServer:
    server = MCPServer(
        "arxiv-research",
        instructions="Search a curated collection of arXiv papers. Cite results as [arxiv_id, p.N].",
    )

    @server.tool()
    def search_papers(query: str, paper_id: str | None = None, k: int = 5) -> str:
        """Hybrid (BM25 + embedding) search over the indexed papers, reranked for relevance.
        Returns passages with [arxiv_id, p.N] citations. Optionally restrict to one paper."""
        return format_results(service.search(query, paper_id=paper_id, k=k))

    @server.tool()
    def list_papers() -> str:
        """List indexed papers as `arxiv_id: title` lines."""
        return "\n".join(f"{p.arxiv_id}: {p.title}" for p in service.list_papers())

    @server.tool()
    def get_paper_details(paper_id: str) -> str:
        """Title, authors, date and abstract for one paper."""
        p = service.get_paper(paper_id)
        if p is None:
            return f"Unknown paper id {paper_id!r}."
        return f"{p.title}\n{', '.join(p.authors)} ({p.published})\n\n{p.abstract}"

    return server


def main() -> None:
    from research_assistant.config import get_settings
    from research_assistant.service import build_service

    create_server(build_service(get_settings())).run("stdio")

import asyncio

from fastapi.testclient import TestClient

from research_assistant.agent import ResearchAgent
from research_assistant.api import app as api
from research_assistant.mcp_server.server import create_server

from .conftest import answer, tool_call


def _client(service, agent=None, settings=None):
    api.app.dependency_overrides[api.get_service] = lambda: service
    if agent:
        api.app.dependency_overrides[api.get_agent] = lambda: agent
    if settings:
        api.app.dependency_overrides[api.get_settings] = lambda: settings
    return TestClient(api.app)


def teardown_function():
    api.app.dependency_overrides.clear()


def test_health_and_papers(service):
    c = _client(service)
    assert c.get("/health").json()["status"] == "ok"
    ids = [p["arxiv_id"] for p in c.get("/papers").json()]
    assert ids == ["1706.03762", "2005.11401", "2106.09685"]


def test_search_endpoint_validates_and_returns_chunks(service):
    c = _client(service)
    assert c.post("/search", json={"query": "x", "k": 50}).status_code == 422
    hits = c.post("/search", json={"query": "LoRA rank decomposition", "k": 1}).json()
    assert hits[0]["chunk"]["paper_id"] == "2106.09685"


def test_ask_endpoint(service, scripted, settings):
    llm = scripted(
        [
            tool_call("search_papers", {"query": "RAG memory"}),
            answer("RAG uses a dense Wikipedia index [2005.11401, p.2]."),
        ]
    )
    c = _client(service, ResearchAgent(llm, service), settings)
    body = c.post("/ask", json={"question": "What memory does RAG use?"}).json()
    assert "Wikipedia" in body["answer"]
    assert body["tool_calls"][0].startswith("search_papers")
    assert {"paper_id", "page", "section"} <= body["citations"][0].keys()


def test_ask_endpoint_maps_llm_failure_to_502(service, scripted, settings):
    def boom(_):
        raise RuntimeError("rate limited")

    c = _client(service, ResearchAgent(scripted([boom]), service), settings)
    r = c.post("/ask", json={"question": "anything"})
    assert r.status_code == 502 and "rate limited" in r.json()["detail"]


def test_mcp_server_exposes_tools(service):
    server = create_server(service)

    async def run():
        names = {t.name for t in await server.list_tools()}
        result = await server.call_tool(
            "search_papers", {"query": "LoRA rank decomposition", "k": 1}
        )
        return names, result

    names, result = asyncio.run(run())
    assert names == {"search_papers", "list_papers", "get_paper_details"}
    assert "[2106.09685, p.4]" in str(result)

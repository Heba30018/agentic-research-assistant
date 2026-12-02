import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from research_assistant.agent import ResearchAgent
from research_assistant.api import app as api
from research_assistant.eval import gate
from research_assistant.observability import JsonFormatter

from .conftest import answer, tool_call

GATE_DIR = Path(__file__).resolve().parents[1] / "eval_gate"


def teardown_function():
    api.app.dependency_overrides.clear()


def _metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_ready_reports_503_without_index_and_200_with(service):
    def broken():
        raise FileNotFoundError("No index")

    api.app.dependency_overrides[api.get_service] = broken
    r = TestClient(api.app).get("/ready")
    assert r.status_code == 503 and "No index" in r.json()["reason"]

    api.app.dependency_overrides[api.get_service] = lambda: service
    r = TestClient(api.app).get("/ready")
    assert r.status_code == 200 and r.json()["chunks"] == 4


def test_request_id_and_http_metrics(service):
    api.app.dependency_overrides[api.get_service] = lambda: service
    c = TestClient(api.app)
    before = _metric("ra_http_requests_total", method="POST", route="/search", status="200")
    r = c.post("/search", json={"query": "LoRA"}, headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    after = _metric("ra_http_requests_total", method="POST", route="/search", status="200")
    assert after == before + 1
    assert "ra_http_request_duration_seconds_bucket" in c.get("/metrics").text


def test_ask_records_llm_and_agent_metrics(service, scripted, settings):
    llm = scripted([tool_call("search_papers", {"query": "x"}), answer("y [2106.09685, p.4]")])
    agent = ResearchAgent(llm, service)
    agent.model_name = "gpt-4o-mini"
    api.app.dependency_overrides.update(
        {
            api.get_service: lambda: service,
            api.get_agent: lambda: agent,
            api.get_settings: lambda: settings,
        }
    )
    tokens = _metric("ra_llm_tokens_total", model="gpt-4o-mini", kind="input")
    retrievals = _metric("ra_retrieval_duration_seconds_count", mode="hybrid", rerank="false")
    body = TestClient(api.app).post("/ask", json={"question": "question?"}).json()
    assert body["cost_usd"] > 0
    assert _metric("ra_llm_tokens_total", model="gpt-4o-mini", kind="input") == tokens + 400
    assert _metric("ra_retrieval_duration_seconds_count", mode="hybrid", rerank="false") == (
        retrievals + 1
    )


def test_json_log_lines_carry_extra_fields():
    rec = logging.makeLogRecord(
        {"name": "x", "levelname": "INFO", "msg": "request", "status": 200, "route": "/ask"}
    )
    line = json.loads(JsonFormatter().format(rec))
    assert line["msg"] == "request" and line["status"] == 200 and line["route"] == "/ask"


def test_bundled_gate_meets_committed_baseline():
    current = gate.evaluate(GATE_DIR)
    baseline = gate.load_baseline(GATE_DIR / "baseline.json")
    assert current["n_questions"] == 24
    assert gate.compare(current, baseline, tolerance=0.0) == []


def test_gate_detects_regression():
    baseline = {"modes": {"hybrid": {"recall@1": 0.9, "recall@5": 0.95, "mrr": 0.9}}}
    current = {"modes": {"hybrid": {"recall@1": 0.9, "recall@5": 0.80, "mrr": 0.9}}}
    [failure] = gate.compare(current, baseline, tolerance=0.02)
    assert "hybrid recall@5" in failure

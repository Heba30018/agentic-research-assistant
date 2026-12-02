from langchain_core.messages import HumanMessage

from research_assistant.agent import ResearchAgent
from research_assistant.agent.graph import FORCE_ANSWER

from .conftest import answer, tool_call


def test_agent_searches_then_answers_with_trace(service, scripted):
    llm = scripted(
        [
            tool_call("search_papers", {"query": "LoRA trainable parameters"}),
            answer("LoRA cuts trainable parameters by 10,000x [2106.09685, p.4]."),
        ]
    )
    r = ResearchAgent(llm, service).ask("How much does LoRA reduce trainable parameters?")

    assert "10,000x" in r.answer
    assert [t.name for t in r.tool_calls] == ["search_papers"]
    assert any(c.paper_id == "2106.09685" for c in r.contexts)  # tool artifact captured
    assert (r.input_tokens, r.output_tokens) == (400, 60)
    assert r.steps == 2


def test_tool_output_reaches_the_model(service, scripted):
    seen = {}

    def final(messages):
        seen["tool"] = messages[-1].content
        return answer("done")

    llm = scripted([tool_call("search_papers", {"query": "BLEU WMT 2014"}), final])
    ResearchAgent(llm, service).ask("q")
    assert "[1706.03762, p.8]" in seen["tool"]


def test_step_limit_forces_an_answer(service, scripted):
    def forced(messages):
        assert isinstance(messages[-1], HumanMessage) and messages[-1].content == FORCE_ANSWER
        return answer("best effort")

    llm = scripted(
        [
            tool_call("list_papers", {}, "a"),
            tool_call("search_papers", {"query": "x"}, "b"),
            forced,
        ]
    )
    r = ResearchAgent(llm, service, max_steps=2).ask("q")
    assert r.answer == "best effort"
    assert len(r.tool_calls) == 2


def test_unknown_paper_is_reported_not_raised(service, scripted):
    llm = scripted([tool_call("get_paper_details", {"paper_id": "9999.99999"}), answer("ok")])
    r = ResearchAgent(llm, service).ask("q")
    assert r.answer == "ok"


def test_cost(service, scripted):
    llm = scripted([answer("x")])
    r = ResearchAgent(llm, service).ask("q")
    r.model = "gpt-4o-mini"
    assert abs(r.cost_usd({"gpt-4o-mini": (0.15, 0.60)}) - (300 * 0.15 + 50 * 0.60) / 1e6) < 1e-12
    assert r.cost_usd({}) is None

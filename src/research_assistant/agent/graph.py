"""A tool-calling research agent built as an explicit LangGraph state machine.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END

The loop is capped (``max_steps``); when the cap is hit the agent is forced to answer from
what it has gathered instead of erroring out.
"""

from __future__ import annotations

import time
from typing import Annotated, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from research_assistant.agent.tools import build_tools
from research_assistant.models import Chunk
from research_assistant.observability import tracer
from research_assistant.service import ResearchService

SYSTEM_PROMPT = """You are a research assistant answering questions about a collection of arXiv \
papers. Use the tools to find evidence before answering.

Rules:
- Base every factual statement on passages returned by search_papers. Do not use outside knowledge \
for facts about the papers.
- Cite each claim with the citation shown in the passage header, e.g. [1706.03762, p.5].
- For comparisons or multi-part questions, search for each part separately.
- If the passages do not contain the answer, say so plainly instead of guessing.
- Be concise: answer first, then supporting detail."""

FORCE_ANSWER = (
    "Step limit reached. Answer now using only the passages already retrieved, with citations. "
    "If they are insufficient, say what is missing."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]


class AgentResult(BaseModel):
    question: str
    answer: str
    contexts: list[Chunk] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    step_limit_reached: bool = False

    def cost_usd(self, prices: dict[str, tuple[float, float]]) -> float | None:
        if self.model not in prices:
            return None
        pin, pout = prices[self.model]
        return (self.input_tokens * pin + self.output_tokens * pout) / 1_000_000


class ResearchAgent:
    def __init__(self, llm: BaseChatModel, service: ResearchService, max_steps: int = 6):
        self.llm = llm
        self.tools = build_tools(service)
        self.max_steps = max_steps
        self.model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "") or ""
        self.graph = self._build()

    def _build(self):
        llm_with_tools = self.llm.bind_tools(self.tools)

        def agent(state: AgentState) -> dict:
            messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
            forced = state["steps"] >= self.max_steps
            with tracer.start_as_current_span("agent.llm_call") as span:
                span.set_attributes(
                    {
                        "agent.step": state["steps"] + 1,
                        "llm.model": self.model_name,
                        "agent.forced_answer": forced,
                    }
                )
                if forced:
                    response = self.llm.invoke([*messages, HumanMessage(FORCE_ANSWER)])
                else:
                    response = llm_with_tools.invoke(messages)
                usage = getattr(response, "usage_metadata", None) or {}
                span.set_attributes(
                    {
                        "llm.input_tokens": usage.get("input_tokens", 0),
                        "llm.output_tokens": usage.get("output_tokens", 0),
                        "agent.tool_calls": len(getattr(response, "tool_calls", [])),
                    }
                )
            return {"messages": [response], "steps": state["steps"] + 1}

        def route(state: AgentState) -> str:
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        g = StateGraph(AgentState)
        g.add_node("agent", agent)
        g.add_node("tools", ToolNode(self.tools))
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        return g.compile()

    def ask(self, question: str) -> AgentResult:
        start = time.perf_counter()
        with tracer.start_as_current_span("agent.ask") as span:
            span.set_attributes({"llm.model": self.model_name, "agent.max_steps": self.max_steps})
            state = self.graph.invoke(
                {"messages": [HumanMessage(question)], "steps": 0},
                {"recursion_limit": 2 * self.max_steps + 5},
            )
            span.set_attribute("agent.steps", state["steps"])
        latency = time.perf_counter() - start

        contexts: dict[str, Chunk] = {}
        calls: list[ToolCallRecord] = []
        tin = tout = 0
        for m in state["messages"]:
            if isinstance(m, AIMessage):
                calls += [ToolCallRecord(name=tc["name"], args=tc["args"]) for tc in m.tool_calls]
                usage = m.usage_metadata or {}
                tin += usage.get("input_tokens", 0)
                tout += usage.get("output_tokens", 0)
            elif isinstance(m, ToolMessage) and m.artifact:
                for raw in m.artifact:
                    contexts.setdefault(raw["id"], Chunk(**raw))

        final = state["messages"][-1]
        answer = final.content if isinstance(final.content, str) else str(final.content)
        return AgentResult(
            question=question,
            answer=answer,
            contexts=list(contexts.values()),
            tool_calls=calls,
            steps=state["steps"],
            input_tokens=tin,
            output_tokens=tout,
            latency_s=latency,
            model=self.model_name,
            step_limit_reached=state["steps"] > self.max_steps,
        )

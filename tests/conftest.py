"""Shared fixtures: a tiny synthetic corpus, an offline embedder and a scripted chat model."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from research_assistant.config import Settings
from research_assistant.index.embeddings import HashingEmbedder
from research_assistant.index.store import ChunkIndex
from research_assistant.models import Chunk, Paper
from research_assistant.retrieval.retriever import Retriever
from research_assistant.service import ResearchService

CORPUS = [
    Chunk(
        id="p1::0",
        paper_id="1706.03762",
        paper_title="Attention Is All You Need",
        section="3 Model Architecture",
        page=3,
        text="The Transformer uses multi-head self-attention with 8 parallel attention heads "
        "and dispenses with recurrence and convolutions entirely.",
    ),
    Chunk(
        id="p1::1",
        paper_id="1706.03762",
        paper_title="Attention Is All You Need",
        section="6 Results",
        page=8,
        text="On the WMT 2014 English-to-German translation task the big transformer model "
        "achieves a BLEU score of 28.4, improving over the best previous results.",
    ),
    Chunk(
        id="p2::0",
        paper_id="2005.11401",
        paper_title="Retrieval-Augmented Generation",
        section="2 Methods",
        page=2,
        text="RAG combines a pre-trained parametric memory, a seq2seq model, with a "
        "non-parametric memory: a dense vector index of Wikipedia accessed with DPR.",
    ),
    Chunk(
        id="p3::0",
        paper_id="2106.09685",
        paper_title="LoRA",
        section="4 Our Method",
        page=4,
        text="LoRA freezes the pretrained weights and injects trainable rank decomposition "
        "matrices into each layer, reducing trainable parameters by 10,000 times.",
    ),
]

CATALOG = {
    "1706.03762": Paper(
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Vaswani"],
        abstract="Transformer.",
        published="2017-06-12",
    ),
    "2005.11401": Paper(arxiv_id="2005.11401", title="Retrieval-Augmented Generation"),
    "2106.09685": Paper(arxiv_id="2106.09685", title="LoRA"),
}


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def index(embedder) -> ChunkIndex:
    return ChunkIndex.build(CORPUS, embedder)


@pytest.fixture
def service(index, embedder) -> ResearchService:
    return ResearchService(Retriever(index, embedder, mode="hybrid", top_k=2), CATALOG)


@pytest.fixture
def data_dir(tmp_path: Path, index: ChunkIndex) -> Path:
    """A data dir laid out exactly like a real run (catalog + saved 'section' index)."""
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "catalog.json").write_text(
        json.dumps({k: v.model_dump() for k, v in CATALOG.items()})
    )
    index.save(tmp_path / "index" / "section")
    return tmp_path


@pytest.fixture
def settings(data_dir: Path) -> Settings:
    return Settings(
        data_dir=data_dir,
        embedding_model="hashing-512",
        rerank=False,
        openai_api_key="test",
        _env_file=None,
    )


class ScriptedChatModel(BaseChatModel):
    """Plays back a list of responses. Each item is an AIMessage, or a callable that receives the
    prompt messages and returns one. Structured-output calls return ``structured`` objects."""

    responses: list[Any] = []
    structured: list[Any] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kw
    ) -> ChatResult:
        item = self.responses[self.calls]
        self.calls += 1
        msg = item(messages) if callable(item) else item
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema: type[BaseModel], **kwargs):
        outer = self

        class _Runnable:
            def invoke(self, _messages):
                item = outer.structured.pop(0)
                return item if isinstance(item, BaseModel) else schema(**item)

        return _Runnable()


@pytest.fixture
def scripted() -> Callable[..., ScriptedChatModel]:
    def make(responses=None, structured=None) -> ScriptedChatModel:
        return ScriptedChatModel(responses=list(responses or []), structured=list(structured or []))

    return make


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


def answer(text: str) -> AIMessage:
    return AIMessage(
        content=text, usage_metadata={"input_tokens": 300, "output_tokens": 50, "total_tokens": 350}
    )


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Iterator[Path]:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    path = tmp_path / "2401.00001.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    pages = [
        [
            "A Study of Things",
            "",
            "Abstract",
            "We study things carefully.",
            "",
            "1 Introduction",
            "Things matter a great deal in modern sys-",
            "tems and pipelines.",
        ],
        [
            "2 Method",
            "We propose a method that ranks things by usefulness.",
            "",
            "It is fast and simple.",
            "",
            "References",
            "[1] Someone. A paper. 2020.",
        ],
    ]
    for lines in pages:
        y = 800
        for line in lines:
            c.drawString(72, y, line)
            y -= 16
        c.showPage()
    c.save()
    yield path

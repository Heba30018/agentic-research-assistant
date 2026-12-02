"""Evaluation metrics: retrieval (recall@k, MRR), LLM-as-a-judge, and agent trajectory stats."""

from __future__ import annotations

import re
from collections import Counter
from statistics import mean, quantiles

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from research_assistant.index.embeddings import tokenize
from research_assistant.models import Chunk

CITATION = re.compile(r"\[\s*[\w./-]+\s*,\s*p\.\s*\d+\s*\]")


# ---- retrieval ---------------------------------------------------------------------------------
def evidence_coverage(chunk_text: str, evidence: str) -> float:
    """Fraction of the evidence's tokens (with multiplicity) that appear in the chunk."""
    ev = Counter(tokenize(evidence))
    if not ev:
        return 0.0
    ch = Counter(tokenize(chunk_text))
    return sum(min(n, ch[t]) for t, n in ev.items()) / sum(ev.values())


def is_hit(chunk: Chunk, paper_id: str, evidence: str, threshold: float = 0.8) -> bool:
    return chunk.paper_id == paper_id and evidence_coverage(chunk.text, evidence) >= threshold


def first_hit_rank(retrieved: list[Chunk], paper_id: str, evidence: str) -> int | None:
    for rank, c in enumerate(retrieved, start=1):
        if is_hit(c, paper_id, evidence):
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    return mean(1.0 if r is not None and r <= k else 0.0 for r in ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return mean(1.0 / r if r else 0.0 for r in ranks) if ranks else 0.0


def percentile(values: list[float], p: int) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[p - 1]


# ---- LLM-as-a-judge ------------------------------------------------------------------------------
class JudgeScores(BaseModel):
    correctness: int = Field(
        ge=1,
        le=5,
        description="Agreement with the reference answer. "
        "5 = fully correct and complete, 3 = partially correct, 1 = wrong.",
    )
    faithfulness: int = Field(
        ge=1,
        le=5,
        description="Are the answer's claims supported by the "
        "retrieved context? 5 = every claim supported, 1 = mostly unsupported.",
    )
    reasoning: str = Field(description="One or two sentences justifying the scores.")


_JUDGE_SYSTEM = """You are a strict evaluator of answers produced by a research assistant.
Score CORRECTNESS against the reference answer (paraphrases are fine; missing key facts or \
wrong numbers lower the score). Score FAITHFULNESS only against the retrieved context: claims \
not supported by the context lower the score even if they happen to be true. An answer that \
honestly says the information was not found gets correctness 1 and faithfulness 5."""


class Judge:
    def __init__(self, llm: BaseChatModel, max_context_chars: int = 6000):
        self.scorer = llm.with_structured_output(JudgeScores, method="function_calling")
        self.max_context_chars = max_context_chars

    def score(
        self, question: str, reference: str, answer: str, contexts: list[Chunk]
    ) -> JudgeScores:
        ctx = "\n\n".join(f"{c.citation()} {c.text}" for c in contexts)[: self.max_context_chars]
        prompt = (
            f"Question:\n{question}\n\nReference answer:\n{reference}\n\n"
            f"Retrieved context:\n{ctx or '(none)'}\n\nAnswer to evaluate:\n{answer}"
        )
        return self.scorer.invoke([SystemMessage(_JUDGE_SYSTEM), HumanMessage(prompt)])


def has_citation(answer: str) -> bool:
    return bool(CITATION.search(answer))

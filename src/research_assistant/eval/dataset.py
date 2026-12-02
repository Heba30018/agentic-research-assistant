"""Build a synthetic evaluation set from the indexed papers.

For a stratified sample of chunks, a strong model writes a question that the chunk answers,
a reference answer, and copies one *verbatim* evidence sentence. Items whose evidence is not
actually found in the chunk are discarded. Because the gold label is the evidence text (not a
chunk id), the same dataset can score indexes built with different chunking strategies.

Synthetic questions are a starting point: review a sample by hand before trusting the numbers.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from research_assistant.eval.metrics import evidence_coverage
from research_assistant.models import Chunk


class EvalItem(BaseModel):
    id: str
    question: str
    reference_answer: str
    evidence: str
    paper_id: str
    source_chunk_id: str


class _Generated(BaseModel):
    usable: bool = Field(
        description="False if the passage is boilerplate, a table fragment, "
        "references, or otherwise unsuitable for a question."
    )
    question: str = Field(default="", description="A specific question a researcher might ask.")
    answer: str = Field(default="", description="A concise, correct answer (1-3 sentences).")
    evidence: str = Field(
        default="",
        description="One sentence copied VERBATIM from the passage that supports the answer.",
    )


_SYSTEM = """You write evaluation questions for a retrieval system over research papers.
Given a passage from a paper, write ONE question that the passage answers.
- The question must make sense on its own: name the method/model/paper topic instead of saying \
"the paper", "this passage" or "the authors".
- Prefer questions about methods, results, numbers, design choices and limitations.
- Do not copy long phrases from the passage into the question.
- Copy the evidence sentence exactly as it appears in the passage."""


def sample_chunks(chunks: list[Chunk], n: int, seed: int = 13, min_chars: int = 400) -> list[Chunk]:
    """Round-robin across papers so no single long paper dominates the set."""
    rng = random.Random(seed)
    by_paper: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if len(c.text) >= min_chars and c.section.lower() != "front matter":
            by_paper[c.paper_id].append(c)
    for lst in by_paper.values():
        rng.shuffle(lst)
    papers = sorted(by_paper)
    rng.shuffle(papers)
    out: list[Chunk] = []
    while len(out) < n and any(by_paper.values()):
        for p in papers:
            if by_paper[p] and len(out) < n:
                out.append(by_paper[p].pop())
    return out


def generate(
    llm: BaseChatModel, chunks: list[Chunk], target: int, seed: int = 13
) -> list[EvalItem]:
    gen = llm.with_structured_output(_Generated, method="function_calling")
    items: list[EvalItem] = []
    # oversample: some passages are unusable or fail the evidence check
    for chunk in sample_chunks(chunks, int(target * 1.5) + 5, seed):
        if len(items) >= target:
            break
        g: _Generated = gen.invoke(
            [SystemMessage(_SYSTEM), HumanMessage(f"Paper: {chunk.paper_title}\n\n{chunk.text}")]
        )
        if not (g.usable and g.question and g.evidence):
            continue
        if evidence_coverage(chunk.text, g.evidence) < 0.9:  # evidence must really be there
            continue
        items.append(
            EvalItem(
                id=f"q{len(items):03d}",
                question=g.question.strip(),
                reference_answer=g.answer.strip(),
                evidence=g.evidence.strip(),
                paper_id=chunk.paper_id,
                source_chunk_id=chunk.id,
            )
        )
    return items


def save(items: list[EvalItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(i.model_dump_json() for i in items) + "\n")


def load(path: Path) -> list[EvalItem]:
    return [EvalItem(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]

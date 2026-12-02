"""Three chunking strategies, so their effect on retrieval can be measured.

* ``fixed``     sliding character window over the whole document (baseline)
* ``recursive`` packs whole paragraphs (splitting long ones at sentences) up to the size limit
* ``section``   like ``recursive`` but never crosses a section boundary, and prefixes the
                section title so the chunk carries its own context
"""

from __future__ import annotations

import re

from research_assistant.config import ChunkStrategy
from research_assistant.ingest.parse import Paragraph
from research_assistant.models import Chunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _split_long(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    parts, cur = [], ""
    for sent in _SENTENCE.split(text):
        if cur and len(cur) + len(sent) + 1 > size:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
        while len(cur) > size:  # a single sentence longer than the limit
            parts.append(cur[:size])
            cur = cur[size:]
    if cur:
        parts.append(cur)
    return parts


def _fixed(paras: list[Paragraph], size: int, overlap: int) -> list[tuple[int, str, str]]:
    text, starts = "", []
    for p in paras:
        starts.append((len(text), p.page))
        text += p.text + "\n"
    step = max(1, size - overlap)
    out = []
    for begin in range(0, max(len(text) - overlap, 1), step):
        page = next((pg for off, pg in reversed(starts) if off <= begin), paras[0].page)
        piece = text[begin : begin + size].strip()
        if piece:
            out.append((page, "", piece))
    return out


def _packed(
    paras: list[Paragraph], size: int, overlap: int, by_section: bool
) -> list[tuple[int, str, str]]:
    units = [(p.page, p.section, t) for p in paras for t in _split_long(p.text, size)]
    out: list[tuple[int, str, str]] = []
    cur: list[tuple[int, str, str]] = []

    def emit() -> None:
        if cur:
            out.append((cur[0][0], cur[0][1], " ".join(u[2] for u in cur)))

    for unit in units:
        length = sum(len(u[2]) + 1 for u in cur)
        new_section = by_section and cur and unit[1] != cur[0][1]
        if cur and (length + len(unit[2]) > size or new_section):
            emit()
            # carry trailing units as overlap, unless we just crossed a section boundary
            carry: list[tuple[int, str, str]] = []
            if not new_section:
                for u in reversed(cur):
                    if sum(len(c[2]) for c in carry) + len(u[2]) > overlap:
                        break
                    carry.insert(0, u)
            cur = carry
        cur.append(unit)
    emit()
    return out


def chunk_paragraphs(
    paras: list[Paragraph],
    paper_id: str,
    paper_title: str = "",
    strategy: ChunkStrategy = "section",
    size: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    if not paras:
        return []
    if strategy == "fixed":
        raw = _fixed(paras, size, overlap)
    elif strategy in ("recursive", "section"):
        raw = _packed(paras, size, overlap, by_section=strategy == "section")
    else:
        raise ValueError(f"unknown chunk strategy: {strategy}")

    chunks = []
    for i, (page, section, text) in enumerate(raw):
        if strategy == "section" and section:
            text = f"[{paper_title} | {section}] {text}" if paper_title else f"[{section}] {text}"
        chunks.append(
            Chunk(
                id=f"{paper_id}::{strategy}::{i:04d}",
                paper_id=paper_id,
                paper_title=paper_title,
                section=section,
                page=page,
                text=text,
            )
        )
    return chunks

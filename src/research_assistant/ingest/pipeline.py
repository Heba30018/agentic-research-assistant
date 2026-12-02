"""PDFs on disk -> paragraphs -> chunks -> embedded, persisted index."""

from __future__ import annotations

import logging
from pathlib import Path

from research_assistant.config import ChunkStrategy, Settings
from research_assistant.index.embeddings import Embedder
from research_assistant.index.store import ChunkIndex
from research_assistant.ingest.arxiv import load_catalog
from research_assistant.ingest.chunking import chunk_paragraphs
from research_assistant.ingest.parse import extract_pages, to_paragraphs
from research_assistant.models import Chunk

log = logging.getLogger(__name__)


def chunk_pdf(
    path: Path, paper_id: str, title: str, strategy: ChunkStrategy, size: int, overlap: int
) -> list[Chunk]:
    paras = to_paragraphs(extract_pages(path, paper_id))
    return chunk_paragraphs(paras, paper_id, title, strategy, size, overlap)


def build_index(settings: Settings, strategy: ChunkStrategy, embedder: Embedder) -> ChunkIndex:
    catalog = load_catalog(settings.papers_dir)
    pdfs = sorted(settings.papers_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs in {settings.papers_dir}. Run `ra fetch` first.")

    chunks: list[Chunk] = []
    for pdf in pdfs:
        paper_id = pdf.stem.replace("_", "/")
        title = catalog[paper_id].title if paper_id in catalog else paper_id
        try:
            new = chunk_pdf(
                pdf, paper_id, title, strategy, settings.chunk_size, settings.chunk_overlap
            )
        except Exception as exc:  # a broken PDF should not stop the whole run
            log.warning("Skipping %s: %s", pdf.name, exc)
            continue
        chunks.extend(new)
        log.info("%s: %d chunks", paper_id, len(new))

    index = ChunkIndex.build(chunks, embedder)
    index.save(settings.index_dir(strategy))
    return index

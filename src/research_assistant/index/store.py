"""A small persistent index: chunk metadata (JSONL) + normalized embedding matrix (NumPy) + BM25.

Kept dependency-light on purpose: for a few thousand chunks an exact NumPy dot product is fast
(milliseconds) and makes retrieval behaviour fully transparent. Swapping in a vector database
(Qdrant, pgvector, ...) only requires reimplementing ``dense_search``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from research_assistant.index.embeddings import Embedder, tokenize
from research_assistant.models import Chunk


class ChunkIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedding_model: str):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32)
        self.embedding_model = embedding_model
        self._by_id = {c.id: i for i, c in enumerate(chunks)}
        self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks]) if chunks else None

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> ChunkIndex:
        return cls(chunks, embedder.embed_documents([c.text for c in chunks]), embedder.name)

    def __len__(self) -> int:
        return len(self.chunks)

    def get(self, chunk_id: str) -> Chunk | None:
        i = self._by_id.get(chunk_id)
        return None if i is None else self.chunks[i]

    def _mask(self, paper_id: str | None) -> np.ndarray | None:
        if paper_id is None:
            return None
        return np.array([c.paper_id == paper_id for c in self.chunks])

    def dense_search(
        self, query_vec: np.ndarray, k: int, paper_id: str | None = None
    ) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        scores = self.embeddings @ query_vec
        return self._top(scores, k, self._mask(paper_id))

    def bm25_search(
        self, query: str, k: int, paper_id: str | None = None
    ) -> list[tuple[int, float]]:
        if self._bm25 is None:
            return []
        scores = np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
        hits = self._top(scores, k, self._mask(paper_id))
        return [(i, s) for i, s in hits if s > 0]

    @staticmethod
    def _top(scores: np.ndarray, k: int, mask: np.ndarray | None) -> list[tuple[int, float]]:
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx if np.isfinite(scores[i])]

    # ---- persistence -------------------------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "chunks.jsonl").open("w") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "meta.json").write_text(
            json.dumps({"embedding_model": self.embedding_model, "n_chunks": len(self.chunks)})
        )

    @classmethod
    def load(cls, directory: Path) -> ChunkIndex:
        if not (directory / "chunks.jsonl").exists():
            raise FileNotFoundError(f"No index at {directory}. Run `ra index` first.")
        chunks = [Chunk.model_validate_json(line) for line in (directory / "chunks.jsonl").open()]
        meta = json.loads((directory / "meta.json").read_text())
        return cls(chunks, np.load(directory / "embeddings.npy"), meta["embedding_model"])

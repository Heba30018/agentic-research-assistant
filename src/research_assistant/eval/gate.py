"""Retrieval regression gate for CI.

Runs a fixed, bundled question set against a small bundled corpus with the deterministic
hashing embedder, so it needs no network or API key and gives identical numbers on every run.
The build fails if any retrieval mode drops more than ``tolerance`` below the committed baseline.
"""

from __future__ import annotations

import json
from pathlib import Path

from research_assistant.eval.dataset import load as load_questions
from research_assistant.eval.metrics import first_hit_rank, mrr, recall_at_k
from research_assistant.index.embeddings import HashingEmbedder
from research_assistant.index.store import ChunkIndex
from research_assistant.models import Chunk
from research_assistant.retrieval.retriever import Retriever

METRICS = ("recall@1", "recall@5", "mrr")


def load_corpus(path: Path) -> list[Chunk]:
    return [Chunk.model_validate_json(line) for line in path.read_text().splitlines() if line]


def evaluate(gate_dir: Path, modes: tuple[str, ...] = ("bm25", "dense", "hybrid")) -> dict:
    embedder = HashingEmbedder()
    index = ChunkIndex.build(load_corpus(gate_dir / "corpus.jsonl"), embedder)
    items = load_questions(gate_dir / "questions.jsonl")
    results = {}
    for mode in modes:
        retriever = Retriever(index, embedder, mode=mode, top_k=5)
        ranks = [
            first_hit_rank(
                [h.chunk for h in retriever.retrieve(it.question)], it.paper_id, it.evidence
            )
            for it in items
        ]
        results[mode] = {
            "recall@1": round(recall_at_k(ranks, 1), 4),
            "recall@5": round(recall_at_k(ranks, 5), 4),
            "mrr": round(mrr(ranks), 4),
        }
    return {"n_questions": len(items), "modes": results}


def compare(current: dict, baseline: dict, tolerance: float) -> list[str]:
    failures = []
    for mode, base in baseline["modes"].items():
        cur = current["modes"].get(mode)
        if cur is None:
            failures.append(f"{mode}: missing from current results")
            continue
        for m in METRICS:
            if cur[m] < base[m] - tolerance:
                failures.append(f"{mode} {m}: {cur[m]:.3f} < baseline {base[m]:.3f} - {tolerance}")
    return failures


def report(current: dict, baseline: dict | None) -> str:
    lines = [
        f"### Retrieval gate ({current['n_questions']} questions)",
        "",
        "| Mode | Recall@1 | Recall@5 | MRR | Baseline R@5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, r in current["modes"].items():
        base = baseline["modes"].get(mode, {}) if baseline else {}
        b5 = f"{base['recall@5']:.1%}" if "recall@5" in base else "-"
        lines.append(
            f"| {mode} | {r['recall@1']:.1%} | {r['recall@5']:.1%} | {r['mrr']:.3f} | {b5} |"
        )
    return "\n".join(lines) + "\n"


def load_baseline(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None

"""Experiment runners. Each writes a JSON file with per-question rows and a Markdown summary."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from research_assistant.agent import ResearchAgent
from research_assistant.config import ChunkStrategy, RetrievalMode, Settings
from research_assistant.eval.dataset import EvalItem
from research_assistant.eval.metrics import (
    Judge,
    first_hit_rank,
    has_citation,
    mrr,
    percentile,
    recall_at_k,
)
from research_assistant.index.embeddings import Embedder
from research_assistant.retrieval.rerank import Reranker
from research_assistant.service import ResearchService, build_service


# ---- retrieval experiment ----------------------------------------------------------------------
@dataclass
class RetrievalRow:
    strategy: str
    mode: str
    rerank: bool
    recall_at_1: float
    recall_at_5: float
    mrr: float
    latency_p50_ms: float
    n: int

    @property
    def label(self) -> str:
        return f"{self.mode}{' + rerank' if self.rerank else ''}"


def eval_retrieval(
    service: ResearchService, items: list[EvalItem], k: int = 5
) -> tuple[list, list]:
    ranks, latencies = [], []
    for it in items:
        t = time.perf_counter()
        hits = service.search(it.question, k=k)
        latencies.append((time.perf_counter() - t) * 1000)
        ranks.append(first_hit_rank([h.chunk for h in hits], it.paper_id, it.evidence))
    return ranks, latencies


def run_retrieval_experiment(
    settings: Settings,
    items: list[EvalItem],
    strategies: list[ChunkStrategy],
    modes: list[RetrievalMode],
    rerank_options: list[bool],
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> list[RetrievalRow]:
    rows = []
    for strategy in strategies:
        if not settings.index_dir(strategy).exists():
            print(f"skip strategy {strategy!r}: no index (run `ra index --strategy {strategy}`)")
            continue
        for mode in modes:
            for rerank in rerank_options:
                svc = build_service(settings, strategy, mode, rerank, reranker, embedder)
                ranks, lat = eval_retrieval(svc, items)
                row = RetrievalRow(
                    strategy,
                    mode,
                    rerank,
                    recall_at_1=recall_at_k(ranks, 1),
                    recall_at_5=recall_at_k(ranks, 5),
                    mrr=mrr(ranks),
                    latency_p50_ms=percentile(lat, 50),
                    n=len(items),
                )
                print(
                    f"{strategy:>9} | {row.label:<16} R@5={row.recall_at_5:.3f} MRR={row.mrr:.3f}"
                )
                rows.append(row)
    return rows


def retrieval_report(rows: list[RetrievalRow]) -> str:
    lines = [
        "| Chunking | Retrieval | Recall@1 | Recall@5 | MRR | p50 latency (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    best = max(rows, key=lambda r: (r.recall_at_5, r.mrr)) if rows else None
    for r in rows:
        mark = " **(best)**" if r is best else ""
        lines.append(
            f"| {r.strategy} | {r.label}{mark} | {r.recall_at_1:.1%} | {r.recall_at_5:.1%} "
            f"| {r.mrr:.3f} | {r.latency_p50_ms:.0f} |"
        )
    n = rows[0].n if rows else 0
    return f"## Retrieval ({n} questions)\n\n" + "\n".join(lines) + "\n"


# ---- end-to-end agent experiment ----------------------------------------------------------------
@dataclass
class AgentRow:
    model: str
    correctness: float  # mean 1-5
    correct_rate: float  # share with correctness >= 4
    faithfulness: float  # mean 1-5
    citation_rate: float
    avg_tool_calls: float
    latency_p50_s: float
    latency_p95_s: float
    cost_per_query_usd: float | None
    n: int


def run_agent_experiment(
    settings: Settings,
    items: list[EvalItem],
    agents: dict[str, ResearchAgent],
    judge: Judge,
    out_dir: Path,
) -> list[AgentRow]:
    rows = []
    for name, agent in agents.items():
        records = []
        for i, it in enumerate(items, 1):
            try:
                r = agent.ask(it.question)
            except Exception as exc:  # keep going; count as a failed answer
                print(f"[{name}] {it.id} failed: {exc}")
                records.append(
                    {
                        "id": it.id,
                        "error": str(exc),
                        "correctness": 1,
                        "faithfulness": 1,
                        "cited": False,
                        "tool_calls": 0,
                        "latency_s": 0.0,
                        "cost": None,
                    }
                )
                continue
            s = judge.score(it.question, it.reference_answer, r.answer, r.contexts)
            records.append(
                {
                    "id": it.id,
                    "question": it.question,
                    "answer": r.answer,
                    "correctness": s.correctness,
                    "faithfulness": s.faithfulness,
                    "judge_reasoning": s.reasoning,
                    "cited": has_citation(r.answer),
                    "tool_calls": len(r.tool_calls),
                    "tools": [t.name for t in r.tool_calls],
                    "latency_s": r.latency_s,
                    "cost": r.cost_usd(settings.prices),
                }
            )
            print(f"[{name}] {i}/{len(items)} correctness={s.correctness} faith={s.faithfulness}")

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"agent_{name}.json").write_text(json.dumps(records, indent=2))
        lat = [r["latency_s"] for r in records if "error" not in r]
        costs = [r["cost"] for r in records if r.get("cost") is not None]
        rows.append(
            AgentRow(
                model=name,
                correctness=mean(r["correctness"] for r in records),
                correct_rate=mean(1.0 if r["correctness"] >= 4 else 0.0 for r in records),
                faithfulness=mean(r["faithfulness"] for r in records),
                citation_rate=mean(1.0 if r["cited"] else 0.0 for r in records),
                avg_tool_calls=mean(r["tool_calls"] for r in records),
                latency_p50_s=percentile(lat, 50),
                latency_p95_s=percentile(lat, 95),
                cost_per_query_usd=mean(costs) if costs else None,
                n=len(records),
            )
        )
    return rows


def agent_report(rows: list[AgentRow]) -> str:
    lines = [
        "| Model | Correct (≥4/5) | Correctness | Faithfulness | Cited | Tool calls | "
        "p50 / p95 latency (s) | Cost / query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cost = f"${r.cost_per_query_usd:.4f}" if r.cost_per_query_usd is not None else "n/a"
        lines.append(
            f"| {r.model} | {r.correct_rate:.1%} | {r.correctness:.2f} | {r.faithfulness:.2f} "
            f"| {r.citation_rate:.0%} | {r.avg_tool_calls:.1f} "
            f"| {r.latency_p50_s:.1f} / {r.latency_p95_s:.1f} | {cost} |"
        )
    n = rows[0].n if rows else 0
    return f"## End-to-end agent ({n} questions, judged by LLM)\n\n" + "\n".join(lines) + "\n"


def save_rows(rows: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in rows], indent=2))

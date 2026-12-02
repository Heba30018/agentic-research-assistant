"""Command-line interface: ``ra <command>``. Run ``ra -h`` for help."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from research_assistant.config import Settings, get_settings

STRATEGIES = ["fixed", "recursive", "section"]
MODES = ["bm25", "dense", "hybrid"]


def _require_key(s: Settings) -> None:
    if not (s.openai_api_key or s.openai_base_url or s.embedding_model.startswith("hashing")):
        sys.exit(
            "Set OPENAI_API_KEY, or OPENAI_BASE_URL for a local model server such as Ollama "
            "(see .env.example)."
        )


def cmd_fetch(args, s: Settings) -> None:
    from research_assistant.ingest import arxiv

    if args.query:
        papers = arxiv.search(args.query, args.max)
    else:
        ids = args.ids or arxiv.PRESET_LLM_RAG
        papers = arxiv.fetch_by_ids(ids)
    print(f"Downloading {len(papers)} papers to {s.papers_dir} ...")
    arxiv.download(papers, s.papers_dir)
    for p in papers:
        print(f"  {p.arxiv_id}  {p.title}")


def cmd_index(args, s: Settings) -> None:
    _require_key(s)
    from research_assistant.ingest.pipeline import build_index
    from research_assistant.service import build_embedder

    embedder = build_embedder(s)
    if args.from_jsonl:  # pre-chunked corpus, e.g. the bundled demo set used in CI
        from research_assistant.eval.gate import load_corpus
        from research_assistant.index.store import ChunkIndex

        index = ChunkIndex.build(load_corpus(Path(args.from_jsonl)), embedder)
        index.save(s.index_dir())
        print(f"indexed {len(index)} pre-chunked passages -> {s.index_dir()}")
        return
    for strategy in STRATEGIES if args.strategy == "all" else [args.strategy]:
        index = build_index(s, strategy, embedder)
        print(f"{strategy}: indexed {len(index)} chunks -> {s.index_dir(strategy)}")


def cmd_search(args, s: Settings) -> None:
    _require_key(s)
    from research_assistant.service import build_service

    svc = build_service(s, mode=args.mode, rerank=False if args.no_rerank else None)
    for r in svc.search(args.query, k=args.k):
        c = r.chunk
        print(f"{r.score:7.3f}  {c.citation()}  {c.section}\n         {c.text[:200]}...\n")


def cmd_ask(args, s: Settings) -> None:
    _require_key(s)
    from research_assistant.agent import ResearchAgent
    from research_assistant.service import build_llm, build_service

    agent = ResearchAgent(
        build_llm(args.model or s.chat_model, s), build_service(s), s.max_agent_steps
    )
    r = agent.ask(args.question)
    print(r.answer)
    print("\n--- trace ---")
    for t in r.tool_calls:
        print(f"  {t.name}({t.args})")
    cost = r.cost_usd(s.prices)
    print(
        f"  {r.latency_s:.1f}s, {r.input_tokens}+{r.output_tokens} tokens"
        + (f", ${cost:.4f}" if cost is not None else "")
    )


def cmd_gate(args, s: Settings) -> None:
    import json
    import os

    from research_assistant.eval import gate

    gate_dir = Path(args.dir)
    baseline_path = gate_dir / "baseline.json"
    current = gate.evaluate(gate_dir)
    baseline = gate.load_baseline(baseline_path)
    summary = gate.report(current, baseline)
    print(summary)
    if summary_file := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_file, "a") as f:
            f.write(summary)
    if args.update_baseline:
        baseline_path.write_text(json.dumps(current, indent=2) + "\n")
        print(f"Baseline updated: {baseline_path}")
        return
    if baseline is None:
        sys.exit(f"No baseline at {baseline_path}; run `ra gate --update-baseline`.")
    failures = gate.compare(current, baseline, args.tolerance)
    if failures:
        print("Retrieval quality regressed:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("Retrieval gate passed.")


def cmd_serve(args, s: Settings) -> None:
    import uvicorn

    uvicorn.run("research_assistant.api.app:app", host=args.host, port=args.port)


def cmd_mcp(args, s: Settings) -> None:
    from research_assistant.mcp_server.server import main

    main()


def cmd_eval(args, s: Settings) -> None:
    _require_key(s)
    from research_assistant.agent import ResearchAgent
    from research_assistant.eval import dataset, run
    from research_assistant.eval.metrics import Judge
    from research_assistant.index.store import ChunkIndex
    from research_assistant.service import build_llm, build_service

    qa_path = s.eval_dir / "qa.jsonl"
    out = Path(args.out)

    if args.stage in ("build", "all"):
        index = ChunkIndex.load(
            s.index_dir("section") if s.index_dir("section").exists() else s.index_dir()
        )
        items = dataset.generate(build_llm(s.judge_model, s, temperature=0.3), index.chunks, args.n)
        dataset.save(items, qa_path)
        print(f"Wrote {len(items)} questions to {qa_path}")

    items = dataset.load(qa_path)[: args.limit] if qa_path.exists() else []
    if not items and args.stage != "build":
        sys.exit(f"No eval set at {qa_path}. Run `ra eval build` first.")

    report: list[str] = []
    if args.stage in ("retrieval", "all"):
        rows = run.run_retrieval_experiment(
            s, items, args.strategies, args.modes, [False, True] if args.rerank_both else [False]
        )
        run.save_rows(rows, out / "retrieval.json")
        report.append(run.retrieval_report(rows))

    if args.stage in ("agent", "all"):
        svc = build_service(s)
        models = args.models or [s.chat_model]
        agents = {m: ResearchAgent(build_llm(m, s), svc, s.max_agent_steps) for m in models}
        rows = run.run_agent_experiment(s, items, agents, Judge(build_llm(s.judge_model, s)), out)
        run.save_rows(rows, out / "agent.json")
        report.append(run.agent_report(rows))

    if report:
        out.mkdir(parents=True, exist_ok=True)
        config = (
            f"_Config: embeddings `{s.embedding_model}`, judge `{s.judge_model}`, "
            f"chunk size {s.chunk_size}/{s.chunk_overlap}, top-k {s.top_k}, "
            f"candidates {s.candidate_k}._\n"
        )
        path = out / f"RESULTS_{args.stage}.md"
        path.write_text("# Evaluation results\n\n" + config + "\n" + "\n".join(report))
        print("\n" + "\n".join(report) + f"\nSaved to {path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ra", description="Agentic research assistant over arXiv.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download papers (default: curated LLM/RAG preset)")
    f.add_argument("--query", help='arXiv query, e.g. "cat:cs.CL AND abs:retrieval"')
    f.add_argument("--ids", nargs="*", help="explicit arXiv ids")
    f.add_argument("--max", type=int, default=20)
    f.set_defaults(func=cmd_fetch)

    i = sub.add_parser("index", help="parse, chunk, embed and save the index")
    i.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="section")
    i.add_argument("--from-jsonl", help="index pre-chunked passages instead of PDFs")
    i.set_defaults(func=cmd_index)

    se = sub.add_parser("search", help="run retrieval only")
    se.add_argument("query")
    se.add_argument("-k", type=int, default=5)
    se.add_argument("--mode", choices=MODES)
    se.add_argument("--no-rerank", action="store_true")
    se.set_defaults(func=cmd_search)

    a = sub.add_parser("ask", help="ask the agent a question")
    a.add_argument("question")
    a.add_argument("--model")
    a.set_defaults(func=cmd_ask)

    gt = sub.add_parser("gate", help="offline retrieval regression check (used in CI)")
    gt.add_argument("--dir", default="eval_gate")
    gt.add_argument("--tolerance", type=float, default=0.02)
    gt.add_argument("--update-baseline", action="store_true")
    gt.set_defaults(func=cmd_gate)

    sv = sub.add_parser("serve", help="start the HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)

    m = sub.add_parser("mcp", help="run the MCP server over stdio")
    m.set_defaults(func=cmd_mcp)

    e = sub.add_parser("eval", help="build the eval set and run experiments")
    e.add_argument("stage", choices=["build", "retrieval", "agent", "all"])
    e.add_argument("--n", type=int, default=100, help="questions to generate")
    e.add_argument("--limit", type=int, default=None, help="use only the first N questions")
    e.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    e.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    e.add_argument(
        "--no-rerank-comparison",
        dest="rerank_both",
        action="store_false",
        help="skip the (LLM-cost) reranked variants in the retrieval experiment",
    )
    e.add_argument(
        "--models", nargs="+", help="models to compare end to end (default: RA_CHAT_MODEL)"
    )
    e.add_argument("--out", default="results")
    e.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args.func(args, get_settings())


if __name__ == "__main__":
    main()

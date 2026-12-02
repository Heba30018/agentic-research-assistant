# Agentic Research Assistant

[![CI](https://github.com/Heba30018/agentic-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Heba30018/agentic-research-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

An agentic RAG system that answers questions about a collection of arXiv papers with
page-level citations, and an evaluation suite that measures every design choice behind it.

- **Ingestion** – downloads papers from the arXiv API, extracts text per page (OCR fallback for
  scanned PDFs), detects section headings and drops reference lists.
- **Three chunking strategies** – fixed window, paragraph-packing, and section-aware chunks that
  carry their paper/section title as context.
- **Hybrid retrieval** – BM25 + dense embeddings fused with Reciprocal Rank Fusion, followed by a
  listwise LLM reranker (or a local cross-encoder).
- **Tool-calling agent** – an explicit LangGraph state machine that plans searches, can scope
  them to a single paper, cites `[arxiv_id, p.N]`, and is forced to answer when its step budget
  runs out.
- **Three interfaces** over one service layer – a CLI, a FastAPI HTTP API and an **MCP server**
  that any MCP client (Claude Desktop, Cursor, ...) can use.
- **Evaluation** – a synthetic, evidence-grounded question set; retrieval metrics (Recall@k, MRR)
  across chunking × retrieval configurations; and end-to-end **LLM-as-a-judge** scoring of
  correctness and faithfulness, with latency, token cost and tool-use statistics per model.

```mermaid
flowchart LR
    A[arXiv API] --> B[PDF parsing<br/>pages · sections · OCR]
    B --> C[Chunking<br/>fixed / recursive / section]
    C --> D[(Index<br/>embeddings + BM25)]
    Q[Question] --> G
    subgraph G[LangGraph agent]
      direction TB
      L[LLM] -- tool calls --> T[Tools]
      T -- passages --> L
    end
    T --> R[Hybrid retrieval<br/>BM25 + dense · RRF]
    R --> D
    R --> RR[Reranker]
    G --> ANS[Answer with citations]
    D -. same service .-> API[FastAPI]
    D -. same service .-> MCP[MCP server]
```

## Quick start

```bash
git clone https://github.com/Heba30018/agentic-research-assistant
cd agentic-research-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add OPENAI_API_KEY, or use local models (below)

ra fetch                        # 30 well-known LLM / RAG / agent papers (or --query "...")
ra index --strategy all         # builds the fixed, recursive and section indexes
ra ask "How does Self-RAG decide when to retrieve, and how does that differ from CRAG?"
```

The answer is followed by the agent's trace (tool calls, latency, tokens, cost), e.g.:

```
--- trace ---
  search_papers({'query': 'Self-RAG reflection tokens retrieval decision'})
  search_papers({'query': 'CRAG corrective retrieval evaluator'})
```

### Run for free with local models (Ollama)

No API key needed: the project talks to any OpenAI-compatible endpoint, including
[Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:7b            # chat model with tool calling (~5 GB)
ollama pull qwen2.5:3b            # optional: a smaller model to compare against
ollama pull nomic-embed-text      # embeddings
OLLAMA_CONTEXT_LENGTH=16384 ollama serve   # agent prompts need more than the default context
```

Then use the Ollama block in `.env.example`, and run `ra fetch`, `ra index --strategy all` as
above. A 7B model on a laptop is much slower than an API, so start the evaluation small
(`--n 30`). With a local judge, treat the judged scores as relative comparisons rather than
absolute quality.

### HTTP API

```bash
ra serve          # http://127.0.0.1:8000/docs
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "What BLEU score does the big Transformer reach on WMT14 En-De?"}'
```

`/ask` returns the answer, the cited pages, the tool calls made, latency, tokens and cost.
`/search` exposes retrieval alone; `/papers` lists the corpus.

### MCP server

```bash
ra mcp            # stdio transport
```

```json
{ "mcpServers": { "arxiv-research": {
    "command": "/path/to/.venv/bin/ra", "args": ["mcp"],
    "cwd": "/path/to/agentic-research-assistant" } } }
```

## Evaluation

```bash
ra eval build --n 100      # generate the question set (data/eval/qa.jsonl)
ra eval retrieval          # 3 chunking strategies × 3 retrieval modes, with and without reranking
ra eval agent --models gpt-4o-mini gpt-4o   # end-to-end comparison, judged by an LLM
```

**How the question set is built.** For a sample of chunks stratified across papers, a strong
model writes a self-contained question, a reference answer and copies one *verbatim* evidence
sentence. Items whose evidence cannot be found in the passage are discarded. Because the gold
label is evidence text rather than a chunk id, the same questions score every chunking strategy
fairly: a retrieved chunk counts as a hit when it comes from the right paper and contains ≥ 80 %
of the evidence tokens.

**End-to-end scoring.** A judge model scores each answer 1–5 for *correctness* (vs. the reference)
and *faithfulness* (supported by the retrieved context). The runner also reports citation rate,
tool calls per question, p50/p95 latency and cost per query. Per-question outputs, including the
judge's reasoning, are saved in `results/` for error analysis.

### Results

Run the commands above; the tables are written to `results/RESULTS_*.md`.

<!-- RESULTS:START -->
_Results will be added after the first full evaluation run._
<!-- RESULTS:END -->

**Caveats.** Synthetic questions are easier than real user questions and tend to favour lexical
overlap; review a sample by hand. LLM judges have known biases, so treat small differences as
noise.

## Configuration

All settings can be overridden with `RA_`-prefixed environment variables or in `.env`:

| Variable | Default | |
|---|---|---|
| `RA_CHAT_MODEL` | `gpt-4o-mini` | agent and reranker model |
| `RA_JUDGE_MODEL` | `gpt-4o` | question generation and judging |
| `RA_EMBEDDING_MODEL` | `text-embedding-3-small` | `hashing-512` runs fully offline |
| `RA_CHUNK_STRATEGY` | `section` | `fixed`, `recursive`, `section` |
| `RA_CHUNK_SIZE` / `RA_CHUNK_OVERLAP` | `1200` / `200` | characters |
| `RA_RETRIEVAL_MODE` | `hybrid` | `bm25`, `dense`, `hybrid` |
| `RA_RERANK` | `true` | LLM reranking of `RA_CANDIDATE_K` candidates down to `RA_TOP_K` |
| `RA_MAX_AGENT_STEPS` | `6` | agent step budget |

## Project layout

```
src/research_assistant/
  ingest/      arXiv client, PDF parsing, chunking strategies, indexing pipeline
  index/       embedders and the persistent chunk index (NumPy + BM25)
  retrieval/   hybrid retriever (RRF) and rerankers
  agent/       LangGraph agent and its tools
  api/         FastAPI app
  mcp_server/  MCP server
  eval/        question generation, metrics, LLM judge, experiment runners
  service.py   shared service layer used by the agent, API and MCP server
tests/         offline test suite (scripted LLM, hashing embedder) – no API key needed
docs/          design notes
```

## Development

```bash
pytest          # 30+ tests, runs offline in ~1 s
ruff check .
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design decisions and trade-offs.

## License

MIT

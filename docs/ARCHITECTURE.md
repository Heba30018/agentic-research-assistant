# Architecture and design decisions

## Overview

```
arXiv API ─► PDF → pages → paragraphs (with section) → chunks ─► ChunkIndex (embeddings + BM25)
                                                                    ▲
question ─► LangGraph agent ─► tools ─► ResearchService ─► Retriever ┘ ─► Reranker
                                              ▲
                              FastAPI ────────┤
                              MCP server ─────┘
```

Everything that touches the knowledge base goes through `ResearchService`. The agent tools, the
HTTP API and the MCP server are thin adapters, so behaviour is identical across interfaces and is
tested once.

## Ingestion

* **Per-page extraction** keeps a page number on every chunk, which makes citations checkable.
* **Section detection** uses conservative heading patterns (numbered headings and common names).
  False positives are rejected when a line ends like a sentence or is mostly digits (table rows).
* **Reference lists are dropped**: they are full of keywords and otherwise pollute BM25 results.
* **OCR fallback** runs only for pages with no text layer and only if the optional extra is
  installed, so the default install stays light.

## Chunking

| Strategy | Idea | Why compare it |
|---|---|---|
| `fixed` | sliding character window | common baseline; cuts mid-sentence |
| `recursive` | pack whole paragraphs, split long ones at sentences, overlap by paragraphs | keeps sentences intact |
| `section` | like `recursive`, never crosses a section, prefixes `[paper | section]` | chunk carries its own context, which helps both BM25 and embeddings |

The prefix is a lightweight form of *contextual retrieval*: a chunk saying "we improve by 2.1
points" becomes findable by the method name in its title.

## Retrieval

* **Hybrid search.** Dense embeddings capture paraphrases; BM25 catches exact terms such as model
  names, datasets and numbers, which embeddings often blur.
* **Reciprocal Rank Fusion** combines the two rankings without normalising their incomparable
  scores (`score = Σ 1 / (60 + rank)`).
* **Reranking.** The first stage optimises recall (20 candidates); a reranker optimises precision
  (top 5). The default is one listwise LLM call per query with a small model; a local
  cross-encoder is available when API cost matters more than quality.
* **Storage.** An exact NumPy dot product over a few thousand chunks takes milliseconds and keeps
  results transparent. A vector database would only replace `ChunkIndex.dense_search`.
* The retriever refuses to run if the query embedder differs from the one the index was built
  with — a silent but common production bug.

## Agent

An explicit `StateGraph` (agent ⇄ tools) rather than a prebuilt agent, so that:

* the **step budget** is enforced inside the graph: when it is reached the model is asked to
  answer from what it already has, instead of the run failing on a recursion error;
* tools return **content and artifact** – text for the model, structured chunks for the
  application – so the evaluation knows exactly which context each answer was based on;
* token usage is collected from every model turn to report **cost per query**.

The system prompt requires evidence from `search_papers`, `[arxiv_id, p.N]` citations, separate
searches for each part of a comparison, and an explicit "not found" instead of guessing.

## Evaluation

1. **Question generation** – stratified chunk sample → question, reference answer and a
   *verbatim* evidence sentence; ungrounded items are filtered out automatically.
2. **Retrieval** – Recall@1, Recall@5 and MRR for every chunking × retrieval × rerank
   combination. Hits are defined by evidence-token coverage, so strategies with different chunk
   boundaries are compared on the same questions.
3. **End to end** – an LLM judge scores correctness (vs. reference) and faithfulness (vs.
   retrieved context) on 1–5 scales, plus citation rate, tool calls, latency percentiles and
   cost per query per model.

Known limitations: synthetic questions are single-passage and lexically close to the source;
LLM judges are biased toward longer answers and their own model family. Both are mitigated, not
removed, by manual review of a sample and by reporting the judge's reasoning per item.

## Operations

* **One image, three roles.** The same image runs the API, the indexing Job and the Helm test;
  only the command differs. It is built in two stages and runs as a non-root user with a
  read-only root filesystem in Kubernetes.
* **Readiness ≠ liveness.** `/health` only says the process is alive; `/ready` loads the index
  and fails until the indexer has finished, so Kubernetes never routes traffic to a pod that
  would return errors, and a missing index does not cause restart loops.
* **Bounded metric cardinality.** HTTP metrics are labelled with the route *template*, never
  the raw path or the question text.
* **Traces join logs.** Log lines carry the active trace id, and `/ask` returns it, so a slow or
  wrong answer can be followed from the API response to the exact LLM and tool spans.
* **A quality gate that needs no secrets.** The CI gate uses a small bundled corpus and the
  deterministic hashing embedder: it cannot measure absolute quality, but it reliably catches
  regressions in index building, tokenisation, BM25, fusion or ranking code on every PR.
  The full evaluation (`ra eval`) is run separately with real models.

## Testing

The test suite runs offline: a deterministic hashing embedder replaces OpenAI embeddings, and a
scripted chat model plays back tool calls, answers and structured outputs. This covers parsing,
chunking, all retrieval modes, reranking, the agent loop (including the step limit), the HTTP
API (including error mapping) and the MCP server.

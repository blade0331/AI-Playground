# Tasks

The working task list. A task is done when its behavior, including failure paths, is covered by tests and a small usage example exists. When a task is finished, check it off and add it to [MEMORY.md](MEMORY.md). Keep the scope small: each task should solve a concrete need of the current phase.

## Current: Phase 1 (search and retrieval)

Goal: measure how BM25, dense, and hybrid retrieval compare on the same data, and explain the differences. Work through the steps in order; each one depends on those before it. Everything runs locally without API keys.

### 1. Data and metrics

- [x] Shared corpus/queries/qrels format and a BEIR SciFact loader, with light text cleanup, validation of malformed rows and dangling qrels, and titles and source ids kept as metadata. Raw files are under `data/raw/` (gitignored).
- [x] Recall@K, Precision@K, MRR, and nDCG@10, tested against hand-computed values. Fix the conventions here: K values, tie-breaking, and averaging over every judged query, including those with no hits.
- [x] Evaluation runner that reports relevance and query latency (p50/p95) for any retriever through one small interface.

The four retrievers (BM25, dense, hybrid, and FAISS) are written by the repository owner. Each one implements `Retriever` (`rag/retrieval.py`), is added to `RETRIEVERS` in `tests/test_retrievers.py`, and joins `build_retrievers` in `examples/phase1_compare_retrievers.py`.

### 2. Baselines on SciFact

- [ ] BM25 written from scratch with a configurable tokenizer, checked against a reference library.
- [ ] Exact (brute-force) dense retrieval through the `Embedder` protocol, starting with `TransformerEmbeddings`. First decide whether the protocol should separate query and document embedding, which E5-style models need.
- [ ] Versioned on-disk index in DuckDB (vectors, text, and metadata; [ADR-0013](DECISIONS.md#adr-0013-duckdb-for-vector-storage-faiss-for-approximate-search)) that records the corpus hash, embedding model, and build settings, and refuses to load on a mismatch.

### 3. Comparisons

- [ ] Hybrid retrieval: reciprocal rank fusion first, then weighted score fusion, compared against both baselines.
- [ ] Chunking with max-score-per-document aggregation, compared against truncated documents. About 71% of SciFact documents exceed the embedder's 256-token limit, so the dense baseline does not see their endings.
- [ ] FAISS approximate search (HNSW, then IVF) compared with exact search: overlap with exact results, relevance, latency, and build time across index settings.
- [ ] Pooled HotpotQA (distractor) corpus with defined deduplication and stable document ids, then the same comparison on it. This pooling is custom, so scores are not comparable to published results.

### 4. Wrap-up

- [ ] Runnable Phase 1 example that prints the comparison table, with key decisions recorded in [DECISIONS.md](DECISIONS.md).

**Evaluation rule:** tune parameters (BM25 `k1`/`b`, fusion weights, chunk size) on the SciFact train qrels only, and use the test qrels only for reporting.

**Out of scope for now:** vector database servers such as Qdrant (Phase 8), and reranking, query rewriting, and metadata filters (Phase 4).

## Known gaps

Each has a strict `xfail` test in `tests/test_resilience.py`; remove the marker when fixing it. Neither blocks Phase 1.

- [ ] `max_delay` caps the server's `retry_after`, so a retry can come too early.
- [ ] `max_attempts` is not validated.

## Upcoming phases

Break each phase into tasks when it starts. Work deferred from Phase 0 is listed by phase in [DECISIONS.md](DECISIONS.md#deferred-to-later-phases).

- [ ] **Phase 2, RAG:** ingestion pipeline, retriever, prompt assembly, citations, and answer generation. Cover source attribution, access boundaries, prompt injection, and no-answer cases.
- [ ] **Phase 3, evaluation:** golden datasets, answer quality checks, faithfulness, human review, and regression runs with thresholds and versioned datasets.
- [ ] **Phase 4, retrieval improvements:** reranking, query rewriting, multi-query retrieval, HyDE, and metadata filters. Run ablations and bound fan-out and cost.
- [ ] **Phase 5, model adaptation:** prompt design, structured output, few-shot examples, and fine-tuning. Track model versions and data quality, and define rollback criteria.
- [ ] **Phase 6, tool-using workflows:** function calling, typed tools, state machines, and human approval. Cover least privilege, timeouts, idempotency, and audit trails.
- [ ] **Phase 7, agents:** bounded loops, memory, routing, and multi-agent patterns. Define stop conditions, action validation, and human controls.
- [ ] **Phase 8, serving and operations:** a small API or CLI, background ingestion, and deployment. Cover health checks, rate limits, privacy, monitoring, and cost budgets.

## Completed

Phase 0 (shared foundations) is complete; see [MEMORY.md](MEMORY.md).

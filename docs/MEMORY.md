# Project Memory

What has been completed and decided so far. Add an entry when a task in [TASKS.md](TASKS.md) is finished or a decision is made. Keep entries short: full reasoning belongs in [DECISIONS.md](DECISIONS.md).

## Current state

- **Phase 0** is complete and reviewed.
- **Phase 1** (search and retrieval) is in progress: the SciFact loader, metrics, retriever interface, and evaluation runner are done. Next are the BM25, dense, hybrid, and FAISS retrievers, written by the repository owner.
- SciFact and HotpotQA (distractor validation) are downloaded under `data/raw/`, which is gitignored.

## Completed tasks

### Phase 0: Shared foundations (completed 2026-12-22)

| Task | Where |
|---|---|
| Reproducible seeds for Python, NumPy, and Torch | `core/seeding.py` |
| Local embeddings behind an `Embedder` protocol | `core/embedding.py` |
| Shared configuration and chat types | `core/config.py`, `llmkit/types.py` |
| Model client interface, factory, and OpenAI, Anthropic, and fake providers | `llmkit/` |
| Bounded retries, timeouts, and fallback | `llmkit/resilience.py` |
| Token counting labeled by source | `ModelClient.count_tokens` |
| Response caching in memory or SQLite | `llmkit/cache.py` |
| Structured logging | `core/logs.py`, `llmkit/observability.py` |
| Runnable example | `examples/phase0_foundations.py` |

### Phase 1: Search and retrieval (in progress)

| Task | Where |
|---|---|
| Dataset format and SciFact loader (2026-12-24) | `rag/datasets.py` |
| Recall, precision, MRR, and nDCG (2026-12-24) | `rag/metrics.py` |
| Retriever interface and evaluation runner (2026-12-24) | `rag/retrieval.py`, `rag/evaluation.py` |
| Word-overlap floor and comparison script (2026-12-24) | `rag/baselines.py`, `examples/phase1_compare_retrievers.py` |
| Local MLflow tracking (2026-12-24) | `rag/tracking.py`, `--mlflow` in `examples/phase1_compare_retrievers.py` |
| Runnable example for the loader and metrics | `examples/phase1_dataset_and_metrics.py` |

## Decisions taken

### Recorded in DECISIONS.md

| ADR | Decision |
|---|---|
| 0001 | Token counts carry their source |
| 0002 | Gemini runs through the OpenAI-compatible adapter |
| 0003 | The response cache is exact-match with explicit keys |
| 0004 | Only complete, non-empty answers are cached |
| 0005 | Wrapper order is logging, cache, fallback, retry |
| 0006 | Logging uses the standard library, with content off by default |
| 0007 | Retrieval depends on the `Embedder` protocol |
| 0008 | `llmkit/types.py` is the only home of chat types |
| 0009 | Wrappers close the inner stream on early exit |
| 0010 | Chat and stream calls use separate cache entries |
| 0011 | Requests with unserializable `extra` bypass the cache |
| 0012 | Logs name the provider that answered |
| 0013 | DuckDB stores vectors and searches exactly; FAISS is for approximate search |
| 0014 | Dataset loading is strict and metric conventions are fixed |
| 0015 | The retriever interface covers search only |
| 0016 | MLflow tracks experiments locally in `data/mlflow.db` |

### Project

- **2026-12-24:** Documentation is limited to PRD, Architecture, Tasks, and Memory, with DECISIONS.md kept for now. These replace the LLMKit guide and both roadmaps.

## Facts worth remembering

- Floor to beat on SciFact train: word overlap scores Recall@10 0.615 and nDCG@10 0.506.
- About 71% of SciFact documents exceed the embedder's 256-token limit (median 316 tokens), so truncated dense retrieval misses their endings.
- SciFact has 5,183 documents and 1,109 queries, with separate train and test qrels (809 and 300 queries). Two claims have the same text in both splits.
- Most SciFact queries have one relevant document, so even a perfect Precision@10 is about 0.11. Compare retrievers on recall and nDCG.

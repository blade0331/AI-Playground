# Short-Term Roadmap

This checklist tracks the next steps toward completing Phase 0. Mark an item complete when its implementation and a small usage example are in the repository; link to the relevant code or notes when useful.

## Phase 0: Shared foundations

- [x] Reproducibility helper for Python, NumPy, and Torch seeds (`src/ai_playground/core/seeding.py`).
- [x] Local Sentence Transformers embedding wrapper with batching and optional NumPy output (`src/ai_playground/core/embedding.py`).
- [x] Add shared configuration and typed schemas (`src/ai_playground/core/config.py`; chat types in `src/ai_playground/llmkit/types.py` after [ADR-0008](DECISIONS.md)).
- [x] Add a provider-neutral async model client interface, factory, OpenAI and Anthropic adapters, and a deterministic fake provider (`src/ai_playground/llmkit/`; see [LLMKit guide](LLMKIT.md)).
- [x] Add bounded retry, timeout configuration, and transient-error fallback for model calls (`src/ai_playground/llmkit/`).
- [x] Add provider-aware token counting for model calls (`ModelClient.count_tokens`; tiktoken for OpenAI, the count API for Anthropic, a labeled estimate elsewhere).
- [x] Add caching with explicit cache keys and configurable storage (`src/ai_playground/llmkit/cache.py`; in-memory LRU or SQLite, namespace and TTL invalidation).
- [x] Add structured logging for model calls and shared components (`src/ai_playground/core/logs.py`, `src/ai_playground/llmkit/observability.py`).
- [x] Add a small runnable example that uses the foundations and records key tradeoffs (`examples/phase0_foundations.py`; tradeoffs in the [LLMKit guide](LLMKIT.md)).

Phase 0 is complete and reviewed; decisions and fixes are recorded in [DECISIONS.md](DECISIONS.md). Known gaps carried forward: the two strict `xfail` tests in `tests/test_resilience.py`. Extensions deferred to the phase that first needs them (bounded-concurrency eval runs, usage tracking, structured output, tool calling) are listed in DECISIONS.md.

## Next: Phase 1 (search and retrieval)

- [ ] Dataset loaders for BEIR SciFact and a pooled HotpotQA (distractor) corpus into one corpus/queries/qrels format. Raw files are downloaded under `data/raw/` (gitignored).
- [ ] BM25 baseline with Recall@K, MRR, and nDCG@10 on SciFact.
- [ ] Dense retrieval through the `Embedder` protocol (local `TransformerEmbeddings` first), compared against BM25.
- [ ] Hybrid retrieval (score fusion) compared against both.

Keep the scope small: each item should solve a concrete need for the first retrieval experiment. Update this checklist as work lands. The full learning sequence is in [ROADMAP.md](ROADMAP.md).

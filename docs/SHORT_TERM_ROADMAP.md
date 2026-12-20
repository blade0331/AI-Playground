# Short-Term Roadmap

This checklist tracks the next steps toward completing Phase 0. Mark an item complete when its implementation and a small usage example are in the repository; link to the relevant code or notes when useful.

## Phase 0: Shared foundations

- [x] Reproducibility helper for Python, NumPy, and Torch seeds (`src/ai_playground/core/seeding.py`).
- [x] Local Sentence Transformers embedding wrapper with batching and optional NumPy output (`src/ai_playground/core/embedding.py`).
- [x] Add shared configuration and typed schemas (`src/ai_playground/core/config.py`, `src/ai_playground/core/schemas.py`).
- [x] Add a provider-neutral async model client interface, factory, OpenAI and Anthropic adapters, and a deterministic fake provider (`src/ai_playground/llmkit/`; see [LLMKit guide](LLMKIT.md)).
- [x] Add bounded retry, timeout configuration, and transient-error fallback for model calls (`src/ai_playground/llmkit/`).
- [ ] Add provider-aware token counting for model calls.
- [ ] Add caching with explicit cache keys and configurable storage.
- [ ] Add structured logging for model calls and shared components.
- [ ] Add a small runnable example that uses the foundations and records key tradeoffs.

## Suggested order

1. Configuration and typed schemas.
2. Add token counting and structured logging to `llmkit`.
3. Add caching, with a clear invalidation strategy.
4. Add a runnable example using `core` and `llmkit`, and record tradeoffs.

Keep the scope small: each item should solve a concrete need for the first retrieval experiment. Update this checklist as work lands. The full learning sequence is in [ROADMAP.md](ROADMAP.md).

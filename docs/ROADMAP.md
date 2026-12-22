# Learning Roadmap

This roadmap organizes the repository's experiments from shared foundations through retrieval, workflows, and operations. Treat phases as a learning sequence rather than a commitment to any framework. For each experiment, establish a simple baseline, define how to evaluate it, and record meaningful tradeoffs.

## Phase 0: Shared foundations

**Build:** Shared configuration, typed schemas, embeddings, and model clients in the separate `llmkit` module, followed by token counting, caching, and structured logging.

**Learn:** LLM APIs, tokens, sampling, context limits, and embeddings.

**Practice:** Stable interfaces, dependency boundaries, secret management, and reproducible runs.

**Current status:** Complete. `core` provides shared configuration, seeding, local embeddings behind an `Embedder` protocol, and structured logging. `llmkit` provides async provider-neutral chat, OpenAI and Anthropic adapters, streaming, normalized errors, retries, fallback, token counting, response caching, and per-call logging. `examples/phase0_foundations.py` runs them together. See the [short-term checklist](SHORT_TERM_ROADMAP.md) and [LLMKit guide](LLMKIT.md) for remaining work and usage.

## Phase 1: Search and retrieval

**Build:** Text cleanup, chunking, BM25, dense search, and hybrid retrieval.

**Learn:** Ranking, similarity, recall, and precision.

**Practice:** Validate ingestion, preserve metadata, version indexes, and measure latency and relevance.

## Phase 2: Retrieval-augmented generation

**Build:** An ingestion pipeline, retriever, prompt assembly, citations, and answer generation.

**Learn:** Grounding, context selection, and failure modes.

**Practice:** Attribute sources, respect access boundaries, defend against prompt injection, and handle no-answer cases gracefully.

## Phase 3: Evaluation

**Build:** Golden datasets, retrieval metrics, answer quality checks, and regression runs.

**Learn:** Recall@K, MRR, nDCG, faithfulness, and human review.

**Practice:** Make experiments repeatable, version datasets, set thresholds, and investigate errors.

## Phase 4: Retrieval improvements

**Build:** Reranking, query rewriting, multi-query retrieval, HyDE, and metadata filters.

**Learn:** Recall, latency, and relevance tradeoffs.

**Practice:** Run ablations and offline/online comparisons; bound fan-out and cost.

## Phase 5: Model adaptation

**Build:** Prompt design, structured output, few-shot examples, and fine-tuning experiments.

**Learn:** When prompting or fine-tuning helps.

**Practice:** Track model versions and data quality; make experiments reproducible and define rollback criteria.

## Phase 6: Tool-using workflows

**Build:** Function calling, typed tools, state machines, and human approval steps.

**Learn:** Tool use, planning, state, and workflow orchestration.

**Practice:** Apply least privilege, timeouts, idempotency, state persistence, and audit trails.

## Phase 7: Agents

**Build:** Bounded agent loops, memory experiments, routing, and multi-agent patterns.

**Learn:** Autonomy, coordination, and memory limits.

**Practice:** Define stop conditions, validate actions, constrain permissions, and provide observability and human controls.

## Phase 8: Serving and operations

**Build:** A small API or CLI, background ingestion, and deployment exercises.

**Learn:** Interfaces, concurrency, and scaling.

**Practice:** Add health checks, rate limits, privacy controls, monitoring, cost budgets, and incident-friendly logs.

## Working principles

- Start with the simplest implementation that answers the question, then compare more capable approaches against it.
- Keep provider-specific integrations behind replaceable interfaces where practical.
- Validate inputs and treat model output and retrieved content as untrusted data.
- Bound retries, timeouts, tool permissions, agent loops, and resource use.
- Measure quality, latency, and cost when relevant.
- Keep reusable behavior in the package; use notebooks for exploration.
- Record limitations and update the relevant checklist as work is completed.

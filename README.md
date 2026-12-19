# AI Playground

A hands-on workspace for learning AI by building small, reusable systems. The goal is to understand the ideas behind each technique and practice the engineering needed to make it reliable, observable, secure, and useful outside a notebook.

## How to use this repository

Build shared components in `src/ai_playground/core/`, then compose them into focused experiments under `rag/`, `workflows/`, or `agentic_ai/`. Keep experiments small enough to compare approaches, but give reusable components clear interfaces and sensible defaults. Use notebooks for exploration; move stable logic into the package.

For each project, aim to capture:

- The problem, intended users, and constraints.
- A baseline and a measurable definition of success.
- Configuration and secrets handling that work across environments.
- Input validation, useful errors, and safe failure behavior.
- Evaluation data and repeatable comparisons.
- Logs, traces, latency, and cost where relevant.
- A short explanation of tradeoffs and known limitations.

## Learning roadmap

| Phase | Build | Learn | Production practice |
|---|---|---|---|
| 0. Shared foundations | Configuration, typed schemas, model clients, embeddings, token counting, retries, caching, structured logging | LLM APIs, tokens, sampling, context limits, embeddings | Stable interfaces, dependency boundaries, secret management, deterministic runs |
| 1. Search and retrieval | Text cleanup, chunking, BM25, dense search, hybrid retrieval | Ranking, similarity, recall, precision | Ingestion validation, metadata, index versioning, latency and relevance baselines |
| 2. RAG | Ingestion pipeline, retriever, prompt assembly, citations, answer generation | Grounding, context selection, failure modes | Source attribution, access boundaries, prompt injection defenses, graceful no-answer behavior |
| 3. Evaluation | Golden datasets, retrieval metrics, answer quality checks, regression runs | Recall@K, MRR, nDCG, faithfulness, human review | Repeatable experiments, versioned datasets, thresholds, error analysis |
| 4. Retrieval improvements | Reranking, query rewriting, multi-query retrieval, HyDE, metadata filters | Recall/latency tradeoffs and relevance tuning | Ablations, offline/online comparisons, bounded fan-out and cost |
| 5. Model adaptation | Prompt design, structured output, few-shot examples, fine-tuning experiments | When prompting or fine-tuning helps | Model/version tracking, data quality, reproducibility, rollback criteria |
| 6. Tool-using workflows | Function calling, typed tools, state machines, human approval steps | Tool use, planning, state, workflow orchestration | Least privilege, timeouts, idempotency, state persistence, audit trails |
| 7. Agents | Bounded agent loops, memory experiments, routing, multi-agent patterns | Autonomy, coordination, memory limits | Stop conditions, action validation, permissions, observability, human controls |
| 8. Serving and operations | Small API or CLI, background ingestion, deployment exercises | Interfaces, concurrency, scaling | Health checks, rate limits, privacy, monitoring, cost budgets, incident-friendly logs |

Phases are a guide, not a requirement to use a particular framework. Start with the simplest implementation that answers the question, then compare it with a more capable approach using the same evaluation set.

## Current structure

```text
src/ai_playground/
├── core/       # Shared configuration, schemas, and building blocks
├── rag/        # Retrieval-augmented generation projects
├── workflows/  # Composed, stateful AI workflows
└── agentic_ai/ # Tool-using and agent experiments
models/         # Locally downloaded model files
notebooks/      # Exploratory analysis and prototypes
```

## Setup

This project uses [uv](https://docs.astral.sh/uv/). Install dependencies with:

```bash
uv sync
```

Copy `.env.example` to `.env` and add credentials for services you use. Keep secrets out of source control. Models configured for local download are stored under `models/` on first use.

## Engineering principles

- Keep provider-specific code behind small interfaces so experiments can swap providers.
- Make model, retrieval, and workflow choices explicit and configurable.
- Validate at boundaries; do not trust model output or retrieved content as instructions.
- Measure quality, latency, and cost before adding complexity.
- Prefer observable, bounded workflows over open-ended autonomous loops.
- Document what an experiment demonstrates and what it does not establish.

# AI Playground

A hands-on workspace for learning AI by building small, reusable systems. The goal is to understand the ideas behind each technique and practice the engineering needed to make it reliable, observable, secure, and useful outside a notebook.

## How to use this repository

Build foundational components in `src/ai_playground/core/` and use `src/ai_playground/llmkit/` for model-provider integrations and resilient model calls. Compose both into focused experiments under `rag/`, `workflows/`, or `agentic_ai/`. Keep experiments small enough to compare approaches, but give reusable components clear interfaces and sensible defaults. Use notebooks for exploration; move stable logic into the package.

For each project, aim to capture:

- The problem, intended users, and constraints.
- A baseline and a measurable definition of success.
- Configuration and secrets handling that work across environments.
- Input validation, useful errors, and safe failure behavior.
- Evaluation data and repeatable comparisons.
- Logs, traces, latency, and cost where relevant.
- A short explanation of tradeoffs and known limitations.

## Documentation

- [PRD](docs/PRD.md): target users, goals, and scope.
- [Architecture](docs/ARCHITECTURE.md): flows and tech stack.
- [Tasks](docs/TASKS.md): the current task list.
- [Memory](docs/MEMORY.md): completed tasks and decisions taken.
- [Decisions](docs/DECISIONS.md): the full reasoning behind design decisions and fixes.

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
|-- core/       # Shared configuration, embeddings, logging, and utilities
|-- llmkit/     # Provider-neutral async model clients and resilience wrappers
|-- rag/        # Retrieval-augmented generation projects
|-- workflows/  # Composed, stateful AI workflows
`-- agentic_ai/ # Tool-using and agent experiments
examples/       # Small runnable scripts for each finished component
data/           # Downloaded datasets and local caches (not committed)
models/         # Locally downloaded model files
notebooks/      # Exploratory analysis and prototypes
tests/          # pytest suite; runs offline with the fake provider
```
## Setup

This project uses [uv](https://docs.astral.sh/uv/). Install dependencies with:

```bash
uv sync
```

Copy `.env.example` to `.env` and add credentials for services you use. Keep secrets out of source control. Models configured for local download are stored under `models/` on first use.

### Model calls with `llmkit`

`core` contains provider-independent foundations such as settings, seeding, embeddings, and structured logging. Model API calls live in `ai_playground.llmkit`, which provides a provider-neutral async interface, OpenAI and Anthropic adapters, normalized errors, streaming, token counting, and composable retry, fallback, caching, and logging clients. The included fake provider supports local examples without network access or credentials. Provider SDKs are imported when their clients are constructed.

Configure a provider with `ProviderConfig`; credentials can be passed directly or read from `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`. Here is a minimal async example:

```python
import asyncio

from ai_playground.llmkit import ChatRequest, Message, ProviderConfig, create_client


async def main() -> None:
    config = ProviderConfig(provider="openai", model="gpt-4o-mini")
    async with create_client(config) as client:
        response = await client.chat(
            ChatRequest(messages=[Message(role="user", content="Explain vector search briefly.")])
        )
        print(response.text)


asyncio.run(main())
```

Wrap clients with `RetryingClient` for bounded retries, `FallbackClient` to try providers in order, `CachingClient` to reuse responses, and `LoggingClient` for one structured log event per call. See [the architecture document](docs/ARCHITECTURE.md) for supported behavior and current limitations.

`examples/phase0_foundations.py` runs these together. It works offline with the fake provider, or with Gemini through its OpenAI-compatible endpoint:

```bash
uv run python examples/phase0_foundations.py --pretty
uv run --env-file .env python examples/phase0_foundations.py --provider gemini
```

## Engineering principles

- Keep provider-specific code behind small interfaces so experiments can swap providers.
- Make model, retrieval, and workflow choices explicit and configurable.
- Validate at boundaries; do not trust model output or retrieved content as instructions.
- Measure quality, latency, and cost before adding complexity.
- Prefer observable, bounded workflows over open-ended autonomous loops.
- Document what an experiment demonstrates and what it does not establish.

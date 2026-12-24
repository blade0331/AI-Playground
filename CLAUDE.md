# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

This repository is a learning workspace for AI systems. The goal is to learn concepts by implementing and comparing working systems, while building reusable components with production-minded interfaces and behavior. Keep the work understandable for a learner: explain important tradeoffs and avoid adding complexity without a clear reason.

## Commands

Uses [uv](https://docs.astral.sh/uv/) with Python 3.12+. Python is installed through uv and bare `python` is not on PATH, so always use `uv run python ...`.

```bash
uv sync                              # install; pulls CUDA 12.8 torch wheels on Windows/Linux (large)
uv run ai-playground                 # console entry point (currently a placeholder greeting)
uv run --env-file .env python x.py   # run a script with provider keys loaded (see Configuration)
uv add anthropic                     # required before using the Anthropic adapter; not a declared dependency
uv run pytest                        # all tests
uv run pytest tests/test_resilience.py::test_retries_are_bounded   # a single test
uv run python examples/phase0_foundations.py --pretty   # Phase 0 example, offline
uv run python examples/phase1_compare_retrievers.py --mlflow     # compare retrievers and save the runs
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db    # browse saved runs
```

Tests use pytest; CI, linting, and type checking are deliberately deferred. Strict `xfail` tests mark known gaps: remove the marker when fixing one. To exercise model-call code without network or keys, use the `fake` provider (below).

## Project layout

- `src/ai_playground/core/`: shared foundations such as configuration, seeding, embeddings (`Embedder` protocol), and logging setup.
- `src/ai_playground/llmkit/`: provider-neutral async model clients and resilience wrappers. Model API calls belong here, not in `core/`.
- `src/ai_playground/rag/`: retrieval and RAG experiments.
- `src/ai_playground/workflows/`: composed and stateful workflows.
- `src/ai_playground/agentic_ai/`: tool-using and agent experiments.
- `examples/`: small runnable scripts that serve as the usage example for finished roadmap items.
- `notebooks/`: exploration and prototypes; move reusable logic into the package.
- `data/`: downloaded datasets (`data/raw/`) and local caches. Gitignored.
- `models/`: downloaded local model files. Do not commit model weights.

`core/` and `llmkit/` hold working code, and `rag/` has dataset loading, metrics, the `Retriever` protocol, and an evaluation runner. The user writes the Phase 1 retrievers (BM25, dense, hybrid, FAISS) themselves: review and answer questions, but do not implement them unless asked. `workflows/` and `agentic_ai/` are still empty packages.

## Architecture

### llmkit

Everything implements the `ModelClient` ABC (`base.py`): async `chat()`, `stream()` (an async generator), `count_tokens()`, and `aclose()`. Callers build clients with `create_client(ProviderConfig(...))`.

- **Registration**: `@register_provider("name")` adds an adapter to the registry in `factory.py`. Built-ins register as a side effect of `providers/__init__.py` importing them, so a new adapter module must be added to that import. External packages can register through the `llmkit.providers` entry-point group.
- **Lazy SDK imports**: adapters import their SDK inside `__init__`, so a missing SDK only fails (with `ConfigurationError`) when that provider is constructed.
- **Errors**: adapters translate SDK exceptions into the taxonomy in `errors.py` via `providers/_errors.py`. The `TRANSIENT` tuple alone decides what is retried or failed over.
- **Resilience**: `RetryingClient` and `FallbackClient` are themselves `ModelClient`s, so they nest. SDK clients are created with `max_retries=0` so retries happen only in the wrapper. Streams are retried or failed over only before the first event.
- **Wrapper order**: `CachingClient` and `LoggingClient` are `ModelClient`s too. Stack them as `LoggingClient(CachingClient(RetryingClient(...)))`: logging outermost sees cache hits and end-to-end latency, and a cache hit never waits on backoff. Every wrapper copies `provider` and `model` from its inner client and delegates `count_tokens`.
- **Token counting**: `count_tokens()` returns a `TokenCount` whose `source` is `api`, `tokenizer`, or `estimate`. OpenAI-compatible servers behind `base_url` (Gemini, Ollama) get the estimate, because an OpenAI tokenizer would give a wrong number that looks exact.
- **Cache key**: SHA-256 over provider, model, messages, sampling settings, `extra`, and a `namespace`; `metadata` is excluded. Bump `KEY_SCHEMA_VERSION` in `cache.py` when the key payload or stored format changes.
- **Logging**: library modules log with `logging.getLogger(__name__)` and fields in `extra`, and never configure handlers. Applications call `core.logs.configure_logging()`. Prompt and completion text are logged only with `LoggingClient(log_content=True)`.
- **Fake provider**: `ProviderConfig(provider="fake", model="x", options={...})` echoes the last user message. The options `reply`, `fail_with` (an `LLMError` instance), and `fail_times` script replies and failures; requests are recorded in `client.calls`. Its token counts are whitespace words, so `count_tokens()` matches its reported usage exactly.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the call flow, log events, and current limitations.

### Types and interfaces

- `llmkit/types.py` is the only home of the chat request and response types. The duplicate Pydantic versions in `core/schemas.py` were removed (see [docs/DECISIONS.md](docs/DECISIONS.md)); validate external input at the boundary that receives it, not with a second set of chat types.
- Retrieval code depends on the `core.embedding.Embedder` protocol (`model_name`, `embedding_dim`, `embed(texts) -> float32 ndarray`), not on `TransformerEmbeddings`, so an API-backed embedder can replace it.
- Wrapper `stream()` implementations iterate their inner stream inside `contextlib.aclosing`, so stopping early closes the provider stream immediately. New wrappers must do the same; `tests/test_stream_cleanup.py` checks every wrapper.
- Record design decisions and notable fixes in [docs/DECISIONS.md](docs/DECISIONS.md) using its template, and add a one-line entry to [docs/MEMORY.md](docs/MEMORY.md).

### Configuration

Two independent mechanisms:

- `core.config.Settings` reads `AI_PLAYGROUND_*` variables and the `.env` file in the working directory. `get_settings()` is cached; call `get_settings.cache_clear()` after changing the environment.
- `llmkit.ProviderConfig` reads `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` from `os.environ` only. It does **not** load `.env`, so use `uv run --env-file .env` or pass `api_key`. Gemini runs through the `openai` provider with its OpenAI-compatible `base_url`; pass the key with `api_key` or `api_key_env="GEMINI_API_KEY"` in a config dict.

`TransformerEmbeddings` downloads its model to the repository's `models/` on first use. It does not read `Settings.models_dir`; pass `models_dir` explicitly to override the location.

## Implementation conventions

- Prefer small, typed, composable modules with clear inputs, outputs, and errors.
- Keep provider-specific integrations behind replaceable interfaces where practical.
- Make model and workflow choices configurable; avoid embedding machine-specific paths or secrets in code.
- Validate inputs and treat model output and retrieved content as untrusted data.
- Bound retries, timeouts, tool permissions, agent loops, and resource use.
- Include evaluation and observability in AI workflows: quality, latency, and cost should be measurable where relevant.
- Compare approaches against a baseline before adding complexity. Explain meaningful limitations and tradeoffs.
- Use notebooks for investigation, not as the only home for reusable behavior.
- Update `README.md` when the roadmap, setup, or repository structure changes.
- Keep dependencies and `uv.lock` synchronized when changing `pyproject.toml` dependencies.

## Learning approach

Prefer framework-neutral implementations for foundational concepts, then use a framework when evaluating its tradeoffs is part of the learning goal. Favor bounded, inspectable workflows and explicit human review for consequential actions.

The user already knows how these systems work at a high level and is here for depth, specifically how industry production projects are built:

- Skip introductory explanations. Focus on failure modes, design alternatives, and why production systems choose one over another.
- When reviewing, separate "works" from "production standard", and back claims with a runnable check where possible.
- Say when a production practice is overkill at this repository's scale, and what would make it worthwhile.
- Treat a roadmap item as done only when its behavior, including failure paths, is covered by tests and a small usage example exists.

## Project documents

Keep `docs/` to these files; do not add others without being asked.

- [docs/PRD.md](docs/PRD.md): target users, goals, and scope.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): flows and tech stack. Update it when either changes.
- [docs/TASKS.md](docs/TASKS.md): the task list for the current and upcoming phases. Check tasks off as they are completed.
- [docs/MEMORY.md](docs/MEMORY.md): completed tasks and decisions taken. Add an entry when a task is finished or a decision is made.
- [docs/DECISIONS.md](docs/DECISIONS.md): full decision records.

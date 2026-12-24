# Architecture

How the system fits together and what it is built with. The reasons behind these choices are in [DECISIONS.md](DECISIONS.md).

## Components

| Package | Responsibility | Status |
|---|---|---|
| `core/` | Settings, seeding, embeddings (`Embedder` protocol), logging setup | Working |
| `llmkit/` | Provider adapters, chat types, and model-call behavior | Working |
| `rag/` | Retrieval and RAG | Dataset loading, metrics, retriever interface, and evaluation working; real retrievers next |
| `workflows/` | Composed, stateful workflows | Empty |
| `agentic_ai/` | Tool-using agents | Empty |

All packages are under `src/ai_playground/`. `core/` never makes model API calls; those belong in `llmkit/`.

## Model call flow

Every provider and wrapper implements the async `ModelClient` interface (`chat`, `stream`, `count_tokens`, `aclose`), so wrappers can be stacked:

```mermaid
flowchart LR
    App[Caller] --> Log[LoggingClient]
    Log --> Cache[CachingClient]
    Cache <--> Store[(Memory or SQLite)]
    Cache -->|miss| Fallback[FallbackClient]
    Fallback --> RetryA[RetryingClient A] --> A[Provider A]
    Fallback -->|transient error| RetryB[RetryingClient B] --> B[Provider B]
```

Logging is outermost so it sees cache hits and end-to-end latency. The cache sits outside retries so a hit never waits on backoff. Fallback is optional.

```python
client = LoggingClient(CachingClient(
    RetryingClient(create_client(config)),
    SQLiteStore("data/cache/llm_cache.sqlite"),
    namespace="rag-prompt-v1",
))
```

### Behavior to know

- **Errors:** adapters translate SDK exceptions into the types in `llmkit/errors.py`. Only transient errors are retried or failed over, and streams only before their first event.
- **Token counts:** each count is labeled `api` (Anthropic), `tokenizer` (OpenAI, fake), or `estimate` (OpenAI-compatible servers such as Gemini and Ollama). Leave more budget headroom for estimates. Counting does not enforce context limits.
- **Cache key:** a SHA-256 over the key schema version, operation, namespace, provider, model, messages, sampling settings, and `extra`. `metadata` and `base_url` are excluded, so give two servers with the same model name different namespaces.
- **Cache contents:** only complete, non-empty answers are stored, unencrypted. Matching is exact, sampled output is replayed even at `temperature > 0`, and concurrent identical misses each call the provider. Invalidate by changing the namespace, setting a TTL, or clearing the store.
- **Logs:** prompt and completion text is logged only with `log_content=True`. To compute cost from logs, leave out events with `cached: true`.

### Log events

| Event | Level | Main fields |
|---|---|---|
| `llm.call` | INFO, ERROR on failure | provider, model, status, latency_ms, ttft_ms, tokens, finish_reason, cached, metadata |
| `llm.retry` | WARNING | attempt, max_attempts, delay_s, error_type |
| `llm.fallback` | WARNING | failed_provider, failed_model, error_type |
| `llm.cache_hit`, `llm.cache_miss` | DEBUG | key prefix |
| `llm.cache_bypass` | WARNING | reason (`extra` cannot be serialized) |
| `embedding.loaded`, `embedding.download` | INFO | model, path or device, dim, load_ms |
| `embedding.encode` | DEBUG | model, count, latency_ms |

### Known limitations

- Reasoning models count hidden thinking against `max_tokens`, so a tight limit can return an empty answer with `finish_reason="length"`.
- Gemini's OpenAI-compatible endpoint leaves thinking tokens out of reported output, so `usage` understates cost.
- `ChatRequest.extra` passes provider-specific arguments through, which reduces portability.

## Retrieval flow (Phase 1, in progress)

Loading (`rag/datasets.py`), metrics (`rag/metrics.py`), and the evaluation runner (`rag/evaluation.py`) exist. Retrievers plug in through the `Retriever` protocol (`rag/retrieval.py`); so far only a word-overlap floor does. The indexes and fusion below are planned.

```mermaid
flowchart LR
    Raw[data/raw] --> Load[Load, clean, validate]
    Load --> BM25[BM25 index]
    Load --> Dense[Dense index in DuckDB via Embedder]
    Query[Queries] --> BM25
    Query --> Dense
    BM25 --> Fusion[Hybrid fusion]
    Dense --> Fusion
    BM25 --> Eval[Relevance and latency]
    Dense --> Eval
    Fusion --> Eval
    Qrels[Qrels] --> Eval
```

DuckDB will store vectors, text, and metadata, and dense search will be exact by default. FAISS will be used to compare approximate indexes against it (see [ADR-0013](DECISIONS.md#adr-0013-duckdb-for-vector-storage-faiss-for-approximate-search)). Indexes will record the corpus hash, embedding model, and build settings, and refuse to load on a mismatch.

## Configuration

- `core.config.Settings` reads `AI_PLAYGROUND_*` variables and `.env`.
- `llmkit.ProviderConfig` reads provider keys from the process environment only. Use `uv run --env-file .env`, or pass `api_key`.

## Tech stack

| Area | Choice |
|---|---|
| Language and packaging | Python 3.12+, uv |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2` by default) on PyTorch, CUDA 12.8 wheels on Windows and Linux |
| Model providers | OpenAI SDK, also used for Gemini and other compatible servers; Anthropic SDK (optional install); offline `fake` provider |
| Token counting | tiktoken, Anthropic count API, or a labeled estimate |
| Data | NumPy, pandas, PyArrow (Parquet) |
| Vector storage and search (Phase 1, planned) | DuckDB for storage and exact search; FAISS (CPU) for approximate search |
| Validation and settings | Pydantic settings; dataclasses for chat types |
| Cache storage | In-memory LRU or SQLite |
| Logging | Standard library `logging`, JSON lines |
| Experiment tracking | MLflow with a local SQLite file, `data/mlflow.db` (dev dependency) |
| Tests | pytest |

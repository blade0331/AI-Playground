# Architecture Decision Records

Each record captures one design decision or notable fix: the forces behind it, what was rejected, and what would make us revisit it. Records are append-only. When a decision changes, add a new record that supersedes the old one and update the old record's status; do not rewrite history.

## Template

```markdown
## ADR-NNNN: <short title>

- **Status:** Proposed | Accepted | Superseded by ADR-NNNN
- **Date:** YYYY-MM-DD
- **Kind:** Decision | Fix

**Context.** The problem and the forces at play. For a fix: the failure, how it was found, and its impact.

**Decision.** What we do now, stated so it can be checked against the code.

**Alternatives considered.** Each rejected option and why it lost.

**Consequences.** What gets easier, what gets harder, what we now owe.

**Revisit when.** The concrete signal that would reopen this.

**Evidence.** Code and tests that enforce or demonstrate it.
```

## Index

| ADR | Title | Kind |
|---|---|---|
| [0001](#adr-0001-token-counts-carry-their-provenance) | Token counts carry their provenance | Decision |
| [0002](#adr-0002-gemini-through-the-openai-compatible-adapter) | Gemini through the OpenAI-compatible adapter | Decision |
| [0003](#adr-0003-exact-match-response-cache-with-explicit-keys) | Exact-match response cache with explicit keys | Decision |
| [0004](#adr-0004-cache-only-complete-non-empty-answers) | Cache only complete, non-empty answers | Fix |
| [0005](#adr-0005-wrapper-stacking-order) | Wrapper stacking order | Decision |
| [0006](#adr-0006-structured-logging-on-the-standard-library-content-off-by-default) | Structured logging on the standard library, content off by default | Decision |
| [0007](#adr-0007-embedder-protocol-before-dense-retrieval) | `Embedder` protocol before dense retrieval | Decision |
| [0008](#adr-0008-one-set-of-chat-types-remove-coreschemas) | One set of chat types: remove `core.schemas` | Decision |
| [0009](#adr-0009-wrappers-close-the-inner-stream-on-early-exit) | Wrappers close the inner stream on early exit | Fix |
| [0010](#adr-0010-separate-cache-entries-for-chat-and-stream) | Separate cache entries for chat and stream | Fix |
| [0011](#adr-0011-any-unserializable-extra-bypasses-the-cache) | Any unserializable `extra` bypasses the cache | Fix |
| [0012](#adr-0012-logs-name-the-provider-that-answered) | Logs name the provider that answered | Fix |
| [0013](#adr-0013-duckdb-for-vector-storage-faiss-for-approximate-search) | DuckDB for vector storage, FAISS for approximate search | Decision |
| [0014](#adr-0014-strict-dataset-loading-and-fixed-metric-conventions) | Strict dataset loading and fixed metric conventions | Decision |
| [0015](#adr-0015-retriever-interface-covers-search-only) | Retriever interface covers search only | Decision |
| [0016](#adr-0016-mlflow-for-local-experiment-tracking) | MLflow for local experiment tracking | Decision |

---

## ADR-0001: Token counts carry their provenance

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** Phase 0 needs prompt token counts before sending, for context budgets and cost estimates. Providers differ: OpenAI publishes its tokenizer (tiktoken), Anthropic exposes only a count API, and OpenAI-compatible servers (Gemini, Ollama, vLLM) use their own tokenizers. A bare integer hides how much it can be trusted; a live Gemini run showed an estimate of 35 against 60 reported tokens.

**Decision.** `ModelClient.count_tokens()` returns `TokenCount(input_tokens, source)` with `source` in `tokenizer | api | estimate`. OpenAI's official API uses tiktoken (unknown model names fall back to `o200k_base`); anything behind `base_url` gets the character estimate; Anthropic calls its count endpoint and raises normalized `LLMError`s; the base class provides the estimate.

**Alternatives considered.**
- *tiktoken for every OpenAI-compatible server:* rejected; a wrong number that looks exact is worse than a labeled estimate.
- *Return only an int:* rejected; callers cannot size budget headroom without knowing the error bars.
- *Gemini's native count API via `google-genai`:* deferred; it means a Gemini adapter, not a counting change.

**Consequences.** Budget checks must leave more headroom for `estimate`. Exact counts after a call come from `response.usage`. Context-limit enforcement stays with the caller.

**Revisit when.** A native Gemini adapter is added, or budget overruns show the estimate is too loose.

**Evidence.** `llmkit/types.py` (`TokenCount`, `estimate_tokens`), `providers/openai.py` (`_encoding`), `providers/anthropic.py`; `tests/test_tokens.py`.

---

## ADR-0002: Gemini through the OpenAI-compatible adapter

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** The available key is for Gemini. Google offers an OpenAI-compatible endpoint, and the OpenAI adapter already accepts `base_url`.

**Decision.** Use `provider="openai"` with `base_url=https://generativelanguage.googleapis.com/v1beta/openai/` and `api_key_env="GEMINI_API_KEY"`. No Gemini-specific adapter.

**Alternatives considered.**
- *Native adapter on `google-genai`:* more features (exact token counts, thinking budgets), but more code before it is needed.

**Consequences.** Some parameters are unsupported by the compatibility layer. Reasoning models count hidden thinking against `max_tokens` and leave it out of reported output tokens, so `usage` understates cost (found live: an empty answer with `finish_reason="length"`; see ADR-0004). Live runs also showed free-tier capacity errors (503), which the retry wrapper handled as designed.

**Revisit when.** We need thinking-budget control, exact Gemini token counts, or accurate reasoning-token cost.

**Evidence.** `examples/phase0_foundations.py --provider gemini`.

---

## ADR-0003: Exact-match response cache with explicit keys

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** Phase 3 evaluation reruns the same prompts many times; paying and waiting for identical calls wastes money and makes results drift.

**Decision.** `CachingClient` keys on a SHA-256 over canonical JSON of: key schema version, operation, namespace, provider, model, messages, temperature, max_tokens, stop, and `extra`. `metadata` is excluded because it never reaches the provider. Invalidate by changing `namespace` (prompt or model behavior changed), by `ttl_seconds` (answers go stale), or by clearing the store. Storage is pluggable through an async `CacheStore` protocol: bounded `InMemoryStore` (LRU) or persistent `SQLiteStore`.

**Alternatives considered.**
- *Semantic cache (embedding similarity):* more hits, but can answer a slightly different question; unsafe without its own evaluation.
- *Key on the raw request object or `repr`:* unstable across versions and includes fields that do not affect output.
- *Directory of JSON files:* no atomic writes or concurrent-reader safety; SQLite gives both in one file.
- *Cache only `temperature == 0`:* rejected; eval reruns want sampled outputs frozen too. Documented as the main tradeoff.

**Consequences.** Sampled outputs are replayed, so this cache belongs where repeatability is the goal, not where users expect variety. The SQLite file stores prompts in plain text (kept under gitignored `data/`). Concurrent identical misses each call the provider. `base_url` is not in the key, so two servers that serve the same model name need different namespaces.

**Revisit when.** Several workers share a cache (add request coalescing), the cache moves to a shared service (Redis store, encryption), or the file grows enough to need expiry sweeps.

**Evidence.** `llmkit/cache.py`; `tests/test_cache.py`.

---

## ADR-0004: Cache only complete, non-empty answers

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Fix

**Context.** The first live Gemini run (`gemini-4-hydrogen`, `max_tokens=200`) returned empty text with `finish_reason="length"`: the reasoning model spent its whole budget on hidden thinking. The cache accepted `length` as cacheable and replayed the empty answer on the next call. That is cache poisoning: a useless response served until it expires.

**Decision.** Store only successful responses with `finish_reason` in `{stop, length}` **and** non-empty text. Errors, `other` (content filters, tool calls), empty answers, and streams that did not complete are never stored. The example's budget was raised to 2048 tokens.

**Alternatives considered.**
- *Cache only `stop`:* also drops legitimate truncated answers whose `max_tokens` is part of the key and therefore reproducible.
- *Leave it to the caller to clear bad entries:* poisoning is silent; the cache must refuse it.

**Consequences.** An empty answer is retried on every call until the budget is fixed, which surfaces the problem instead of hiding it.

**Revisit when.** Tool calls get first-class support (Phase 6) and need their own caching rule.

**Evidence.** `CachingClient._store`; `tests/test_cache.py::test_empty_completion_is_not_cached`, `test_filtered_or_unusual_finishes_are_not_cached`, `test_failed_stream_is_not_cached`, `test_abandoned_stream_is_not_cached`.

---

## ADR-0005: Wrapper stacking order

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** Retry, fallback, cache, and logging are all `ModelClient` wrappers, so they compose in any order, and the order changes behavior.

**Decision.** Recommended stack: `LoggingClient(CachingClient(FallbackClient([RetryingClient(a), RetryingClient(b)])))`, or without fallback `LoggingClient(CachingClient(RetryingClient(x)))`. Every wrapper copies `provider` and `model` from its inner client and delegates `count_tokens`.

**Alternatives considered.**
- *Logging inside the cache:* hides cache hits from logs and cost accounting.
- *Cache inside retries:* works, but each retry repeats the lookup and a hit can sit behind backoff.
- *Middleware pipeline object instead of nesting:* more machinery for four wrappers.

**Consequences.** Latency in `llm.call` is end to end, including retries. Individual retries and failovers are logged by their own wrappers.

**Revisit when.** Per-call hooks multiply (tracing, budgets, rate limits) and nesting becomes hard to read.

**Evidence.** `examples/phase0_foundations.py`; `tests/test_logging.py::test_cache_hits_are_visible_when_logging_is_outermost`.

---

## ADR-0006: Structured logging on the standard library, content off by default

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** Phase 0 requires structured logs for model calls and shared components; later phases need latency, token, and cache data per run.

**Decision.** Library code logs with `logging.getLogger(__name__)` and fields in `extra`. `core.logs.configure_logging()` attaches a JSON-lines (or key=value) formatter to the `ai_playground` logger only. `LoggingClient` emits one `llm.call` per call; retries, fallbacks, cache hits, and embedding loads have their own events. Prompt and completion text are logged only with `log_content=True`; `ChatRequest.metadata` carries run or request ids into logs.

**Alternatives considered.**
- *structlog:* nicer context binding, but a dependency that the standard library makes unnecessary at this scale.
- *OpenTelemetry:* traces and backend export, overkill until there is a backend.
- *Log content by default:* logs outlive and travel further than the data; leaking user data is a worse failure than missing text.
- *Configure the root logger:* would override third-party libraries' logging.

**Consequences.** Cost is not logged (needs a price table); compute it from token fields and leave out `cached: true` events. Retry, fallback, and cache events do not yet carry request `metadata`.

**Revisit when.** Phase 3 needs run ids on every event (add a contextvar), or logs ship to a backend (OpenTelemetry).

**Evidence.** `core/logs.py`, `llmkit/observability.py`; `tests/test_logging.py`.

---

## ADR-0007: `Embedder` protocol before dense retrieval

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** The Phase 0 review found `TransformerEmbeddings` was a concrete class with no shared interface. Phase 1 dense retrieval would couple to it, and moving to API embeddings later would change every caller.

**Decision.** Add a `runtime_checkable` `Embedder` protocol in `core/embedding.py`: `model_name`, `embedding_dim`, and `embed(texts) -> float32 ndarray [n, dim]`. `TransformerEmbeddings` implements it via a new `embed()` method; its existing `encode()` is unchanged. Retrieval code depends on `Embedder`.

**Alternatives considered.**
- *Abstract base class:* forces inheritance on third-party or API-backed embedders; a structural protocol does not.
- *Wait until an API embedder exists:* cheap now, an interface change across retrieval code later.

**Consequences.** `model_name` must be stored with every index: vectors from different models are not comparable.

**Revisit when.** Embedding needs async or batched remote calls (add an async variant), or multimodal inputs.

**Evidence.** `core/embedding.py`; `tests/test_embedding.py`.

---

## ADR-0008: One set of chat types: remove `core.schemas`

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Decision

**Context.** `core/schemas.py` (Pydantic) and `llmkit/types.py` (dataclasses) both defined `ChatRequest` and `ChatResponse` with different field names and no conversion. Only `core/__init__.py` re-exported the Pydantic versions; nothing used them. Phase 2 code would otherwise have to pick one.

**Decision.** Delete `core/schemas.py`. `llmkit.types` is the only definition of chat types. Validate external input (API payloads, config files) at the boundary that receives it.

**Alternatives considered.**
- *Make the Pydantic models a validation layer that converts to llmkit types:* worthwhile once there is an external boundary (Phase 8 serving), not before.
- *Switch llmkit to Pydantic:* adds validation overhead to every internal call for no current benefit.

**Consequences.** `ai_playground.core` no longer exports `ChatMessage`, `ChatRequest`, `ChatResponse`, `MessageRole`, or `TokenUsage`. Nothing in the repo imported them.

**Revisit when.** Phase 8 exposes an HTTP API and needs request validation.

**Evidence.** `git log` for the removal; `uv run pytest`.

---

## ADR-0009: Wrappers close the inner stream on early exit

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Fix

**Context.** Found by the Phase 0 review and reproduced: when a consumer stopped reading a stream from `LoggingClient`, `CachingClient`, or `RetryingClient` and closed it, the inner generator's cleanup did not run until garbage collection. A real provider stream would keep its HTTP connection checked out of the pool in the meantime.

**Decision.** Every wrapper's `stream()` iterates its inner stream inside `contextlib.aclosing(...)`. New wrappers must do the same.

**Alternatives considered.**
- *Rely on garbage collection:* timing is unpredictable, and leaked connections only show up under load.
- *Manual `try/finally: await inner.aclose()`:* equivalent but easier to get wrong.

**Consequences.** Closing the outermost stream closes the provider stream right away.

**Revisit when.** Never for this rule; extend the test to each new wrapper.

**Evidence.** `tests/test_stream_cleanup.py` (each wrapper and the full stack).

---

## ADR-0010: Separate cache entries for chat and stream

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Fix

**Context.** Found by the review and reproduced: chat and stream shared one cache key. A stream with no usage event (e.g. OpenAI with `include_usage=False`) was stored with `Usage(0, 0)`, so a later chat hit reported 0 tokens, which breaks cost accounting. Text could also differ slightly from a direct chat response.

**Decision.** `op` (`chat` or `stream`) is part of the cache key. `KEY_SCHEMA_VERSION` went from 1 to 2, so entries written before the change are ignored.

**Alternatives considered.**
- *Share entries, but skip storing streams without usage:* keeps sharing but still mixes two response shapes in one entry.
- *Make stream adapters always report usage:* not every OpenAI-compatible server supports it.

**Consequences.** A chat call and a stream call of the same prompt each pay once.

**Revisit when.** Stream adapters reliably report usage and identical text.

**Evidence.** `tests/test_cache.py::test_stream_and_chat_keep_separate_entries`.

---

## ADR-0011: Any unserializable `extra` bypasses the cache

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Fix

**Context.** Found by the review and reproduced: a circular `extra` made `json.dumps` raise `ValueError`, which the cache did not catch (it caught only `TypeError`), so the call crashed instead of bypassing the cache.

**Decision.** Catch `TypeError` and `ValueError` when building the key; bypass the cache and log `llm.cache_bypass`.

**Alternatives considered.**
- *Fail the call:* a caching layer must never make a call fail that would succeed without it.

**Consequences.** Requests with exotic `extra` values are never cached; the log event makes that visible.

**Revisit when.** Phase 5 adds a typed `response_format` field, which should be serializable by design.

**Evidence.** `tests/test_cache.py::test_unserializable_extra_bypasses_the_cache[circular]`.

---

## ADR-0012: Logs name the provider that answered

- **Status:** Accepted
- **Date:** 2026-12-22
- **Kind:** Fix

**Context.** Found by the review and reproduced: `LoggingClient(FallbackClient(...))` logged `provider=fallback(...)` and a joined model list even when the backup answered, so cost and incident analysis would charge the wrong provider.

**Decision.** A successful `chat` logs `response.provider` and `response.model`. Failed calls and streams, which carry no provider information, log the wrapper's names.

**Alternatives considered.**
- *Put a `LoggingClient` inside each fallback branch:* duplicates events and loses end-to-end latency.

**Consequences.** Streams under fallback still name the composite provider; the `llm.fallback` event shows which client failed.

**Revisit when.** `StreamEvent` gains provider or model fields.

**Evidence.** `tests/test_logging.py::test_logs_name_the_provider_that_actually_answered`.

---

## ADR-0013: DuckDB for vector storage, FAISS for approximate search

- **Status:** Accepted
- **Date:** 2026-12-24
- **Kind:** Decision

**Context.** Phase 1 needs somewhere to keep vectors with their text and metadata, and a way to learn approximate search. The corpus is small (5,183 SciFact documents), so scale does not force the choice. A one-off check on SciFact with MiniLM embeddings and 200 queries, on the development machine, gave:

| Search | Median latency | Top-10 overlap with exact |
|---|---|---|
| NumPy, exact | 0.28 ms | baseline |
| FAISS flat, exact | 0.22 ms | 100% |
| FAISS HNSW (M=32, default search settings) | 0.04 ms | 95.7% |
| DuckDB, exact | 4.98 ms | 100% |
| DuckDB HNSW (default settings) | 1.71 ms | 99.1% |

The HNSW settings were not matched, so these rows do not rank the two engines.

**Decision.** Store vectors, text, and metadata in DuckDB and search them exactly. Use FAISS (`faiss-cpu`) to study approximate indexes. Keep exact NumPy search as the relevance baseline. Retrieval code depends on a small retriever interface, not on either library.

**Alternatives considered.**
- *Chroma:* adds 46 packages, against 1 each for DuckDB and FAISS.
- *LanceDB, sqlite-vec:* light and workable, but add little here beyond DuckDB; not benchmarked.
- *Qdrant:* closer to production, but HNSW needs a running server. Reconsider in Phase 8.
- *DuckDB HNSW on disk:* DuckDB marks persistence as experimental and disables it by default.
- *NumPy only:* fast enough, but teaches nothing about storage, filtering, or approximate search.

**Consequences.** Two search libraries to keep in sync: a FAISS index holds only vectors, so row ids must map back to DuckDB, and an index must be rebuilt when its data changes. Both run in process, so neither serves concurrent users.

**Revisit when.** Exact search misses a latency target, vectors no longer fit in memory, or several processes need to write (Phase 8).

**Evidence.** The measurements above. The Phase 1 retrieval tasks will add repeatable benchmarks and tests.

---

## ADR-0014: Strict dataset loading and fixed metric conventions

- **Status:** Accepted
- **Date:** 2026-12-24
- **Kind:** Decision

**Context.** Every Phase 1 comparison depends on the dataset and metrics. Mistakes here do not crash; they shift scores. SciFact also stores the gold document ids in its query metadata, so passing that through could leak answers to a retriever.

**Decision.**
- *Loading:* any malformed row, duplicate id, or dangling judgment raises `DatasetError` with the file and line. Query metadata is dropped. `split` has no default.
- *Cleanup:* decode HTML entities, remove invisible characters, replace control characters, collapse whitespace, and normalize to NFC. Lowercasing and stemming belong to each retriever's tokenizer.
- *Metrics:* means cover every judged query, with missing ones scored 0. Precision divides by K. MRR is cut off at K. nDCG uses linear gain. Equal scores are ordered by ascending document id.

**Alternatives considered.**
- *Skip bad rows with a warning:* scores would change without anyone noticing.
- *NFKC normalization:* turns "10⁵" into "105", which changes the meaning of scientific text.
- *Average only over returned queries:* rewards a retriever for returning nothing on hard queries.
- *Use `pytrec_eval` directly:* a compiled dependency for a few short formulas that are part of what this phase teaches. It served as a one-off check instead.

**Consequences.** Datasets with known dangling judgments will not load until a deliberate exception is added. Ties can order differently from `trec_eval`, which breaks them by descending id.

**Revisit when.** A dataset has queries with no relevant document, or needs exponential gain for graded judgments.

**Evidence.** `rag/datasets.py`, `rag/metrics.py`; `tests/test_datasets.py`, `tests/test_metrics.py`. Recall, precision, MRR, and nDCG matched `pytrec_eval` within 1e-15 on 300 random graded queries without ties.

---

## ADR-0015: Retriever interface covers search only

- **Status:** Accepted
- **Date:** 2026-12-24
- **Kind:** Decision

**Context.** BM25, dense, hybrid, and FAISS retrievers must be interchangeable in one evaluation runner, but they build and store their indexes very differently.

**Decision.** `Retriever` is a protocol with `name` and `search(query, k) -> hits`. Building or loading an index belongs to each constructor. Hits carry scores as well as ids. The evaluation runner checks every result against the contract and raises on a violation.

**Alternatives considered.**
- *Add `index(documents)` to the interface:* does not fit an index loaded from disk or a hybrid built from other retrievers.
- *Return ids only:* weighted score fusion needs the scores.
- *Repair bad results in the runner:* hides bugs, such as row numbers returned in place of document ids.

**Consequences.** Any retriever passes the shared tests in `tests/test_retrievers.py` by being added to one dictionary. Latency is measured one query at a time, so it says nothing about throughput or batching.

**Revisit when.** Filters (Phase 4), batched queries, or a remote store that needs async search.

**Evidence.** `rag/retrieval.py`, `rag/evaluation.py`; `tests/test_retrievers.py`, `tests/test_evaluation.py`.

---

## ADR-0016: MLflow for local experiment tracking

- **Status:** Accepted
- **Date:** 2026-12-24
- **Kind:** Decision

**Context.** Tuning BM25 and fusion weights produces more runs than a printed table can track. Tracking should stay on this machine and use a tool common in industry. Our `pyarrow>=27` conflicted with MLflow's `pyarrow<27`, so a plain `uv add mlflow` silently chose version 1.27.

**Decision.** Use MLflow 3.19 or newer as a dev dependency, saving to `data/mlflow.db`. Lower our requirement to `pyarrow>=26`. Logging is opt-in through `--mlflow` and lives in `rag/tracking.py`, so retrievers do not depend on it. Each split has its own experiment, and runs record the git commit and whether the tree was dirty.

**Alternatives considered.**
- *`mlflow-skinny`:* 16 new packages instead of 52, but no web page.
- *Weights & Biases:* its full dashboard needs its cloud or a self-hosted server.
- *Trackio:* light and local, but newer and less used in industry.
- *DVCLive, TensorBoard, Aim:* 68 new packages; built around training curves; no release since May 2025.

**Consequences.** 52 more dev packages. `pyarrow` stays below 27 until MLflow allows it.

**Revisit when.** MLflow supports `pyarrow` 27, or its dependencies block another upgrade.

**Evidence.** `rag/tracking.py`; `tests/test_tracking.py`.

---

## Deferred to later phases

Raised in the Phase 0 readiness review. None of these needs an interface change now; add each when its phase starts.

| Need | First phase | Plan |
|---|---|---|
| Bounded-concurrency eval runs | 3 | Semaphore helper or wrapper; request coalescing only if workers share a cache |
| Per-run usage and cost totals | 3 | `UsageTracker` wrapper or callback that leaves out cache hits |
| Run ids on retry, fallback, and cache events | 3 | `contextvars` carrying `metadata` into every event |
| Structured output | 5 | Optional typed `response_format` on `ChatRequest` (serializable, so it stays cacheable) |
| Tool calling | 6 | Optional fields: tool role, content parts, `ChatResponse.tool_calls`, `finish_reason="tool_calls"`; update cache key and cacheable finishes |
| Per-request timeouts and deadlines | 6/8 | `asyncio.timeout` at the caller until then |
| Rate limits and cost budgets | 8 | Wrapper with token-bucket and budget checks |
| Pydantic validation at an HTTP boundary | 8 | See ADR-0008 |

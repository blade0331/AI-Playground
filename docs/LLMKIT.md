# LLMKit

`ai_playground.llmkit` is the repository's model-call module. It sits alongside `core`: `core` holds shared foundations such as configuration, seeding, embeddings, and logging setup, while `llmkit` owns provider adapters, the request/response types, and model-call behavior.

## Current capabilities

- Async chat and streaming through a provider-neutral `ModelClient` interface.
- OpenAI and Anthropic adapters, plus a deterministic `fake` provider for local development.
- Normalized response usage, finish reasons, and provider errors.
- `RetryingClient` with bounded exponential backoff and `FallbackClient` for trying providers in order.
- `count_tokens()` on every client, labeled with how the count was obtained.
- `CachingClient` with explicit SHA-256 keys and in-memory or SQLite storage.
- `LoggingClient` emitting one structured event per call, plus retry and failover events.
- Async client cleanup through `aclose()` or `async with`.

## Basic usage

Install the repository dependencies with `uv sync`. OpenAI is included in the current project dependencies. For Anthropic, install its SDK with `uv add anthropic` before creating an Anthropic client; provider SDK imports are lazy, so using the fake provider does not require either SDK at client construction time.

```python
import asyncio

from ai_playground.llmkit import ChatRequest, Message, ProviderConfig, create_client


async def main() -> None:
    client = create_client(ProviderConfig(provider="fake", model="local-test"))
    async with client:
        response = await client.chat(
            ChatRequest(messages=[Message(role="user", content="Hi")])
        )
        print(response.text)


asyncio.run(main())
```

For a remote provider, set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, then change the provider and model in `ProviderConfig`. A `base_url` can target an OpenAI-compatible endpoint. `ProviderConfig.timeout` sets the SDK request timeout.

## Resilience

Wrap a client to add retries:

```python
from ai_playground.llmkit import RetryingClient, create_client, ProviderConfig

client = RetryingClient(
    create_client(ProviderConfig(provider="openai", model="gpt-4o-mini")),
    max_attempts=3,
)
```

`FallbackClient` accepts a nonempty sequence of clients and moves to the next client for transient errors. For streams, retry or fallback is only attempted before the first event; restarting after output has begun could duplicate text.

## Composing wrappers

```python
from ai_playground.core import configure_logging
from ai_playground.llmkit import CachingClient, LoggingClient, RetryingClient, SQLiteStore

configure_logging()   # JSON lines on stderr; json_format=False for key=value
client = LoggingClient(CachingClient(
    RetryingClient(create_client(config)),
    SQLiteStore("data/cache/llm_cache.sqlite"),
    namespace="rag-prompt-v1",
))
```

Order matters. With logging outermost, latency includes retries and cache hits are logged as `cached: true`. With the cache outside retries, a hit returns immediately and only a miss pays for backoff. Putting `LoggingClient` inside the cache would hide hits from the logs. Putting the cache inside `RetryingClient` would still work, but each retry would repeat the cache lookup.

`examples/phase0_foundations.py` shows the full stack. It runs offline with an injected failure, or against Gemini with `--provider gemini`.

## Token counting

`await client.count_tokens(request)` returns `TokenCount(input_tokens, source)`:

| Client | Method | `source` |
|---|---|---|
| OpenAI (official API) | Local tiktoken, plus OpenAI's per-message framing recipe | `tokenizer` |
| OpenAI-compatible `base_url` (Gemini, Ollama, vLLM) | ~4 characters per token heuristic | `estimate` |
| Anthropic | `messages.count_tokens` API call | `api` |
| Fake | Whitespace words; matches its reported usage | `tokenizer` |

Tradeoffs:
- **Local tokenizer vs API.** A local tokenizer has no latency and needs no network once its BPE file is cached. The count API is exact but costs a round trip and can fail, so it raises a normal `LLMError`.
- **Why `source` exists.** A number without its provenance invites false precision. Budget checks should leave more headroom for an `estimate`.
- **Exact count after the fact.** For an exact number after a call, use `response.usage.input_tokens`. The example prints the gap between the estimate and the reported usage.
- **What this doesn't do.** Token counting does not enforce context limits by itself. Callers compare the count against a budget, since the right budget depends on the model and on how many tokens to reserve for the answer.

## Caching

`CachingClient(inner, store, namespace=..., ttl_seconds=...)` is an exact-match cache.

- **Key.** SHA-256 of a canonical JSON payload: key schema version, operation (`chat` or `stream`), namespace, provider, model, messages, temperature, max_tokens, stop, and `extra`. `metadata` is excluded because it never reaches the provider. Chat and stream calls use separate entries, because a stream can end without a usage event and its entry would report 0 tokens to a later chat call. `base_url` is not in the key, so give two servers that serve the same model name different namespaces. A request whose `extra` can't be serialized to JSON, including circular data, bypasses the cache and logs `llm.cache_bypass`.
- **What gets stored.** Only successful, non-empty responses with finish reason `stop` or `length`. Empty text is excluded because reasoning models can spend all of `max_tokens` on hidden thinking and return nothing. Errors, content-filtered output and tool calls are never stored. A stream is stored only if it runs to completion; an abandoned stream stores nothing. Cache hits on streams are replayed as one chunk.
- **Invalidation.** Change `namespace` when a prompt template or the model's behavior changes, set `ttl_seconds` for answers that can go stale, or call `SQLiteStore.clear()`.
- **Storage.** `InMemoryStore(max_entries)` is a bounded LRU. `SQLiteStore(path)` persists across runs and has atomic writes; `get` and `set` run off the event loop, while `clear()` and `close()` are synchronous maintenance calls. A networked store such as Redis fits the same async `CacheStore` protocol.

Tradeoffs:
- **Sampled output gets frozen.** A cached response is replayed even at `temperature > 0`. That's right for eval reruns (same inputs, same outputs, no cost) and wrong where users expect variety.
- **Exact match only.** Semantic caching (embedding similarity) gets more hits but can return an answer to a slightly different question. Don't use it without an evaluation showing it's safe.
- **Plain-text storage.** The SQLite file stores prompts and answers unencrypted. Keep it under the gitignored `data/` directory.
- **No duplicate suppression.** Concurrent identical misses each call the provider. Request coalescing (single-flight) is worth adding when many workers send the same prompt at once.

## Structured logging

`core.logs.configure_logging()` sends `ai_playground.*` logs to stderr, as JSON lines by default. Library code only uses `logging.getLogger(__name__)`.

| Event | Level | Fields |
|---|---|---|
| `llm.call` | INFO, or ERROR on failure | op, provider, model, status, latency_ms, ttft_ms (streams), input/output tokens, finish_reason, cached, message_count, prompt_chars, metadata, error_type, error_status |
| `llm.retry` | WARNING | attempt, max_attempts, delay_s, error_type, error_status |
| `llm.fallback` | WARNING | failed_provider, failed_model, error_type |
| `llm.cache_hit` / `llm.cache_miss` | DEBUG | key prefix |
| `embedding.loaded` / `embedding.download` | INFO | model, device, dim, load_ms |
| `embedding.encode` | DEBUG | count, latency_ms |

Prompt and completion text are not logged unless you pass `LoggingClient(log_content=True)`. Logs usually outlive the data they describe and are seen by more people. Put request ids or experiment names in `ChatRequest.metadata`, which is logged but never sent to the provider.

Tradeoffs:
- **Standard library vs a framework.** The standard library is enough here. structlog or OpenTelemetry become worthwhile when context has to follow a request across async tasks, or when traces have to be correlated with logs in a backend.
- **No cost field.** Cost isn't logged because it needs a per-model price table, which goes stale. The token fields are enough to compute it downstream, but leave out events with `cached: true` first: cache hits replay the original call's usage without being billed again.
- **Provider under fallback.** A successful `chat` logs the provider and model from the response, so a call served by a backup names the backup. Streams carry no provider information, so they log the wrapper's.

## Current limitations

Reasoning models count hidden thinking against `max_tokens`, so a tight limit can produce an empty answer with `finish_reason="length"`. Gemini's OpenAI-compatible endpoint also leaves those thinking tokens out of the reported output tokens, so `usage` understates cost for these models. `ChatRequest.extra` passes provider-specific arguments through, so those arguments may reduce portability. Provider availability and supported request features still depend on each SDK and endpoint.

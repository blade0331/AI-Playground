# LLMKit

`ai_playground.llmkit` is the repository's model-call module. It sits alongside `core`: `core` holds shared foundations such as configuration, schemas, seeding, and embeddings, while `llmkit` owns provider adapters and model-call behavior.

## Current capabilities

- Async chat and streaming through a provider-neutral `ModelClient` interface.
- OpenAI and Anthropic adapters, plus a deterministic `fake` provider for local development.
- Normalized response usage, finish reasons, and provider errors.
- `RetryingClient` with bounded exponential backoff and `FallbackClient` for trying providers in order.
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

## Current limitations

The module does not provide token counting, structured logging, or caching yet. `ChatRequest.extra` passes provider-specific arguments through, so those arguments may reduce portability. Provider availability and supported request features still depend on each SDK and endpoint. The short-term checklist tracks these remaining items.

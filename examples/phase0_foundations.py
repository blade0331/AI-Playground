"""Phase 0 foundations end to end: settings, seeding, logging, token counting, retries, caching.

Run offline (fake provider, one injected transient failure):
    uv run python examples/phase0_foundations.py

Run against Gemini through its OpenAI-compatible endpoint (needs GEMINI_API_KEY in .env):
    uv run --env-file .env python examples/phase0_foundations.py --provider gemini

Add --embed to also load the local embedding model (downloads ~90 MB on first use).
Run it twice: the second run is answered from the on-disk cache with no provider call.
"""
from __future__ import annotations

import argparse
import asyncio
import time

from ai_playground.core import configure_logging, get_settings
from ai_playground.core.seeding import set_global_seed
from ai_playground.llmkit import (
    CachingClient,
    ChatRequest,
    LoggingClient,
    Message,
    ModelClient,
    ProviderConfig,
    ProviderUnavailableError,
    RetryingClient,
    SQLiteStore,
    create_client,
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Budget for the prompt; a real pipeline would derive it from the model's context window
# minus the tokens reserved for the answer.
PROMPT_BUDGET_TOKENS = 2_000


def build_base_client(provider: str, model: str) -> ModelClient:
    if provider == "gemini":
        return create_client({
            "provider": "openai", "model": model, "base_url": GEMINI_BASE_URL,
            "api_key_env": "GEMINI_API_KEY",   # resolved from the environment, never written in code
        })
    # One scripted outage, so the run shows a retry in the logs.
    return create_client(ProviderConfig(provider="fake", model=model, options={
        "fail_with": ProviderUnavailableError("simulated 503", status=503), "fail_times": 1,
    }))


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    configure_logging(args.log_level or settings.log_level, json_format=not args.pretty)
    set_global_seed()

    model = args.model or (settings.default_model if args.provider == "gemini" else "fake-model")
    store = SQLiteStore(args.cache_path)
    # Order matters: logging outermost sees cache hits and end-to-end latency;
    # the cache sits outside retries so a hit never waits on backoff.
    client = LoggingClient(CachingClient(
        RetryingClient(build_base_client(args.provider, model), max_attempts=3, base_delay=0.2),
        store, namespace="phase0-example-v1",
    ))

    request = ChatRequest(
        messages=[
            Message(role="system", content="Answer in at most two sentences."),
            Message(role="user", content=args.question),
        ],
        temperature=0,
        # Reasoning models count hidden thinking against this limit; a tight cap
        # can leave nothing for the visible answer (finish_reason "length", empty text).
        max_tokens=2048,
        metadata={"run": "phase0-example"},
    )

    try:
        tokens = await client.count_tokens(request)
        print(f"prompt tokens: {tokens.input_tokens} (source: {tokens.source})")
        if tokens.input_tokens > PROMPT_BUDGET_TOKENS:
            raise SystemExit("prompt exceeds budget; trim context before sending")

        for attempt in ("first call", "same request again"):
            start = time.perf_counter()
            response = await client.chat(request)
            elapsed = (time.perf_counter() - start) * 1000
            print(f"\n[{attempt}] cached={response.cached} {elapsed:.0f} ms "
                  f"tokens in/out={response.usage.input_tokens}/{response.usage.output_tokens}")
            print(response.text or f"<empty answer, finish_reason={response.finish_reason}>")

        if tokens.source == "estimate" and response.usage.input_tokens:
            drift = tokens.input_tokens - response.usage.input_tokens
            print(f"\nestimate vs provider-reported input tokens: {drift:+d}")
    finally:
        await client.aclose()
        store.close()

    if args.embed:
        from ai_playground.core.embedding import TransformerEmbeddings

        embedder = TransformerEmbeddings()
        vectors = embedder.encode([args.question, response.text], convert_to_numpy=True)
        print(f"\nquestion/answer cosine similarity: {float(vectors[0] @ vectors[1]):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["fake", "gemini"], default="fake")
    parser.add_argument("--model", help="defaults to AI_PLAYGROUND_DEFAULT_MODEL for gemini")
    parser.add_argument("--question", default="What problem does BM25 solve that raw term frequency does not?")
    parser.add_argument("--cache-path", default="data/cache/llm_cache.sqlite")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--pretty", action="store_true", help="key=value logs instead of JSON lines")
    parser.add_argument("--embed", action="store_true", help="also embed question and answer locally")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()

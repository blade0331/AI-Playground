"""Token counting: each provider reports how its number was obtained."""

import asyncio
from types import SimpleNamespace

import pytest

from ai_playground.llmkit import (
    ChatRequest,
    ProviderUnavailableError,
    FallbackClient,
    Message,
    ProviderConfig,
    RetryingClient,
    create_client,
    estimate_tokens,
)
from ai_playground.llmkit.base import ModelClient
from ai_playground.llmkit.providers import openai as openai_provider
from ai_playground.llmkit.providers.anthropic import AnthropicClient

REQUEST = ChatRequest(messages=[
    Message(role="system", content="You are terse."),
    Message(role="user", content="Explain BM25 in one sentence."),
])


def count(client: ModelClient, request: ChatRequest = REQUEST):
    return asyncio.run(client.count_tokens(request))


def openai_client(**kw) -> ModelClient:
    return create_client(ProviderConfig(provider="openai", api_key="unused", **kw))


def tiktoken_ready() -> bool:
    """tiktoken downloads its BPE file on first use; skip offline instead of failing."""
    openai_provider._encoding.cache_clear()
    return openai_provider._encoding("gpt-4o", True) is not None


def test_estimate_grows_with_text():
    short = ChatRequest(messages=[Message(role="user", content="hi")])
    long = ChatRequest(messages=[Message(role="user", content="hi " * 100)])
    assert 0 < estimate_tokens(short) < estimate_tokens(long)


def test_fake_count_matches_its_reported_usage():
    client = create_client(ProviderConfig(provider="fake", model="x"))
    counted = count(client)
    response = asyncio.run(client.chat(REQUEST))
    assert counted.source == "tokenizer"
    assert counted.input_tokens == response.usage.input_tokens


@pytest.mark.skipif(not tiktoken_ready(), reason="tiktoken encoding unavailable (offline?)")
def test_openai_uses_local_tokenizer():
    import tiktoken

    enc = tiktoken.encoding_for_model("gpt-4o")
    expected = 3 + sum(3 + len(enc.encode(m.role)) + len(enc.encode(m.content)) for m in REQUEST.messages)
    result = count(openai_client(model="gpt-4o"))
    assert result.source == "tokenizer"
    assert result.input_tokens == expected


@pytest.mark.skipif(not tiktoken_ready(), reason="tiktoken encoding unavailable (offline?)")
def test_unknown_model_on_official_api_uses_current_openai_encoding():
    assert count(openai_client(model="some-future-model")).source == "tokenizer"


def test_compatible_server_gets_an_estimate_not_an_openai_tokenizer():
    """Gemini behind the OpenAI-compatible endpoint tokenizes differently; claiming exactness would mislead."""
    client = openai_client(model="gemini-2.5-flash",
                           base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    assert count(client).source == "estimate"


def test_openai_falls_back_to_estimate_when_tokenizer_cannot_load(monkeypatch):
    import tiktoken

    def offline(model):
        raise ConnectionError("no network")

    openai_provider._encoding.cache_clear()
    monkeypatch.setattr(tiktoken, "encoding_for_model", offline)
    try:
        assert count(openai_client(model="gpt-4o")).source == "estimate"
    finally:
        openai_provider._encoding.cache_clear()


def test_anthropic_counts_through_the_api_with_system_split_out():
    """The SDK isn't a dependency, so stand in for its client; this checks what we send."""
    sent = {}

    async def count_tokens(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(input_tokens=42)

    client = object.__new__(AnthropicClient)
    client._cfg = ProviderConfig(provider="anthropic", model="claude-x")
    client._sdk = None
    client._client = SimpleNamespace(messages=SimpleNamespace(count_tokens=count_tokens))

    result = count(client)
    assert (result.input_tokens, result.source) == (42, "api")
    assert sent["system"] == "You are terse."
    assert [m["role"] for m in sent["messages"]] == ["user"]
    assert "max_tokens" not in sent   # the count endpoint rejects generation settings


def test_anthropic_count_failure_raises_a_normalized_error():
    """The count endpoint is a network call; callers see llmkit errors, never SDK ones."""
    class APIConnectionError(Exception):
        pass

    async def count_tokens(**kwargs):
        raise APIConnectionError("connection reset")

    client = object.__new__(AnthropicClient)
    client._cfg = ProviderConfig(provider="anthropic", model="claude-x")
    client._sdk = SimpleNamespace(APIConnectionError=APIConnectionError)
    client._client = SimpleNamespace(messages=SimpleNamespace(count_tokens=count_tokens))

    with pytest.raises(ProviderUnavailableError):
        count(client)


def test_wrappers_delegate_counting():
    fake = create_client(ProviderConfig(provider="fake", model="x"))
    expected = count(fake)
    assert count(RetryingClient(fake)) == expected
    assert count(FallbackClient([fake, create_client(ProviderConfig(provider="fake", model="y"))])) == expected

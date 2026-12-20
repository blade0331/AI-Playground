"""Retry and fallback behavior, shown with the fake provider (no network or keys).

Tests marked ``xfail`` describe behavior we want but do not have yet. They are
strict: once the code is fixed the test reports a failure until the marker is removed.
"""

import asyncio

import pytest

from ai_playground.llmkit import (
    AuthenticationError,
    ChatRequest,
    FallbackClient,
    Message,
    ProviderConfig,
    ProviderUnavailableError,
    RateLimitError,
    RetryingClient,
    create_client,
)
from ai_playground.llmkit.base import ModelClient
from ai_playground.llmkit.types import StreamEvent

REQUEST = ChatRequest(messages=[Message(role="user", content="hi")])


def fake(**options):
    return create_client(ProviderConfig(provider="fake", model="test", options=options))


@pytest.fixture
def sleeps(monkeypatch):
    """Record backoff delays instead of actually waiting."""
    recorded = []

    async def record(delay):
        recorded.append(delay)

    monkeypatch.setattr("ai_playground.llmkit.resilience.asyncio.sleep", record)
    return recorded


def test_transient_error_is_retried_until_success(sleeps):
    inner = fake(fail_with=ProviderUnavailableError("down"), fail_times=2)
    response = asyncio.run(RetryingClient(inner, max_attempts=3).chat(REQUEST))
    assert response.text == "echo: hi"
    assert len(inner.calls) == 3
    assert len(sleeps) == 2


def test_retries_are_bounded(sleeps):
    inner = fake(fail_with=ProviderUnavailableError("down"))
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(RetryingClient(inner, max_attempts=3).chat(REQUEST))
    assert len(inner.calls) == 3


def test_permanent_error_is_not_retried(sleeps):
    """A bad key stays bad, so retrying only adds latency."""
    inner = fake(fail_with=AuthenticationError("bad key"))
    with pytest.raises(AuthenticationError):
        asyncio.run(RetryingClient(inner).chat(REQUEST))
    assert len(inner.calls) == 1
    assert sleeps == []


def test_fallback_uses_next_client_on_transient_error():
    client = FallbackClient(
        [fake(fail_with=ProviderUnavailableError("down")), fake(reply="backup")]
    )
    assert asyncio.run(client.chat(REQUEST)).text == "backup"


def test_stream_is_not_restarted_after_output_began(sleeps):
    """Restarting mid-stream would show the user duplicated text."""

    class BreaksMidStream(ModelClient):
        attempts = 0

        async def chat(self, request):
            raise NotImplementedError

        async def stream(self, request):
            self.attempts += 1
            yield StreamEvent(delta="partial")
            raise ProviderUnavailableError("connection lost")

    inner = BreaksMidStream()
    received = []

    async def consume():
        async for event in RetryingClient(inner).stream(REQUEST):
            received.append(event.delta)

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(consume())
    assert received == ["partial"]
    assert inner.attempts == 1


@pytest.mark.xfail(strict=True, reason="max_delay caps the server's retry_after")
def test_never_retries_sooner_than_the_server_asked(sleeps):
    inner = fake(fail_with=RateLimitError("slow down", retry_after=60), fail_times=1)
    try:
        asyncio.run(RetryingClient(inner, max_delay=20).chat(REQUEST))
    except RateLimitError:
        pass  # Giving up immediately is also a valid design.
    assert all(delay >= 60 for delay in sleeps)


@pytest.mark.xfail(strict=True, reason="max_attempts is not validated")
def test_zero_attempts_is_rejected():
    with pytest.raises(ValueError):
        RetryingClient(fake(), max_attempts=0)

"""Response caching: what goes into the key, what gets stored, and how entries are invalidated."""

import asyncio

import pytest

from ai_playground.llmkit import (
    CachingClient,
    ChatRequest,
    ChatResponse,
    InMemoryStore,
    Message,
    ProviderConfig,
    ProviderUnavailableError,
    SQLiteStore,
    create_client,
)
from ai_playground.llmkit.base import ModelClient
from ai_playground.llmkit.types import StreamEvent, Usage


def request(text: str = "hi", **kw) -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content=text)], **kw)


def fake(**options):
    return create_client(ProviderConfig(provider="fake", model="test", options=options))


def chat(client: ModelClient, req: ChatRequest) -> ChatResponse:
    return asyncio.run(client.chat(req))


def collect(client: ModelClient, req: ChatRequest) -> str:
    async def run():
        return "".join([ev.delta async for ev in client.stream(req)])
    return asyncio.run(run())


def test_identical_request_is_served_from_cache():
    inner = fake()
    client = CachingClient(inner, InMemoryStore())
    first, second = chat(client, request()), chat(client, request())
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text and second.usage == first.usage
    assert len(inner.calls) == 1


@pytest.mark.parametrize("changed", [
    request("hello"), request(temperature=0.7), request(max_tokens=5),
    request(stop=["."]), request(model="other"), request(extra={"top_p": 0.5}),
])
def test_anything_that_changes_output_changes_the_key(changed):
    inner = fake()
    client = CachingClient(inner, InMemoryStore())
    chat(client, request())
    assert chat(client, changed).cached is False
    assert len(inner.calls) == 2


def test_metadata_is_not_part_of_the_key():
    """Tracing ids differ per call but never reach the provider, so they must not defeat the cache."""
    client = CachingClient(fake(), InMemoryStore())
    chat(client, request(metadata={"request_id": "a"}))
    assert chat(client, request(metadata={"request_id": "b"})).cached


def test_new_namespace_invalidates_old_entries():
    store = InMemoryStore()
    chat(CachingClient(fake(), store, namespace="prompt-v1"), request())
    assert chat(CachingClient(fake(), store, namespace="prompt-v1"), request()).cached
    assert not chat(CachingClient(fake(), store, namespace="prompt-v2"), request()).cached


def test_expired_entries_are_refetched(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("ai_playground.llmkit.cache.time.time", lambda: now[0])
    inner = fake()
    client = CachingClient(inner, InMemoryStore(), ttl_seconds=60)
    chat(client, request())
    now[0] += 59
    assert chat(client, request()).cached
    now[0] += 2
    assert not chat(client, request()).cached
    assert len(inner.calls) == 2


def test_errors_are_not_cached():
    inner = fake(fail_with=ProviderUnavailableError("down"), fail_times=1)
    client = CachingClient(inner, InMemoryStore())
    with pytest.raises(ProviderUnavailableError):
        chat(client, request())
    assert chat(client, request()).cached is False
    assert len(inner.calls) == 2


def test_filtered_or_unusual_finishes_are_not_cached():
    class Filtered(ModelClient):
        model = "m"

        async def chat(self, req):
            return ChatResponse(text="", model="m", provider="x", finish_reason="other")

        async def stream(self, req):
            yield StreamEvent()

    client = CachingClient(Filtered(), InMemoryStore())
    chat(client, request())
    assert chat(client, request()).cached is False


def test_empty_completion_is_not_cached():
    """Seen live: a reasoning model spent max_tokens thinking and returned "" with finish "length"."""
    inner = fake(reply="")
    client = CachingClient(inner, InMemoryStore())
    chat(client, request())
    assert chat(client, request()).cached is False
    assert len(inner.calls) == 2


def circular() -> dict:
    d: dict = {}
    d["self"] = d
    return d


@pytest.mark.parametrize("extra", [{"callback": object()}, circular()], ids=["not-json", "circular"])
def test_unserializable_extra_bypasses_the_cache(extra):
    inner = fake()
    client = CachingClient(inner, InMemoryStore())
    req = request(extra=extra)
    chat(client, req)
    chat(client, req)
    assert len(inner.calls) == 2


def test_in_memory_store_is_bounded_lru():
    inner = fake()
    store = InMemoryStore(max_entries=2)
    client = CachingClient(inner, store)
    for text in ("a", "b", "a", "c"):   # "a" was used recently, so "b" is evicted
        chat(client, request(text))
    assert len(store) == 2
    assert chat(client, request("a")).cached
    assert not chat(client, request("b")).cached


def test_sqlite_store_survives_a_new_process(tmp_path):
    path = tmp_path / "cache.sqlite"
    first = SQLiteStore(path)
    chat(CachingClient(fake(), first), request())
    first.close()

    second = SQLiteStore(path)
    inner = fake()
    assert chat(CachingClient(inner, second), request()).cached
    assert inner.calls == []
    second.clear()
    assert not chat(CachingClient(inner, second), request()).cached
    second.close()


def test_completed_stream_is_cached_and_replayed():
    inner = fake(reply="one two three")
    client = CachingClient(inner, InMemoryStore())
    live = collect(client, request())
    assert collect(client, request()) == live
    assert len(inner.calls) == 1


def test_stream_and_chat_keep_separate_entries():
    """A stream can end without a usage event; serving it to chat() would report 0 tokens."""
    class NoUsageStream(ModelClient):
        model = "m"

        async def chat(self, req):
            return ChatResponse(text="full", model="m", provider="x", usage=Usage(5, 1), finish_reason="stop")

        async def stream(self, req):
            yield StreamEvent(delta="full")
            yield StreamEvent(finish_reason="stop")   # e.g. OpenAI with include_usage=False

    client = CachingClient(NoUsageStream(), InMemoryStore())
    collect(client, request())
    response = chat(client, request())
    assert response.cached is False
    assert response.usage == Usage(5, 1)


def test_failed_stream_is_not_cached():
    class BreaksMidStream(ModelClient):
        model = "m"
        calls = 0

        async def chat(self, req):
            raise NotImplementedError

        async def stream(self, req):
            self.calls += 1
            yield StreamEvent(delta="partial")
            raise ProviderUnavailableError("connection lost")

    inner = BreaksMidStream()
    client = CachingClient(inner, InMemoryStore())
    for _ in range(2):
        with pytest.raises(ProviderUnavailableError):
            collect(client, request())
    assert inner.calls == 2


def test_sqlite_ttl_expires_entries(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("ai_playground.llmkit.cache.time.time", lambda: now[0])
    store = SQLiteStore(tmp_path / "cache.sqlite")
    client = CachingClient(fake(), store, ttl_seconds=10)
    chat(client, request())
    assert chat(client, request()).cached
    now[0] += 11
    assert not chat(client, request()).cached
    store.close()


def test_abandoned_stream_is_not_cached():
    inner = fake(reply="one two three")
    client = CachingClient(inner, InMemoryStore())

    async def read_one():
        gen = client.stream(request())
        await anext(gen)
        await gen.aclose()

    asyncio.run(read_one())
    assert not chat(client, request()).cached


def test_cached_usage_is_preserved_for_cost_accounting():
    client = CachingClient(fake(reply="a b c"), InMemoryStore())
    chat(client, request("x y"))
    assert chat(client, request("x y")).usage == Usage(2, 3)

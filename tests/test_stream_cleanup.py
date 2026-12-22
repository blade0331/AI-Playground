"""Every wrapper must close the stream it wraps when its consumer stops early.

Without that, the inner generator lingers until garbage collection, and a real
provider stream keeps its HTTP connection checked out of the pool meanwhile.
"""

import asyncio

import pytest

from ai_playground.llmkit import (
    CachingClient,
    FallbackClient,
    InMemoryStore,
    LoggingClient,
    RetryingClient,
)
from ai_playground.llmkit.base import ModelClient
from ai_playground.llmkit.types import ChatRequest, Message, StreamEvent

REQUEST = ChatRequest(messages=[Message(role="user", content="hi")])


class TracksClose(ModelClient):
    provider, model = "tracked", "m"

    def __init__(self):
        self.closed = False

    async def chat(self, request):
        raise NotImplementedError

    async def stream(self, request):
        try:
            for word in ("a", "b", "c"):
                yield StreamEvent(delta=word)
        finally:
            self.closed = True


WRAPPERS = {
    "retrying": RetryingClient,
    "fallback": lambda inner: FallbackClient([inner]),
    "caching": lambda inner: CachingClient(inner, InMemoryStore()),
    "logging": LoggingClient,
    "full-stack": lambda inner: LoggingClient(CachingClient(RetryingClient(inner), InMemoryStore())),
}


@pytest.mark.parametrize("wrap", WRAPPERS.values(), ids=WRAPPERS.keys())
def test_early_exit_closes_the_inner_stream(wrap):
    inner = TracksClose()

    async def read_one_then_stop():
        gen = wrap(inner).stream(REQUEST)
        await anext(gen)
        await gen.aclose()

    asyncio.run(read_one_then_stop())
    assert inner.closed

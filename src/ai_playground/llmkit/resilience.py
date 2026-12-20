"""Composable wrappers: they are ModelClients too, so they nest freely."""
from __future__ import annotations

import asyncio
import random
from typing import AsyncIterator, Sequence

from .base import ModelClient
from .errors import TRANSIENT, LLMError, RateLimitError
from .types import ChatRequest, ChatResponse, StreamEvent


class RetryingClient(ModelClient):
    def __init__(self, inner: ModelClient, max_attempts: int = 3, base_delay: float = 0.5, max_delay: float = 20.0):
        self.inner, self.max_attempts = inner, max_attempts
        self.base_delay, self.max_delay = base_delay, max_delay
        self.provider = inner.provider

    def _delay(self, attempt: int, exc: LLMError) -> float:
        if isinstance(exc, RateLimitError) and exc.retry_after:
            return min(exc.retry_after, self.max_delay)
        return min(self.base_delay * 2 ** attempt, self.max_delay) * random.uniform(0.5, 1.0)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        for attempt in range(self.max_attempts):
            try:
                return await self.inner.chat(request)
            except TRANSIENT as exc:
                if attempt == self.max_attempts - 1:
                    raise
                await asyncio.sleep(self._delay(attempt, exc))
        raise AssertionError("unreachable")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        # Only retry before the first chunk; replaying mid-stream would duplicate output.
        for attempt in range(self.max_attempts):
            started = False
            try:
                async for ev in self.inner.stream(request):
                    started = True
                    yield ev
                return
            except TRANSIENT as exc:
                if started or attempt == self.max_attempts - 1:
                    raise
                await asyncio.sleep(self._delay(attempt, exc))

    async def aclose(self) -> None:
        await self.inner.aclose()


class FallbackClient(ModelClient):
    """Try clients in order; move on when one fails with a transient error."""

    def __init__(self, clients: Sequence[ModelClient]):
        if not clients:
            raise ValueError("FallbackClient needs at least one client")
        self.clients = list(clients)
        self.provider = "fallback(" + ",".join(c.provider for c in clients) + ")"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        last: LLMError | None = None
        for c in self.clients:
            try:
                return await c.chat(request)
            except TRANSIENT as exc:
                last = exc
        assert last is not None
        raise last

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        last: LLMError | None = None
        for c in self.clients:
            started = False
            try:
                async for ev in c.stream(request):
                    started = True
                    yield ev
                return
            except TRANSIENT as exc:
                if started:
                    raise
                last = exc
        assert last is not None
        raise last

    async def aclose(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self.clients))

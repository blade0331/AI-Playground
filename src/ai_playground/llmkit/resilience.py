"""Composable wrappers: they are ModelClients too, so they nest freely."""
from __future__ import annotations

import asyncio
import logging
import random
from contextlib import aclosing
from typing import AsyncIterator, Sequence

from .base import ModelClient
from .errors import TRANSIENT, LLMError, RateLimitError
from .types import ChatRequest, ChatResponse, StreamEvent, TokenCount

logger = logging.getLogger(__name__)


class RetryingClient(ModelClient):
    def __init__(self, inner: ModelClient, max_attempts: int = 3, base_delay: float = 0.5, max_delay: float = 20.0):
        self.inner, self.max_attempts = inner, max_attempts
        self.base_delay, self.max_delay = base_delay, max_delay
        self.provider, self.model = inner.provider, inner.model

    def _delay(self, attempt: int, exc: LLMError) -> float:
        if isinstance(exc, RateLimitError) and exc.retry_after:
            return min(exc.retry_after, self.max_delay)
        return min(self.base_delay * 2 ** attempt, self.max_delay) * random.uniform(0.5, 1.0)

    async def _backoff(self, attempt: int, exc: LLMError) -> None:
        delay = self._delay(attempt, exc)
        logger.warning("llm.retry", extra={
            "provider": self.provider, "attempt": attempt + 1, "max_attempts": self.max_attempts,
            "delay_s": round(delay, 3), "error_type": type(exc).__name__, "error_status": exc.status,
        })
        await asyncio.sleep(delay)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        for attempt in range(self.max_attempts):
            try:
                return await self.inner.chat(request)
            except TRANSIENT as exc:
                if attempt == self.max_attempts - 1:
                    raise
                await self._backoff(attempt, exc)
        raise AssertionError("unreachable")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        # Only retry before the first chunk; replaying mid-stream would duplicate output.
        for attempt in range(self.max_attempts):
            started = False
            try:
                # aclosing: if our consumer stops early, close the inner stream now rather
                # than at garbage collection, so its HTTP connection is released.
                async with aclosing(self.inner.stream(request)) as events:
                    async for ev in events:
                        started = True
                        yield ev
                return
            except TRANSIENT as exc:
                if started or attempt == self.max_attempts - 1:
                    raise
                await self._backoff(attempt, exc)

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        return await self.inner.count_tokens(request)

    async def aclose(self) -> None:
        await self.inner.aclose()


class FallbackClient(ModelClient):
    """Try clients in order; move on when one fails with a transient error."""

    def __init__(self, clients: Sequence[ModelClient]):
        if not clients:
            raise ValueError("FallbackClient needs at least one client")
        self.clients = list(clients)
        self.provider = "fallback(" + ",".join(c.provider for c in clients) + ")"
        self.model = ",".join(c.model for c in clients)

    @staticmethod
    def _log_failover(client: ModelClient, exc: LLMError) -> None:
        logger.warning("llm.fallback", extra={
            "failed_provider": client.provider, "failed_model": client.model,
            "error_type": type(exc).__name__, "error_status": exc.status,
        })

    async def chat(self, request: ChatRequest) -> ChatResponse:
        last: LLMError | None = None
        for c in self.clients:
            try:
                return await c.chat(request)
            except TRANSIENT as exc:
                self._log_failover(c, exc)
                last = exc
        assert last is not None
        raise last

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        last: LLMError | None = None
        for c in self.clients:
            started = False
            try:
                async with aclosing(c.stream(request)) as events:
                    async for ev in events:
                        started = True
                        yield ev
                return
            except TRANSIENT as exc:
                if started:
                    raise
                self._log_failover(c, exc)
                last = exc
        assert last is not None
        raise last

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        # Counts are tokenizer-specific; report the primary client's, since budgets are
        # usually sized for it. A backup with a smaller context window needs its own check.
        return await self.clients[0].count_tokens(request)

    async def aclose(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self.clients))

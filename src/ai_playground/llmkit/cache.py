"""Exact-match response cache, as a ModelClient wrapper.

Key: a SHA-256 over everything that changes the provider's output (provider, model,
messages, sampling settings, ``extra``) plus a caller-chosen ``namespace``. It
leaves out ``ChatRequest.metadata``, which is never sent upstream.

Invalidation, coarsest first:
  * change ``namespace`` (e.g. "v1" -> "v2") to orphan every old entry at once,
    which suits a prompt template or model behavior change;
  * set ``ttl_seconds`` so entries expire, for answers that go stale;
  * clear or delete the store.

The cache replays a stored sample even when temperature > 0. That is what eval
reruns want (same inputs, same outputs, no cost) and wrong for products that
expect variety; put the cache only where repeatable output is the goal.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import time
from collections import OrderedDict
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Protocol

from .base import ModelClient
from .types import ChatRequest, ChatResponse, StreamEvent, TokenCount, Usage

logger = logging.getLogger(__name__)

#: Bump when the key payload or stored format changes, so old entries are never misread.
#: v2: ``op`` joined the key, so chat and stream no longer share entries.
KEY_SCHEMA_VERSION = 2
#: Only complete answers are stored. "other" covers content filters and tool calls,
#: which are not safe to replay as if they were normal output.
CACHEABLE_FINISH = frozenset({"stop", "length"})


def cache_key(request: ChatRequest, *, provider: str, model: str, namespace: str = "default",
              op: Literal["chat", "stream"] = "chat") -> str:
    """Stable key for a request.

    ``op`` keeps chat and stream entries apart: a stream may finish without a usage
    event, so its stored entry is not a faithful chat response. The key leaves out
    ``base_url``; two servers that serve the same model name need different namespaces.

    Raises TypeError or ValueError if ``request.extra`` is not JSON-serializable.
    """
    payload = {
        "schema": KEY_SCHEMA_VERSION,
        "op": op,
        "namespace": namespace,
        "provider": provider,
        "model": request.model or model,
        "messages": [[m.role, m.content] for m in request.messages],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "stop": request.stop,
        "extra": request.extra,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CacheStore(Protocol):
    """Storage backend. Async so a networked store (e.g. Redis) fits the same interface."""

    async def get(self, key: str) -> dict[str, Any] | None: ...
    async def set(self, key: str, value: dict[str, Any]) -> None: ...


class InMemoryStore:
    """Process-local LRU. Bounded so a long run cannot grow memory without limit."""

    def __init__(self, max_entries: int = 1024):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self._data: OrderedDict[str, dict[str, Any]] = OrderedDict()

    async def get(self, key: str) -> dict[str, Any] | None:
        value = self._data.get(key)
        if value is not None:
            self._data.move_to_end(key)
        return value

    async def set(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class SQLiteStore:
    """Persistent single-file store, so eval reruns survive process restarts.

    SQLite handles atomic writes and concurrent readers, which a directory of JSON
    files would not. ``get`` and ``set`` run in a worker thread to keep the event loop
    free; ``clear`` and ``close`` are synchronous maintenance calls for scripts and tests.
    Prompts and answers are stored in plain text: keep the file out of version
    control and treat it like the data it contains.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = asyncio.Lock()   # one sqlite3 connection must not be used by two threads at once
        with self._conn:
            self._conn.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def _get(self, key: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT value FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _set(self, key: str, value: dict[str, Any]) -> None:
        with self._conn:
            self._conn.execute("INSERT OR REPLACE INTO llm_cache (key, value) VALUES (?, ?)",
                               (key, json.dumps(value, ensure_ascii=False)))

    async def get(self, key: str) -> dict[str, Any] | None:
        async with self._lock:
            return await asyncio.to_thread(self._get, key)

    async def set(self, key: str, value: dict[str, Any]) -> None:
        async with self._lock:
            await asyncio.to_thread(self._set, key, value)

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM llm_cache")

    def close(self) -> None:
        self._conn.close()


class CachingClient(ModelClient):
    def __init__(self, inner: ModelClient, store: CacheStore, *, namespace: str = "default",
                 ttl_seconds: float | None = None):
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.inner, self.store = inner, store
        self.namespace, self.ttl_seconds = namespace, ttl_seconds
        self.provider, self.model = inner.provider, inner.model
        self.hits = self.misses = 0

    def _key(self, request: ChatRequest, op: Literal["chat", "stream"]) -> str | None:
        try:
            return cache_key(request, provider=self.provider, model=self.model, namespace=self.namespace, op=op)
        except (TypeError, ValueError):   # ValueError: circular reference in extra
            logger.warning("llm.cache_bypass", extra={"reason": "extra is not JSON-serializable"})
            return None

    async def _lookup(self, key: str) -> ChatResponse | None:
        entry = await self.store.get(key)
        if entry is not None and self.ttl_seconds is not None and time.time() - entry["created_at"] > self.ttl_seconds:
            entry = None  # expired; the next successful call overwrites it
        if entry is None:
            self.misses += 1
            logger.debug("llm.cache_miss", extra={"key": key[:12]})
            return None
        self.hits += 1
        logger.debug("llm.cache_hit", extra={"key": key[:12]})
        return ChatResponse(text=entry["text"], model=entry["model"], provider=entry["provider"],
                            usage=Usage(*entry["usage"]), finish_reason=entry["finish_reason"], cached=True)

    async def _store(self, key: str, response: ChatResponse) -> None:
        # Empty text is never stored: a reasoning model can spend all of max_tokens on
        # hidden thinking and return "" with finish "length". Caching that would replay
        # a useless answer until the entry expired.
        if response.finish_reason not in CACHEABLE_FINISH or not response.text:
            return
        await self.store.set(key, {
            "text": response.text, "model": response.model, "provider": response.provider,
            "usage": [response.usage.input_tokens, response.usage.output_tokens],
            "finish_reason": response.finish_reason, "created_at": time.time(),
        })

    async def chat(self, request: ChatRequest) -> ChatResponse:
        key = self._key(request, "chat")
        if key is None:
            return await self.inner.chat(request)
        if (hit := await self._lookup(key)) is not None:
            return hit
        response = await self.inner.chat(request)   # errors propagate and are never cached
        await self._store(key, response)
        return response

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        key = self._key(request, "stream")
        if key is None:
            async with aclosing(self.inner.stream(request)) as events:
                async for ev in events:
                    yield ev
            return
        if (hit := await self._lookup(key)) is not None:
            # Replayed as one chunk: the text is identical, the incremental timing is not.
            yield StreamEvent(delta=hit.text)
            yield StreamEvent(finish_reason=hit.finish_reason, usage=hit.usage)
            return
        parts: list[str] = []
        finish: str | None = None
        usage = Usage()
        async with aclosing(self.inner.stream(request)) as events:
            async for ev in events:
                parts.append(ev.delta)
                finish = ev.finish_reason or finish
                usage = ev.usage or usage
                yield ev
        # Reached only when the stream completed: an abandoned or failed stream stores nothing.
        await self._store(key, ChatResponse(text="".join(parts), model=request.model or self.model,
                                            provider=self.provider, usage=usage, finish_reason=finish))

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        return await self.inner.count_tokens(request)

    async def aclose(self) -> None:
        await self.inner.aclose()

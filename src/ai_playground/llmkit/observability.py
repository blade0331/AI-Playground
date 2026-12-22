"""One structured log event per model call, as a ModelClient wrapper.

Events go to the standard ``logging`` module with fields in ``extra``; the
application decides the output format (see ``ai_playground.core.logs``). Library
code never configures handlers itself.

Prompt and completion text are not logged by default: they can contain user data
and secrets, and logs are usually retained and visible to more people than the
data itself. Sizes, tokens, and latency are logged instead.
"""
from __future__ import annotations

import logging
import time
from contextlib import aclosing
from typing import Any, AsyncIterator

from .base import ModelClient
from .errors import LLMError
from .types import ChatRequest, ChatResponse, StreamEvent, TokenCount, Usage

_logger = logging.getLogger(__name__)


class LoggingClient(ModelClient):
    """Logs ``llm.call`` at INFO on success, at ERROR on failure.

    Place it outermost (``LoggingClient(CachingClient(RetryingClient(...)))``) so
    latency covers retries and cache hits show up as ``cached: true``. Individual
    retries and failovers are logged by the resilience wrappers themselves.
    """

    def __init__(self, inner: ModelClient, *, log_content: bool = False, logger: logging.Logger | None = None):
        self.inner, self.log_content = inner, log_content
        self.logger = logger or _logger
        self.provider, self.model = inner.provider, inner.model

    def _fields(self, op: str, request: ChatRequest, start: float) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "op": op,
            "provider": self.provider,
            "model": request.model or self.model,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "message_count": len(request.messages),
            "prompt_chars": sum(len(m.content) for m in request.messages),
        }
        if request.metadata:
            fields["metadata"] = request.metadata   # caller-supplied ids: request_id, experiment, ...
        if self.log_content:
            fields["messages"] = [{"role": m.role, "content": m.content} for m in request.messages]
        return fields

    def _emit(self, fields: dict[str, Any], error: BaseException | None) -> None:
        if error is None:
            self.logger.info("llm.call", extra=fields)
            return
        fields.update(status="error", error_type=type(error).__name__,
                      error_status=error.status if isinstance(error, LLMError) else None)
        self.logger.error("llm.call", extra=fields)

    @staticmethod
    def _usage_fields(usage: Usage | None) -> dict[str, Any]:
        if usage is None:
            return {}
        return {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}

    async def chat(self, request: ChatRequest) -> ChatResponse:
        start = time.perf_counter()
        try:
            response = await self.inner.chat(request)
        except Exception as exc:
            self._emit(self._fields("chat", request, start), exc)
            raise
        fields = self._fields("chat", request, start)
        # Report who actually answered: under FallbackClient that may be a backup, which
        # matters for cost and debugging. Streams carry no provider, so they keep the wrapper's.
        fields.update(provider=response.provider, model=response.model)
        fields.update(status="ok", finish_reason=response.finish_reason, cached=response.cached,
                      completion_chars=len(response.text), **self._usage_fields(response.usage))
        if self.log_content:
            fields["completion"] = response.text
        self._emit(fields, None)
        return response

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        start = time.perf_counter()
        first_token: float | None = None
        parts: list[str] = []
        finish: str | None = None
        usage: Usage | None = None
        error: BaseException | None = None
        status = "ok"
        try:
            async with aclosing(self.inner.stream(request)) as events:
                async for ev in events:
                    if ev.delta and first_token is None:
                        first_token = time.perf_counter()
                    parts.append(ev.delta)
                    finish = ev.finish_reason or finish
                    usage = ev.usage or usage
                    yield ev
        except Exception as exc:
            error = exc
            raise
        except BaseException:
            # GeneratorExit (consumer stopped reading) or cancellation: not a provider error.
            status = "cancelled"
            raise
        finally:
            fields = self._fields("stream", request, start)
            if first_token is not None:
                # Time to first token is what users perceive as responsiveness for streams.
                fields["ttft_ms"] = round((first_token - start) * 1000, 1)
            if error is None:
                text = "".join(parts)
                fields.update(status=status, finish_reason=finish, completion_chars=len(text),
                              **self._usage_fields(usage))
                if self.log_content:
                    fields["completion"] = text
            self._emit(fields, error)

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        return await self.inner.count_tokens(request)

    async def aclose(self) -> None:
        await self.inner.aclose()

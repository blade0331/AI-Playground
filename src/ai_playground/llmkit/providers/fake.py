"""Deterministic provider for unit tests and local dev. No network, no keys."""
from __future__ import annotations

from typing import AsyncIterator

from ..base import ModelClient
from ..config import ProviderConfig
from ..errors import LLMError
from ..factory import register_provider
from ..types import ChatRequest, ChatResponse, StreamEvent, Usage


@register_provider("fake")
class FakeClient(ModelClient):
    """options: {"reply": str, "fail_with": LLMError instance, "fail_times": int}"""

    def __init__(self, config: ProviderConfig):
        self._cfg = config
        self._failures_left = config.options.get("fail_times", 10**9 if "fail_with" in config.options else 0)
        self.calls: list[ChatRequest] = []

    def _maybe_fail(self) -> None:
        err: LLMError | None = self._cfg.options.get("fail_with")
        if err and self._failures_left > 0:
            self._failures_left -= 1
            raise err

    def _reply(self, r: ChatRequest) -> str:
        if "reply" in self._cfg.options:
            return self._cfg.options["reply"]
        last = next((m.content for m in reversed(r.messages) if m.role == "user"), "")
        return f"echo: {last}"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        self._maybe_fail()
        text = self._reply(request)
        return ChatResponse(text=text, model=request.model or self._cfg.model, provider=self.provider,
                            usage=Usage(len(request.messages), len(text.split())), finish_reason="stop")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.calls.append(request)
        self._maybe_fail()
        for word in self._reply(request).split(" "):
            yield StreamEvent(delta=word + " ")
        yield StreamEvent(finish_reason="stop", usage=Usage(len(request.messages), 0))

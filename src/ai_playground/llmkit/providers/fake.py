"""Deterministic provider for unit tests and local dev. No network, no keys."""
from __future__ import annotations

from typing import AsyncIterator

from ..base import ModelClient
from ..config import ProviderConfig
from ..errors import LLMError
from ..factory import register_provider
from ..types import ChatRequest, ChatResponse, StreamEvent, TokenCount, Usage


@register_provider("fake")
class FakeClient(ModelClient):
    """options: {"reply": str, "fail_with": LLMError instance, "fail_times": int}

    Its "tokenizer" is whitespace splitting, so counts are deterministic and
    count_tokens() agrees exactly with the usage it reports.
    """

    def __init__(self, config: ProviderConfig):
        self._cfg = config
        self.model = config.model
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

    @staticmethod
    def _input_tokens(r: ChatRequest) -> int:
        return sum(len(m.content.split()) for m in r.messages)

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        return TokenCount(self._input_tokens(request), source="tokenizer")

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        self._maybe_fail()
        text = self._reply(request)
        return ChatResponse(text=text, model=request.model or self._cfg.model, provider=self.provider,
                            usage=Usage(self._input_tokens(request), len(text.split())), finish_reason="stop")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.calls.append(request)
        self._maybe_fail()
        text = self._reply(request)
        for word in text.split(" "):
            yield StreamEvent(delta=word + " ")
        yield StreamEvent(finish_reason="stop", usage=Usage(self._input_tokens(request), len(text.split())))

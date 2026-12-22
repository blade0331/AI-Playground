"""The provider-neutral interface every integration implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from .types import ChatRequest, ChatResponse, StreamEvent, TokenCount, estimate_tokens


class ModelClient(ABC):
    #: registry name, e.g. "openai"
    provider: str = "unknown"
    #: default model when ChatRequest.model is unset; wrappers copy it from their inner client
    model: str = "unknown"

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Single-shot completion."""

    @abstractmethod
    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Incremental completion. Implement as an async generator."""

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        """Count prompt tokens before sending. Adapters override this with a real tokenizer or API."""
        return TokenCount(estimate_tokens(request), source="estimate")

    async def aclose(self) -> None:
        """Release network resources."""

    async def __aenter__(self) -> "ModelClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

"""The provider-neutral interface every integration implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from .types import ChatRequest, ChatResponse, StreamEvent


class ModelClient(ABC):
    #: registry name, e.g. "openai"
    provider: str = "unknown"

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Single-shot completion."""

    @abstractmethod
    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Incremental completion. Implement as an async generator."""

    async def aclose(self) -> None:
        """Release network resources."""

    async def __aenter__(self) -> "ModelClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

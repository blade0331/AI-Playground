"""Provider-neutral request/response types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class ChatRequest:
    messages: list[Message]
    model: str | None = None          # overrides the client's default model
    temperature: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)   # tracing / tenant ids; never sent upstream
    extra: dict[str, Any] = field(default_factory=dict)      # escape hatch: provider-specific kwargs


@dataclass
class ChatResponse:
    text: str
    model: str
    provider: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None   # normalized: "stop" | "length" | "other"
    raw: Any = None                    # original SDK object, for debugging


@dataclass
class StreamEvent:
    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None         # emitted on the final event when available


def normalize_finish(reason: str | None) -> str | None:
    if reason is None:
        return None
    if reason in ("stop", "end_turn", "stop_sequence"):
        return "stop"
    if reason in ("length", "max_tokens"):
        return "length"
    return "other"

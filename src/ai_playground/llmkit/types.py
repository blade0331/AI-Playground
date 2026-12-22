"""Provider-neutral request/response types."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]
TokenSource = Literal["api", "tokenizer", "estimate"]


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
    cached: bool = False               # served by CachingClient without a provider call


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


@dataclass(frozen=True)
class TokenCount:
    """Prompt-side token count, and how much to trust it.

    ``source`` says how it was obtained: "api" asks the provider (exact, costs a
    round trip), "tokenizer" runs the model's tokenizer locally (exact for the text,
    approximate for chat framing), "estimate" is a character heuristic.
    """

    input_tokens: int
    source: TokenSource


def estimate_tokens(request: ChatRequest) -> int:
    """Provider-agnostic heuristic: ~4 characters per token plus per-message framing.

    Reasonable for English prose; it undercounts code, numbers, and non-Latin
    scripts, which tokenize into more pieces per character.
    """
    return 3 + sum(4 + ceil(len(m.content) / 4) for m in request.messages)

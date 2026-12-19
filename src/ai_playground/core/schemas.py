"""Typed, provider-neutral data contracts for model workflows."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """One message in a chat request."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: str


class ChatRequest(BaseModel):
    """Validated input contract shared by chat model clients."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1)
    model: str = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)


class TokenUsage(BaseModel):
    """Token counts returned by a provider when available."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class ChatResponse(BaseModel):
    """Normalized response contract returned by chat model clients."""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str = Field(min_length=1)
    usage: TokenUsage | None = None
    finish_reason: str | None = None

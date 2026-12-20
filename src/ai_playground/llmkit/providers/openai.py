"""OpenAI, plus anything OpenAI-compatible (Azure gateway, Ollama, vLLM, LiteLLM) via base_url."""
from __future__ import annotations

from typing import AsyncIterator

from ..base import ModelClient
from ..config import ProviderConfig
from ..errors import ConfigurationError, LLMError
from ..factory import register_provider
from ..types import ChatRequest, ChatResponse, StreamEvent, Usage, normalize_finish
from ._errors import map_sdk_error


@register_provider("openai")
class OpenAIClient(ModelClient):
    def __init__(self, config: ProviderConfig):
        try:
            import openai
        except ImportError as e:
            raise ConfigurationError("pip install 'llmkit[openai]'", provider="openai") from e
        self._sdk = openai
        self._cfg = config
        key = config.resolved_api_key()
        if not key and not config.base_url:
            raise ConfigurationError("OPENAI_API_KEY (or api_key) is required", provider="openai")
        self._client = openai.AsyncOpenAI(
            api_key=key or "not-needed",   # local servers ignore the key
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=0,                 # retries belong to RetryingClient, not hidden in the SDK
        )

    def _kwargs(self, r: ChatRequest) -> dict:
        kw = {
            "model": r.model or self._cfg.model,
            "messages": [{"role": m.role, "content": m.content} for m in r.messages],
        }
        if r.temperature is not None: kw["temperature"] = r.temperature
        if r.max_tokens is not None: kw["max_tokens"] = r.max_tokens
        if r.stop: kw["stop"] = r.stop
        kw.update(r.extra)
        return kw

    async def chat(self, request: ChatRequest) -> ChatResponse:
        kw = self._kwargs(request)
        try:
            resp = await self._client.chat.completions.create(**kw)
        except LLMError:
            raise
        except Exception as e:
            raise map_sdk_error(e, self._sdk, self.provider) from e
        choice = resp.choices[0]
        u = resp.usage
        return ChatResponse(
            text=choice.message.content or "",
            model=resp.model,
            provider=self.provider,
            usage=Usage(u.prompt_tokens, u.completion_tokens) if u else Usage(),
            finish_reason=normalize_finish(choice.finish_reason),
            raw=resp,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        kw = self._kwargs(request)
        kw["stream"] = True
        if self._cfg.options.get("include_usage", True):
            kw["stream_options"] = {"include_usage": True}
        try:
            finish = None
            async for chunk in await self._client.chat.completions.create(**kw):
                if chunk.usage:
                    yield StreamEvent(finish_reason=normalize_finish(finish),
                                      usage=Usage(chunk.usage.prompt_tokens, chunk.usage.completion_tokens))
                if not chunk.choices:
                    continue
                c = chunk.choices[0]
                finish = c.finish_reason or finish
                if c.delta and c.delta.content:
                    yield StreamEvent(delta=c.delta.content)
        except LLMError:
            raise
        except Exception as e:
            raise map_sdk_error(e, self._sdk, self.provider) from e

    async def aclose(self) -> None:
        await self._client.close()

from __future__ import annotations

from typing import AsyncIterator

from ..base import ModelClient
from ..config import ProviderConfig
from ..errors import ConfigurationError, LLMError
from ..factory import register_provider
from ..types import ChatRequest, ChatResponse, StreamEvent, TokenCount, Usage, normalize_finish
from ._errors import map_sdk_error


@register_provider("anthropic")
class AnthropicClient(ModelClient):
    def __init__(self, config: ProviderConfig):
        try:
            import anthropic
        except ImportError as e:
            raise ConfigurationError("pip install 'llmkit[anthropic]'", provider="anthropic") from e
        key = config.resolved_api_key()
        if not key:
            raise ConfigurationError("ANTHROPIC_API_KEY (or api_key) is required", provider="anthropic")
        self._sdk = anthropic
        self._cfg = config
        self.model = config.model
        self._client = anthropic.AsyncAnthropic(
            api_key=key, base_url=config.base_url, timeout=config.timeout, max_retries=0,
        )

    def _prompt(self, r: ChatRequest) -> dict:
        # Anthropic takes the system prompt as a top-level field, not a message.
        system = "\n\n".join(m.content for m in r.messages if m.role == "system")
        kw = {
            "model": r.model or self._cfg.model,
            "messages": [{"role": m.role, "content": m.content} for m in r.messages if m.role != "system"],
        }
        if system: kw["system"] = system
        return kw

    def _kwargs(self, r: ChatRequest) -> dict:
        kw = self._prompt(r)
        kw["max_tokens"] = r.max_tokens or self._cfg.options.get("default_max_tokens", 1024)  # required by API
        if r.temperature is not None: kw["temperature"] = r.temperature
        if r.stop: kw["stop_sequences"] = r.stop
        kw.update(r.extra)
        return kw

    async def count_tokens(self, request: ChatRequest) -> TokenCount:
        # No public local tokenizer for current Claude models; the count endpoint is
        # exact but is a network call, so it can fail like any other request.
        try:
            resp = await self._client.messages.count_tokens(**self._prompt(request))
        except LLMError:
            raise
        except Exception as e:
            raise map_sdk_error(e, self._sdk, self.provider) from e
        return TokenCount(resp.input_tokens, source="api")

    async def chat(self, request: ChatRequest) -> ChatResponse:
        try:
            resp = await self._client.messages.create(**self._kwargs(request))
        except LLMError:
            raise
        except Exception as e:
            raise map_sdk_error(e, self._sdk, self.provider) from e
        return ChatResponse(
            text="".join(b.text for b in resp.content if getattr(b, "type", "") == "text"),
            model=resp.model,
            provider=self.provider,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
            finish_reason=normalize_finish(resp.stop_reason),
            raw=resp,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        try:
            async with self._client.messages.stream(**self._kwargs(request)) as s:
                async for text in s.text_stream:
                    yield StreamEvent(delta=text)
                final = await s.get_final_message()
            yield StreamEvent(
                finish_reason=normalize_finish(final.stop_reason),
                usage=Usage(final.usage.input_tokens, final.usage.output_tokens),
            )
        except LLMError:
            raise
        except Exception as e:
            raise map_sdk_error(e, self._sdk, self.provider) from e

    async def aclose(self) -> None:
        await self._client.close()

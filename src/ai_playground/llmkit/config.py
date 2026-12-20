from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

# Conventional env var per provider; override via ProviderConfig.api_key.
_ENV_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


@dataclass
class ProviderConfig:
    provider: str
    model: str
    api_key: str | None = None
    base_url: str | None = None        # Azure, Ollama, vLLM, LiteLLM proxy, gateways...
    timeout: float = 60.0
    options: dict[str, Any] = field(default_factory=dict)   # provider-specific settings

    def __repr__(self) -> str:         # never leak secrets into logs
        return (f"ProviderConfig(provider={self.provider!r}, model={self.model!r}, "
                f"base_url={self.base_url!r}, api_key={'***' if self.api_key else None})")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProviderConfig":
        data = dict(data)
        if "api_key_env" in data:      # configs can reference env vars instead of embedding secrets
            data["api_key"] = os.environ.get(data.pop("api_key_env"))
        return cls(**data)

    def resolved_api_key(self) -> str | None:
        return self.api_key or os.environ.get(_ENV_KEYS.get(self.provider, ""), None)

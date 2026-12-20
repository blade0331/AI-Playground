"""Registry + factory. Adding a provider never touches calling code."""
from __future__ import annotations

from importlib.metadata import entry_points
from typing import Callable, Type

from .base import ModelClient
from .config import ProviderConfig
from .errors import ConfigurationError

_REGISTRY: dict[str, Type[ModelClient]] = {}
_loaded = False


def register_provider(name: str) -> Callable[[Type[ModelClient]], Type[ModelClient]]:
    def deco(cls: Type[ModelClient]) -> Type[ModelClient]:
        cls.provider = name
        _REGISTRY[name] = cls
        return cls
    return deco


def _load_builtin_and_plugins() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    from . import providers  # noqa: F401  (import side effect registers built-ins)
    for ep in entry_points(group="llmkit.providers"):
        _REGISTRY.setdefault(ep.name, ep.load())


def available_providers() -> list[str]:
    _load_builtin_and_plugins()
    return sorted(_REGISTRY)


def create_client(config: ProviderConfig | dict) -> ModelClient:
    _load_builtin_and_plugins()
    if isinstance(config, dict):
        config = ProviderConfig.from_dict(config)
    try:
        cls = _REGISTRY[config.provider]
    except KeyError:
        raise ConfigurationError(
            f"Unknown provider {config.provider!r}. Available: {', '.join(sorted(_REGISTRY))}"
        ) from None
    return cls(config)

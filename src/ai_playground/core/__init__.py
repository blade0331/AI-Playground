"""Shared building blocks for AI Playground projects.

Model-call types (ChatRequest, ChatResponse, ...) live in ``ai_playground.llmkit``.
``embedding`` is not imported here, so ``import ai_playground.core`` stays light (no torch).
"""

from ai_playground.core.config import Settings, get_settings
from ai_playground.core.logs import JsonFormatter, KeyValueFormatter, configure_logging

__all__ = [
    "JsonFormatter",
    "KeyValueFormatter",
    "Settings",
    "configure_logging",
    "get_settings",
]

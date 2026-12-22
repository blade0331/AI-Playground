"""Structured logging on the standard library: JSON lines for machines, key=value for people.

Library modules only call ``logging.getLogger(__name__)`` and pass fields through
``extra``. Applications, scripts, and notebooks call ``configure_logging()`` once.
It configures the ``ai_playground`` logger rather than the root logger, so third-party
libraries keep their own settings.

The standard library is enough here. structlog or OpenTelemetry become worthwhile
when you need context propagated across async tasks, or log/trace correlation
shipped to a backend.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from ai_playground.core.config import get_settings

# Attributes every LogRecord has; anything else on a record came from ``extra``.
_RESERVED = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _RESERVED and not k.startswith("_")}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: what log pipelines (Loki, CloudWatch, Datadog) ingest and query."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            **_extra_fields(record),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class KeyValueFormatter(logging.Formatter):
    """Readable console output that still shows every structured field."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        fields = " ".join(f"{k}={v}" for k, v in _extra_fields(record).items())
        line = f"{ts} {record.levelname:<7} {record.getMessage()} {fields}".rstrip()
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(level: str | None = None, *, json_format: bool = True,
                      stream: TextIO | None = None) -> logging.Logger:
    """Send ``ai_playground.*`` logs to ``stream`` (stderr by default). Safe to call again."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter() if json_format else KeyValueFormatter())
    logger = logging.getLogger("ai_playground")
    logger.handlers[:] = [handler]
    logger.setLevel(level or get_settings().log_level)
    logger.propagate = False   # avoid duplicate lines when the root logger also has a handler
    return logger

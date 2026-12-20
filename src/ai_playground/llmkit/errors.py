"""Normalized error taxonomy. Callers never see SDK-specific exceptions."""
from __future__ import annotations


class LLMError(Exception):
    def __init__(self, message: str, *, provider: str | None = None, status: int | None = None):
        super().__init__(message)
        self.provider = provider
        self.status = status


class ConfigurationError(LLMError): ...
class AuthenticationError(LLMError): ...
class InvalidRequestError(LLMError): ...


class RateLimitError(LLMError):
    def __init__(self, message: str, *, retry_after: float | None = None, **kw):
        super().__init__(message, **kw)
        self.retry_after = retry_after


class LLMTimeoutError(LLMError): ...
class ProviderUnavailableError(LLMError): ...

# Errors worth retrying / failing over on.
TRANSIENT = (RateLimitError, LLMTimeoutError, ProviderUnavailableError)

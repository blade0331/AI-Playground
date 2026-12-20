from __future__ import annotations

from ..errors import (AuthenticationError, InvalidRequestError, LLMError, LLMTimeoutError,
                      ProviderUnavailableError, RateLimitError)


def map_sdk_error(exc: Exception, sdk, provider: str) -> LLMError:
    """OpenAI and Anthropic SDKs share exception names, so one mapper serves both."""
    g = lambda n: getattr(sdk, n, ())  # noqa: E731
    status = getattr(exc, "status_code", None)
    msg = str(exc)
    kw = {"provider": provider, "status": status}
    if isinstance(exc, g("RateLimitError")):
        headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
        try:
            ra = float(headers.get("retry-after")) if headers.get("retry-after") else None
        except ValueError:
            ra = None
        return RateLimitError(msg, retry_after=ra, **kw)
    if isinstance(exc, (g("AuthenticationError"), g("PermissionDeniedError"))):
        return AuthenticationError(msg, **kw)
    if isinstance(exc, g("APITimeoutError")):
        return LLMTimeoutError(msg, **kw)
    if isinstance(exc, g("APIConnectionError")):
        return ProviderUnavailableError(msg, **kw)
    if isinstance(exc, g("APIStatusError")):
        if status and status >= 500 or status == 529:
            return ProviderUnavailableError(msg, **kw)
        return InvalidRequestError(msg, **kw)
    return LLMError(msg, **kw)

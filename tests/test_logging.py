"""Structured logging: event shape, no prompt leakage by default, retries and failures visible."""

import asyncio
import io
import json
import logging

import pytest

from ai_playground.core.logs import JsonFormatter, KeyValueFormatter, configure_logging
from ai_playground.llmkit import (
    CachingClient,
    ModelClient,
    StreamEvent,
    ChatRequest,
    FallbackClient,
    InMemoryStore,
    LoggingClient,
    Message,
    ProviderConfig,
    ProviderUnavailableError,
    RetryingClient,
    create_client,
)

SECRET = "my account number is 12345"
REQUEST = ChatRequest(messages=[Message(role="user", content=SECRET)], metadata={"request_id": "r-1"})


def fake(**options):
    return create_client(ProviderConfig(provider="fake", model="test", options=options))


@pytest.fixture
def no_sleep(monkeypatch):
    async def instant(delay):
        pass
    monkeypatch.setattr("ai_playground.llmkit.resilience.asyncio.sleep", instant)


def events(caplog, name):
    return [r for r in caplog.records if r.getMessage() == name]


def test_successful_call_logs_one_event_with_metrics(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")
    asyncio.run(LoggingClient(fake(reply="a b")).chat(REQUEST))
    [rec] = events(caplog, "llm.call")
    assert rec.levelno == logging.INFO
    assert (rec.status, rec.provider, rec.model, rec.cached) == ("ok", "fake", "test", False)
    assert (rec.input_tokens, rec.output_tokens) == (5, 2)
    assert rec.metadata == {"request_id": "r-1"}
    assert rec.latency_ms >= 0


def test_prompt_and_completion_are_not_logged_by_default(caplog):
    caplog.set_level(logging.DEBUG, logger="ai_playground")
    asyncio.run(LoggingClient(fake()).chat(REQUEST))
    formatted = "\n".join(JsonFormatter().format(r) for r in caplog.records)
    assert "12345" not in formatted


def test_content_logging_is_opt_in(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")
    asyncio.run(LoggingClient(fake(), log_content=True).chat(REQUEST))
    [rec] = events(caplog, "llm.call")
    assert rec.messages[0]["content"] == SECRET
    assert rec.completion == f"echo: {SECRET}"


def test_failed_call_logs_error_and_reraises(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(LoggingClient(fake(fail_with=ProviderUnavailableError("down", status=503))).chat(REQUEST))
    [rec] = events(caplog, "llm.call")
    assert rec.levelno == logging.ERROR
    assert (rec.status, rec.error_type, rec.error_status) == ("error", "ProviderUnavailableError", 503)


def test_retries_and_failovers_are_logged(caplog, no_sleep):
    caplog.set_level(logging.INFO, logger="ai_playground")
    flaky = RetryingClient(fake(fail_with=ProviderUnavailableError("down")), max_attempts=2)
    asyncio.run(LoggingClient(FallbackClient([flaky, fake(reply="backup")])).chat(REQUEST))
    assert [r.attempt for r in events(caplog, "llm.retry")] == [1]
    [failover] = events(caplog, "llm.fallback")
    assert failover.error_type == "ProviderUnavailableError"
    [call] = events(caplog, "llm.call")
    assert call.status == "ok"


def test_logs_name_the_provider_that_actually_answered(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")
    primary = fake(fail_with=ProviderUnavailableError("down"))
    backup = create_client(ProviderConfig(provider="fake", model="backup-model"))
    asyncio.run(LoggingClient(FallbackClient([primary, backup])).chat(REQUEST))
    [rec] = events(caplog, "llm.call")
    assert (rec.provider, rec.model) == ("fake", "backup-model")


def test_cache_hits_are_visible_when_logging_is_outermost(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")
    client = LoggingClient(CachingClient(fake(), InMemoryStore()))
    asyncio.run(client.chat(REQUEST))
    asyncio.run(client.chat(REQUEST))
    assert [r.cached for r in events(caplog, "llm.call")] == [False, True]


def test_stream_logs_time_to_first_token_and_usage(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")

    async def consume():
        return [ev async for ev in LoggingClient(fake(reply="a b c")).stream(REQUEST)]

    asyncio.run(consume())
    [rec] = events(caplog, "llm.call")
    assert (rec.op, rec.status, rec.output_tokens) == ("stream", "ok", 3)
    assert rec.ttft_ms <= rec.latency_ms


def test_stream_failing_midway_logs_error_with_ttft(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")

    class BreaksMidStream(ModelClient):
        async def chat(self, request):
            raise NotImplementedError

        async def stream(self, request):
            yield StreamEvent(delta="partial")
            raise ProviderUnavailableError("connection lost", status=502)

    async def consume():
        async for _ in LoggingClient(BreaksMidStream()).stream(REQUEST):
            pass

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(consume())
    [rec] = events(caplog, "llm.call")
    assert rec.levelno == logging.ERROR
    assert (rec.op, rec.status, rec.error_status) == ("stream", "error", 502)
    assert rec.ttft_ms is not None   # output had started: useful when debugging partial answers


def test_abandoned_stream_is_logged_as_cancelled(caplog):
    caplog.set_level(logging.INFO, logger="ai_playground")

    async def read_one():
        gen = LoggingClient(fake(reply="a b c")).stream(REQUEST)
        await anext(gen)
        await gen.aclose()

    asyncio.run(read_one())
    [rec] = events(caplog, "llm.call")
    assert rec.status == "cancelled"


def test_key_value_formatter_shows_structured_fields():
    record = logging.LogRecord("ai_playground.x", logging.WARNING, __file__, 1, "llm.retry", None, None)
    record.attempt, record.error_type = 2, "RateLimitError"
    line = KeyValueFormatter().format(record)
    assert "WARNING" in line and "llm.retry" in line
    assert "attempt=2" in line and "error_type=RateLimitError" in line


def test_configure_logging_writes_json_lines():
    buf = io.StringIO()
    logger = configure_logging("INFO", stream=buf)
    try:
        logging.getLogger("ai_playground.test").info("demo.event", extra={"count": 3})
        entry = json.loads(buf.getvalue().strip())
        assert (entry["event"], entry["count"], entry["level"]) == ("demo.event", 3, "INFO")
        assert entry["logger"] == "ai_playground.test"
    finally:
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.NOTSET)

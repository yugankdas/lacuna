import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest
from groq import APIConnectionError, InternalServerError, RateLimitError

from agent_harness.invention import groq_retry


@pytest.mark.asyncio
async def test_rate_limit_retry_count_and_fallback_backoff_are_bounded(monkeypatch):
    delays = []
    calls = 0

    async def record_sleep(delay):
        delays.append(delay)

    async def always_rate_limited():
        nonlocal calls
        calls += 1
        raise RateLimitError(
            "Rate limit reached.",
            response=httpx.Response(
                429, request=httpx.Request("POST", "https://api.groq.com")
            ),
            body={"error": {"message": "Rate limit reached."}},
        )

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    with pytest.raises(RateLimitError):
        await groq_retry.call_with_rate_limit_backoff(always_rate_limited)

    assert calls == groq_retry.MAX_RATE_LIMIT_RETRIES + 1
    assert delays == [1.0, 2.0]


@pytest.mark.asyncio
async def test_long_provider_reset_is_parsed_and_not_retried_early(monkeypatch):
    delays = []
    calls = 0
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "8"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={
            "error": {
                "message": (
                    "Rate limit reached on tokens per day. "
                    "Please try again in 16m13.296s."
                )
            }
        },
    )

    async def record_sleep(delay):
        delays.append(delay)

    async def always_rate_limited():
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    assert groq_retry._server_retry_delay(error) == pytest.approx(973.296)
    with pytest.raises(RateLimitError):
        await groq_retry.call_with_rate_limit_backoff(always_rate_limited)

    assert calls == 1
    assert delays == []


@pytest.mark.asyncio
async def test_moderate_provider_reset_is_waited_out_before_retry(monkeypatch):
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "120"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    delays = []
    calls = 0

    async def record_sleep(delay):
        delays.append(delay)

    async def recover_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return "recovered"

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    assert await groq_retry.call_with_rate_limit_backoff(recover_once) == "recovered"
    assert calls == 2
    assert delays == [120]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        APIConnectionError(
            message="Connection failed.",
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        InternalServerError(
            "Provider unavailable.",
            response=httpx.Response(
                503, request=httpx.Request("POST", "https://api.groq.com")
            ),
            body={"error": {"message": "Provider unavailable."}},
        ),
    ],
)
async def test_transient_connection_and_server_errors_are_retried(monkeypatch, error):
    delays = []
    calls = 0

    async def record_sleep(delay):
        delays.append(delay)

    async def recover_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return "recovered"

    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    assert await groq_retry.call_with_rate_limit_backoff(recover_once) == "recovered"
    assert calls == 2
    assert delays == [1.0]


def test_rate_limit_failure_message_includes_provider_wait_time():
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "8"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={
            "error": {
                "message": "Please try again in 16m13.296s."
            }
        },
    )

    message = groq_retry.provider_error_message(error)

    assert "16m 14s" in message
    assert "restarting the server will not clear the provider limit." in message


def test_connection_failure_message_suggests_a_recovery_step():
    error = APIConnectionError(
        message="Connection failed.",
        request=httpx.Request("POST", "https://api.groq.com"),
    )

    assert "Check your network connection" in groq_retry.provider_error_message(error)


def test_rate_limit_reset_headers_are_parsed():
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={
                "retry-after-ms": "1750",
                "x-ratelimit-reset-tokens": "2.5s",
            },
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )

    assert groq_retry._server_retry_delay(error) == pytest.approx(2.5)


def test_http_date_retry_after_is_parsed():
    reset_at = datetime.now(timezone.utc) + timedelta(seconds=30)
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": format_datetime(reset_at, usegmt=True)},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )

    assert groq_retry._server_retry_delay(error) == pytest.approx(30, abs=1)


@pytest.mark.asyncio
async def test_daily_quota_fails_fast_then_allows_a_later_probe(monkeypatch):
    error = RateLimitError(
        "Quota exhausted.",
        response=httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={
            "error": {
                "code": "insufficient_quota",
                "message": "The account quota is exhausted.",
            }
        },
    )
    calls = 0
    current_time = [100.0]
    monkeypatch.setattr(groq_retry, "_monotonic", lambda: current_time[0])

    async def unavailable():
        nonlocal calls
        calls += 1
        raise error

    with pytest.raises(RateLimitError):
        await groq_retry.call_with_rate_limit_backoff(unavailable)
    with pytest.raises(RateLimitError):
        await groq_retry.call_with_rate_limit_backoff(unavailable)

    assert calls == 1
    assert "exhausted its account quota" in groq_retry.provider_error_message(error)

    current_time[0] += groq_retry.MAX_RATE_LIMIT_DELAY_SECONDS + 1
    assert await groq_retry.call_with_rate_limit_backoff(
        lambda: _resolved("available")
    ) == "available"


@pytest.mark.asyncio
async def test_long_shared_cooldown_prevents_concurrent_requests():
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after-ms": "600000"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    calls = 0

    async def rate_limited():
        nonlocal calls
        calls += 1
        raise error

    first = asyncio.create_task(
        groq_retry.call_with_rate_limit_backoff(rate_limited)
    )
    await asyncio.sleep(0)
    second = asyncio.create_task(
        groq_retry.call_with_rate_limit_backoff(rate_limited)
    )
    results = await asyncio.gather(first, second, return_exceptions=True)

    assert all(isinstance(result, RateLimitError) for result in results)
    assert calls == 1


@pytest.mark.asyncio
async def test_provider_requests_are_single_flight():
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    active = 0
    max_active = 0
    calls = []

    async def request(name):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        calls.append(name)
        if name == "first":
            first_started.set()
            await release_first.wait()
        active -= 1
        return name

    first = asyncio.create_task(
        groq_retry.call_with_rate_limit_backoff(request, "first")
    )
    await first_started.wait()
    second = asyncio.create_task(
        groq_retry.call_with_rate_limit_backoff(request, "second")
    )
    await asyncio.sleep(0)
    assert calls == ["first"]

    release_first.set()
    assert await asyncio.gather(first, second) == ["first", "second"]
    assert max_active == 1


@pytest.mark.asyncio
async def test_cancelling_rate_limit_wait_releases_request_gate(monkeypatch):
    error = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "30"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    waiting = asyncio.Event()

    async def rate_limited():
        raise error

    async def wait_until_cancelled(_delay):
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(groq_retry, "async_sleep", wait_until_cancelled)
    task = asyncio.create_task(
        groq_retry.call_with_rate_limit_backoff(rate_limited)
    )
    await waiting.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    groq_retry.reset_provider_rate_limit_state()
    assert await groq_retry.call_with_rate_limit_backoff(
        lambda: _resolved("available")
    ) == "available"


async def _resolved(value):
    return value

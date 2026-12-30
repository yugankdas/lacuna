"""Coordinated retries and cooldowns for Groq requests."""
import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import math
import re
import threading
import time
from typing import TypeVar
from weakref import WeakKeyDictionary

from asyncio import sleep as async_sleep
from groq import APIConnectionError, InternalServerError, RateLimitError


MAX_RATE_LIMIT_RETRIES = 2
MAX_RATE_LIMIT_DELAY_SECONDS = 300.0
MAX_TOTAL_RATE_LIMIT_WAIT_SECONDS = 300.0
_BASE_RATE_LIMIT_DELAY_SECONDS = 1.0
_MIN_RATE_LIMIT_DELAY_SECONDS = 0.1
_RETRY_DELAY_PATTERN = re.compile(
    r"try again in\s+((?:[0-9]+(?:\.[0-9]+)?\s*"
    r"(?:milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|m|"
    r"hours?|hrs?|h|days?|d)\s*)+)",
    re.IGNORECASE,
)
_DURATION_COMPONENT_PATTERN = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*"
    r"(milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|m|"
    r"hours?|hrs?|h|days?|d)",
    re.IGNORECASE,
)
_DURATION_MULTIPLIERS = {
    "ms": 0.001,
    "millisecond": 0.001,
    "milliseconds": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}
_logger = logging.getLogger(__name__)
_T = TypeVar("_T")
_monotonic = time.monotonic

_state_lock = threading.Lock()
_cooldown_until = 0.0
_cooldown_error: RateLimitError | None = None
_cooldown_blocked = False
_cooldown_generation = 0
_event_loop_locks: WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Lock
] = WeakKeyDictionary()
_event_loop_locks_guard = threading.Lock()


def _request_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with _event_loop_locks_guard:
        lock = _event_loop_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            _event_loop_locks[loop] = lock
        return lock


def reset_provider_rate_limit_state() -> None:
    """Clear process-local provider cooldown state after changing API keys."""
    global _cooldown_until, _cooldown_error, _cooldown_blocked
    global _cooldown_generation
    with _state_lock:
        _cooldown_until = 0.0
        _cooldown_error = None
        _cooldown_blocked = False
        _cooldown_generation += 1


def _clear_cooldown(generation: int) -> None:
    global _cooldown_until, _cooldown_error, _cooldown_blocked
    global _cooldown_generation
    with _state_lock:
        if generation != _cooldown_generation:
            return
        _cooldown_until = 0.0
        _cooldown_error = None
        _cooldown_blocked = False
        _cooldown_generation += 1


def _remember_rate_limit(
    error: RateLimitError,
    delay: float | None,
    *,
    blocked: bool = False,
) -> int | None:
    global _cooldown_until, _cooldown_error, _cooldown_blocked
    global _cooldown_generation
    with _state_lock:
        if blocked:
            _cooldown_until = _monotonic() + MAX_RATE_LIMIT_DELAY_SECONDS
            _cooldown_error = error
            _cooldown_blocked = True
            _cooldown_generation += 1
            return _cooldown_generation
        if _cooldown_blocked:
            return None
        until = _monotonic() + max(
            delay or 0.0,
            _MIN_RATE_LIMIT_DELAY_SECONDS,
        )
        if until <= _cooldown_until:
            return None
        _cooldown_until = until
        _cooldown_error = error
        _cooldown_generation += 1
        return _cooldown_generation


def _copy_rate_limit_error(error: RateLimitError) -> RateLimitError:
    response = getattr(error, "response", None)
    if response is None:
        return error
    return RateLimitError(
        str(error),
        response=response,
        body=getattr(error, "body", None),
    )


async def _wait_for_provider_cooldown() -> None:
    while True:
        with _state_lock:
            error = _cooldown_error
            generation = _cooldown_generation
            if _cooldown_blocked:
                remaining = _cooldown_until - _monotonic()
                if remaining > 0 and error is not None:
                    raise _copy_rate_limit_error(error)
                clear_expired_block = True
            else:
                clear_expired_block = False
                remaining = _cooldown_until - _monotonic()
        if clear_expired_block:
            _clear_cooldown(generation)
            continue
        if remaining <= 0:
            if error is not None:
                _clear_cooldown(generation)
            return
        if error is None:
            return
        if remaining > MAX_RATE_LIMIT_DELAY_SECONDS:
            raise _copy_rate_limit_error(error)
        await async_sleep(remaining)
        _clear_cooldown(generation)


def _header_delay(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        delay = float(value)
    except ValueError:
        delay = math.nan
    if math.isfinite(delay) and delay >= 0:
        return delay
    try:
        reset_at = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        reset_at = None
    if reset_at is not None:
        if reset_at.tzinfo is None:
            reset_at = reset_at.replace(tzinfo=timezone.utc)
        return max(0.0, (reset_at - datetime.now(timezone.utc)).total_seconds())
    return _duration_seconds(value)


def _duration_seconds(value: str) -> float | None:
    components = _DURATION_COMPONENT_PATTERN.findall(value)
    if not components or _DURATION_COMPONENT_PATTERN.sub("", value).strip():
        return None
    delay = sum(
        float(number) * _DURATION_MULTIPLIERS[unit.lower()]
        for number, unit in components
    )
    return delay if math.isfinite(delay) and delay >= 0 else None


def _server_retry_delay(error: RateLimitError) -> float | None:
    delays: list[float] = []
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        retry_after = _header_delay(headers.get("retry-after"))
        if retry_after is not None:
            delays.append(retry_after)
        retry_after_ms = headers.get("retry-after-ms")
        if retry_after_ms is not None:
            try:
                delay_ms = float(retry_after_ms)
            except (TypeError, ValueError):
                delay_ms = math.nan
            if math.isfinite(delay_ms) and delay_ms >= 0:
                delays.append(delay_ms / 1000)
            elif isinstance(retry_after_ms, str):
                parsed_delay = _duration_seconds(retry_after_ms)
                if parsed_delay is not None:
                    delays.append(parsed_delay)
        for header in (
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
        ):
            reset_delay = _header_delay(headers.get(header))
            if reset_delay is not None:
                delays.append(reset_delay)

    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    message = details.get("message", "") if isinstance(details, dict) else ""
    match = _RETRY_DELAY_PATTERN.search(
        message if isinstance(message, str) else str(error)
    )
    if match is None:
        match = _RETRY_DELAY_PATTERN.search(str(error))
    if match is not None:
        body_delay = _duration_seconds(match.group(1))
        if body_delay is not None:
            delays.append(body_delay)
    return max(delays) if delays else None


def _error_details(error: RateLimitError) -> dict:
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    return details if isinstance(details, dict) else {}


def _is_daily_quota_error(error: RateLimitError) -> bool:
    details = _error_details(error)
    code = str(details.get("code") or getattr(error, "code", "")).lower()
    if code in {"insufficient_quota", "billing_hard_limit_reached"}:
        return True
    message = str(details.get("message", error)).lower()
    return bool(
        re.search(
            r"\b(?:tokens?|requests?)\s+per\s+day\b|\b(?:tpd|rpd)\b|"
            r"\bdaily\b.{0,40}\b(?:limit|quota)\b",
            message,
        )
    )


def _is_hard_quota_error(error: RateLimitError) -> bool:
    details = _error_details(error)
    code = str(details.get("code") or getattr(error, "code", "")).lower()
    if code in {"insufficient_quota", "billing_hard_limit_reached"}:
        return True
    if _is_daily_quota_error(error):
        return False
    message = str(details.get("message", error)).lower()
    return bool(
        re.search(
            r"\b(?:out of credits|insufficient quota|billing hard limit|"
            r"current quota (?:has been )?(?:exceeded|reached)|"
            r"quota (?:is )?(?:exhausted|depleted))\b",
            message,
        )
    )


def _remaining_shared_cooldown(error: RateLimitError) -> float | None:
    response = getattr(error, "response", None)
    with _state_lock:
        if (
            _cooldown_error is None
            or _cooldown_error.response is not response
            or _cooldown_blocked
        ):
            return None
        return max(0.0, _cooldown_until - _monotonic())


def _backoff_delay(retry_index: int) -> float:
    return min(
        max(
            _BASE_RATE_LIMIT_DELAY_SECONDS * (2**retry_index),
            _MIN_RATE_LIMIT_DELAY_SECONDS,
        ),
        MAX_RATE_LIMIT_DELAY_SECONDS,
    )


def _rate_limit_stop_reason(
    error: RateLimitError,
    *,
    retry_index: int,
    max_retries: int,
    server_delay: float | None,
    total_wait: float,
    next_delay: float,
) -> str | None:
    if _is_hard_quota_error(error):
        return "account_quota_exhausted"
    if _is_daily_quota_error(error):
        return "daily_quota_exhausted"
    if server_delay is not None and server_delay > MAX_RATE_LIMIT_DELAY_SECONDS:
        return "provider_reset_exceeds_automatic_wait"
    if total_wait + next_delay > MAX_TOTAL_RATE_LIMIT_WAIT_SECONDS:
        return "automatic_wait_budget_exhausted"
    if retry_index >= max_retries:
        return "retry_attempts_exhausted"
    return None


def _retry_delay(error: RateLimitError, retry_index: int) -> float:
    server_delay = _server_retry_delay(error)
    if server_delay is None:
        return _backoff_delay(retry_index)
    return max(server_delay, _MIN_RATE_LIMIT_DELAY_SECONDS)


async def call_with_rate_limit_backoff(
    call: Callable[..., Awaitable[_T]],
    /,
    *args,
    max_retries: int = MAX_RATE_LIMIT_RETRIES,
    **kwargs,
) -> _T:
    """Serialize provider calls and coordinate retries with shared cooldowns."""
    async with _request_lock():
        await _wait_for_provider_cooldown()
        retry_index = 0
        total_rate_limit_wait = 0.0
        while True:
            try:
                return await call(*args, **kwargs)
            except RateLimitError as error:
                server_delay = _server_retry_delay(error)
                delay = _retry_delay(error, retry_index)
                daily_quota = _is_daily_quota_error(error)
                hard_quota = _is_hard_quota_error(error)
                generation = _remember_rate_limit(
                    error,
                    server_delay
                    if server_delay is not None
                    else (
                        MAX_RATE_LIMIT_DELAY_SECONDS
                        if daily_quota or hard_quota
                        else delay
                    ),
                    blocked=hard_quota or (daily_quota and server_delay is None),
                )
                stop_reason = _rate_limit_stop_reason(
                    error,
                    retry_index=retry_index,
                    max_retries=max_retries,
                    server_delay=server_delay,
                    total_wait=total_rate_limit_wait,
                    next_delay=delay,
                )
                if stop_reason is not None:
                    _logger.warning(
                        "Groq rate limit stopped automatic retries after %d retries "
                        "(reason=%s, provider_reset_seconds=%s).",
                        retry_index,
                        stop_reason,
                        (
                            f"{server_delay:.2f}"
                            if server_delay is not None
                            else "unknown"
                        ),
                    )
                    raise
                _logger.warning(
                    "Groq rate limited the request; retrying in %.2f seconds (%d/%d).",
                    delay,
                    retry_index + 1,
                    max_retries,
                )
                await async_sleep(delay)
                total_rate_limit_wait += delay
                if generation is not None:
                    _clear_cooldown(generation)
                retry_index += 1
            except (APIConnectionError, InternalServerError) as error:
                if retry_index >= max_retries:
                    raise
                delay = _backoff_delay(retry_index)
                _logger.warning(
                    "Groq request failed with %s; retrying in %.2f seconds (%d/%d).",
                    type(error).__name__,
                    delay,
                    retry_index + 1,
                    max_retries,
                )
                await async_sleep(delay)
                retry_index += 1


def _format_retry_delay(delay: float) -> str:
    seconds = max(1, math.ceil(delay))
    if seconds >= 86400:
        days, remainder = divmod(seconds, 86400)
        hours = remainder // 3600
        return f"{days}d {hours}h" if hours else f"{days}d"
    if seconds >= 3600:
        hours, remainder = divmod(seconds, 3600)
        minutes = remainder // 60
        return f"{hours}h {minutes}m"
    if seconds >= 60:
        minutes, remainder = divmod(seconds, 60)
        return f"{minutes}m {remainder}s" if remainder else f"{minutes}m"
    return f"{seconds}s"


def provider_error_message(error: Exception) -> str:
    """Explain provider failures and distinguish quota exhaustion from throttling."""
    if isinstance(error, RateLimitError):
        delay = _server_retry_delay(error)
        shared_remaining = _remaining_shared_cooldown(error)
        if shared_remaining is not None:
            delay = (
                shared_remaining
                if delay is None
                else min(delay, shared_remaining)
            )
        if _is_hard_quota_error(error):
            return (
                "Groq reports that this API key has exhausted its account quota. "
                "Check Groq usage and billing or configure a key with available "
                "quota; restarting Lacuna will not clear a provider quota. "
                "Re-entering the key clears Lacuna's short cooldown."
            )
        if _is_daily_quota_error(error):
            if delay is not None:
                return (
                    "Groq's daily model quota is exhausted. The provider indicates "
                    f"that it resets in {_format_retry_delay(delay)}. You can stop "
                    "this task and retry after the reset; restarting Lacuna will "
                    "not clear the limit."
                )
            return (
                "Groq's daily model quota is exhausted. Check model usage and "
                "quota, then retry after the provider reset; restarting Lacuna "
                "will not clear the limit."
            )
        if delay is not None:
            return (
                "Groq rate limited the request. The next attempt is paused for "
                f"{_format_retry_delay(delay)}. Lacuna coordinates this cooldown "
                "across active tasks; restarting the server will not clear the "
                "provider limit."
            )
        return (
            "Groq rate limited the request after automatic retries. Check your "
            "Groq usage/quota, wait briefly, then submit again. Restarting the "
            "server will not clear the provider limit."
        )
    if isinstance(error, APIConnectionError):
        return (
            "Could not connect to Groq after automatic retries. Check your "
            "network connection, then submit the prompt again."
        )
    if isinstance(error, InternalServerError):
        return (
            "Groq returned repeated server errors. Wait a little, then submit "
            "the prompt again."
        )
    return f"Groq request failed ({type(error).__name__}): {error}"

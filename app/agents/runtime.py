"""Shared agent runtime: retry with backoff, per-call deadline, circuit breaker.

Every agent reuses these so reliability behaviour is identical and tested once.
Time comes from the Clock port, so tests never really sleep.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, TypeVar

from app.ports.interfaces import Clock, PortError, PortTimeout

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.2
    factor: float = 2.0
    max_delay_s: float = 2.0

    def delay(self, attempt: int) -> float:  # attempt is 1-based, delay after that failed attempt
        return min(self.max_delay_s, self.base_delay_s * self.factor ** (attempt - 1))


class CircuitOpen(PortError):
    def __init__(self):
        super().__init__("circuit open", retryable=False)


class CircuitBreaker:
    """Opens after `threshold` consecutive failures; half-opens after `cooldown_s`.

    Protects latency: when the model provider is down we skip straight to the
    rules fallback instead of making every call wait out timeouts.
    """

    def __init__(self, clock: Clock, threshold: int = 5, cooldown_s: float = 30.0):
        self.clock, self.threshold, self.cooldown_s = clock, threshold, cooldown_s
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        return self.clock.monotonic() - self._opened_at < self.cooldown_s

    def record_success(self) -> None:
        self._failures, self._opened_at = 0, None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.threshold:
            self._opened_at = self.clock.monotonic()


async def call_with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    clock: Clock,
    breaker: CircuitBreaker | None = None,
    deadline_s: float | None = None,
) -> tuple[T, int]:
    """Returns (result, attempts). Retries only retryable PortErrors, never past `deadline_s` total."""
    start = clock.monotonic()
    attempt = 0
    while True:
        if breaker and breaker.is_open:
            raise CircuitOpen()
        attempt += 1
        try:
            result = await fn()
        except PortError as e:
            if breaker:
                breaker.record_failure()
            out_of_budget = deadline_s is not None and clock.monotonic() - start + policy.delay(attempt) >= deadline_s
            if not e.retryable or attempt >= policy.max_attempts or out_of_budget:
                raise
            await clock.sleep(policy.delay(attempt))
        else:
            if breaker:
                breaker.record_success()
            return result, attempt

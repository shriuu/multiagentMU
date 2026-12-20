"""Model wrapper used by every agent: model fallback chain, per-route circuit breaker and cost tracking.

It implements the `LLMClient` port, so agents need no change: pass a `FallbackLLM` where they take `llm`.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from typing import AsyncIterator

from app.agents.runtime import CircuitBreaker
from app.ports.interfaces import Clock, LLMClient, LLMRequest, LLMResponse, PortError, PortTimeout


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""
    input: float
    output: float
    cache_read: float


# Source: platform.claude.com/docs/en/about-claude/pricing, read 2026-12-20. Cache writes are not tracked.
# Haiku 5.5 is the under-100k-token prompt tier.
PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10),
    "claude-opus-5-5": Price(4.00, 20.00, 0.20),
}


def cost_of(resp: LLMResponse, prices: dict[str, Price] = PRICES) -> float:
    """`input_tokens` means uncached input; cache reads are in `cached_input_tokens`."""
    p = prices.get(resp.model)
    if p is None:
        return 0.0
    return (resp.input_tokens * p.input + resp.output_tokens * p.output + resp.cached_input_tokens * p.cache_read) / 1e6


@dataclass
class Route:
    model: str
    client: LLMClient


@dataclass
class Usage:
    calls: int = 0
    failures: int = 0
    fallbacks: int = 0  # answered by a route other than the first
    unpriced: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    by_model: dict[str, float] = field(default_factory=dict)


class FallbackLLM:
    """Tries each route in order. A route whose breaker is open is skipped without waiting for its timeout.

    Each route gets the caller's `timeout_s`; the orchestrator's stage timeout bounds the total.
    """

    def __init__(self, routes: list[Route], *, clock: Clock, prices: dict[str, Price] = PRICES,
                 threshold: int = 5, cooldown_s: float = 30.0):
        if not routes:
            raise ValueError("need at least one route")
        self.routes, self.prices, self.usage = routes, prices, Usage()
        self._breakers = [CircuitBreaker(clock, threshold, cooldown_s) for _ in routes]

    async def complete(self, req: LLMRequest, *, timeout_s: float) -> LLMResponse:
        errors: list[PortError] = []
        for i, (route, breaker) in enumerate(zip(self.routes, self._breakers)):
            if breaker.is_open:
                continue
            try:
                resp = await asyncio.wait_for(
                    route.client.complete(replace(req, model=route.model), timeout_s=timeout_s), timeout_s)
            except (PortError, asyncio.TimeoutError) as e:
                breaker.record_failure()
                self.usage.failures += 1
                errors.append(e if isinstance(e, PortError) else PortTimeout())
                continue
            breaker.record_success()
            return self._account(resp, fallback=i > 0)
        if not errors:
            raise PortError("all model routes are circuit-open", retryable=False)
        raise PortError(f"all model routes failed: {errors[-1]}", retryable=any(e.retryable for e in errors))

    def _account(self, resp: LLMResponse, *, fallback: bool) -> LLMResponse:
        cost = resp.cost_usd or cost_of(resp, self.prices)
        u = self.usage
        u.calls += 1
        u.fallbacks += fallback
        u.unpriced += resp.model not in self.prices and not resp.cost_usd
        u.input_tokens += resp.input_tokens
        u.output_tokens += resp.output_tokens
        u.cost_usd += cost
        u.by_model[resp.model] = u.by_model.get(resp.model, 0.0) + cost
        return replace(resp, cost_usd=cost)

    async def stream(self, req: LLMRequest, *, timeout_s: float) -> AsyncIterator[str]:
        """Falls back only before the first chunk; a half-sent answer is never restarted on another model."""
        last: PortError | None = None
        for route, breaker in zip(self.routes, self._breakers):
            if breaker.is_open:
                continue
            started = False
            chunks = route.client.stream(replace(req, model=route.model), timeout_s=timeout_s).__aiter__()
            try:
                while True:
                    try:  # the timeout applies to each chunk, so a hung model cannot stall the caller
                        chunk = await asyncio.wait_for(chunks.__anext__(), timeout_s)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        raise PortTimeout() from None
                    started = True
                    yield chunk
                breaker.record_success()
                return
            except PortError as e:
                breaker.record_failure()
                if started:
                    raise
                last = e
        raise last or PortError("all model routes are circuit-open", retryable=False)

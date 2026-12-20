"""app/llm.py: model fallback chain, per-route circuit breaker, cost tracking, streaming fallback."""
import asyncio
import time

import pytest

from app.llm import PRICES, FallbackLLM, Price, Route, cost_of
from app.ports.fakes import FakeClock, FakeLLM, FaultPlan
from app.ports.interfaces import LLMRequest, LLMResponse, PortError
from tests.platform._support import HangingLLM, ScriptedLLM

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
REQ = LLMRequest(system="sys", user="user", model="ignored")


def chain(primary, secondary, *, clock=None, **kw) -> FallbackLLM:
    return FallbackLLM([Route(HAIKU, primary), Route(SONNET, secondary)], clock=clock or FakeClock(), **kw)


def complete(llm: FallbackLLM, timeout_s: float = 5.0) -> LLMResponse:
    return asyncio.run(llm.complete(REQ, timeout_s=timeout_s))


def collect(llm: FallbackLLM, timeout_s: float = 5.0) -> str:
    async def go():
        return "".join([c async for c in llm.stream(REQ, timeout_s=timeout_s)])

    return asyncio.run(go())


# --- complete(): fallback -----------------------------------------------------------------------

def test_primary_answers_without_fallback():
    primary, secondary = FakeLLM(["from haiku"]), FakeLLM(["from sonnet"])
    llm = chain(primary, secondary)
    resp = complete(llm)
    assert resp.text == "from haiku" and resp.model == HAIKU
    assert secondary.requests == []
    assert llm.usage.calls == 1 and llm.usage.fallbacks == 0 and llm.usage.failures == 0


@pytest.mark.parametrize("fault", ["error", "fatal", "timeout"])
def test_falls_back_to_second_route_on_port_error_and_timeout(fault):
    primary = FakeLLM(["never used"], faults=FaultPlan(fault))
    secondary = FakeLLM(["from sonnet"])
    llm = chain(primary, secondary)
    resp = complete(llm)
    assert resp.text == "from sonnet" and resp.model == SONNET
    assert secondary.requests[0].model == SONNET  # the route's model is put on the request
    assert llm.usage.failures == 1 and llm.usage.fallbacks == 1


def test_falls_back_when_a_route_hangs_past_its_timeout():
    llm = chain(HangingLLM(hang_s=30.0), FakeLLM(["from sonnet"]))
    started = time.monotonic()
    resp = complete(llm, timeout_s=0.05)
    assert resp.text == "from sonnet"
    assert time.monotonic() - started < 5.0  # the hang was cut off, not waited out
    assert llm.usage.failures == 1


def test_all_routes_failing_raises_port_error_retryable_when_any_was_retryable():
    llm = chain(FakeLLM(faults=FaultPlan("error")), FakeLLM(faults=FaultPlan("timeout")))
    with pytest.raises(PortError) as info:
        complete(llm)
    assert "all model routes failed" in str(info.value)
    assert info.value.retryable is True
    assert llm.usage.failures == 2 and llm.usage.calls == 0


def test_all_routes_failing_permanently_is_not_retryable():
    llm = chain(FakeLLM(faults=FaultPlan("fatal")), FakeLLM(faults=FaultPlan("fatal")))
    with pytest.raises(PortError) as info:
        complete(llm)
    assert info.value.retryable is False


def test_empty_route_list_is_rejected():
    with pytest.raises(ValueError):
        FallbackLLM([], clock=FakeClock())


# --- circuit breaker ----------------------------------------------------------------------------

def test_open_breaker_skips_route_without_calling_it():
    clock = FakeClock()
    primary = FakeLLM(["haiku back"], faults=FaultPlan("error", "error"))
    secondary = FakeLLM(["sonnet"] * 3)
    llm = chain(primary, secondary, clock=clock, threshold=2, cooldown_s=30.0)

    assert complete(llm).text == "sonnet"          # failure 1
    assert complete(llm).text == "sonnet"          # failure 2 opens the breaker
    assert primary.faults.calls == 2

    assert complete(llm).text == "sonnet"          # breaker open: primary is not touched at all
    assert primary.faults.calls == 2
    assert len(secondary.requests) == 3


def test_breaker_half_opens_after_cooldown_and_closes_on_success():
    clock = FakeClock()
    primary = FakeLLM(["haiku back"], faults=FaultPlan("error", "error"))
    llm = chain(primary, FakeLLM(["sonnet"] * 3), clock=clock, threshold=2, cooldown_s=30.0)
    complete(llm)
    complete(llm)
    clock.now += 29.0
    assert complete(llm).model == SONNET           # still cooling down
    clock.now += 2.0                               # past cooldown: primary is tried again
    resp = complete(llm)
    assert resp.model == HAIKU and resp.text == "haiku back"
    assert primary.faults.calls == 3


def test_every_breaker_open_raises_non_retryable_circuit_error():
    llm = chain(FakeLLM(faults=FaultPlan("error")), FakeLLM(faults=FaultPlan("error")), threshold=1)
    with pytest.raises(PortError):
        complete(llm)                              # both routes fail once, both breakers open
    with pytest.raises(PortError) as info:
        complete(llm)
    assert "circuit-open" in str(info.value)
    assert info.value.retryable is False


# --- cost tracking -------------------------------------------------------------------------------

def test_cost_is_computed_from_prices_per_million_tokens():
    # 1M uncached input, 1M output, 1M cache-read for haiku: 0.10 + 0.50 + 0.01
    llm = chain(ScriptedLLM(input_tokens=1_000_000, output_tokens=1_000_000, cached_input_tokens=1_000_000),
                FakeLLM())
    resp = complete(llm)
    assert resp.cost_usd == pytest.approx(0.61)
    assert llm.usage.cost_usd == pytest.approx(0.61)
    assert llm.usage.by_model == {HAIKU: pytest.approx(0.61)}
    assert (llm.usage.input_tokens, llm.usage.output_tokens) == (1_000_000, 1_000_000)


def test_cost_of_uses_the_given_price_table():
    resp = LLMResponse(text="x", model="m", input_tokens=2_000_000, output_tokens=500_000, cached_input_tokens=0)
    assert cost_of(resp, {"m": Price(input=3.0, output=6.0, cache_read=0.0)}) == pytest.approx(6.0 + 3.0)
    assert cost_of(resp, {}) == 0.0                # unknown model: not priced, costs nothing


def test_provider_reported_cost_wins_over_table():
    llm = chain(ScriptedLLM(input_tokens=1_000_000, cost_usd=0.42), FakeLLM())
    assert complete(llm).cost_usd == pytest.approx(0.42)


def test_unpriced_model_is_counted_and_costs_zero():
    llm = FallbackLLM([Route("mystery-model", ScriptedLLM(input_tokens=5_000_000))], clock=FakeClock())
    assert complete(llm).cost_usd == 0.0
    assert llm.usage.unpriced == 1 and llm.usage.cost_usd == 0.0


def test_prices_table_has_the_three_routed_models():
    assert set(PRICES) == {HAIKU, SONNET, "claude-opus-5-5"}


# --- stream(): fall back only before the first chunk --------------------------------------------

def test_stream_falls_back_when_the_first_route_fails_before_any_chunk():
    llm = chain(FakeLLM(faults=FaultPlan("error")), FakeLLM(["hello from sonnet"]))
    assert collect(llm) == "hello from sonnet"


def test_stream_never_restarts_a_half_sent_answer_on_another_model():
    class Dropping:
        def __init__(self):
            self.requests = []

        async def complete(self, req, *, timeout_s):  # pragma: no cover - not used by stream
            raise AssertionError

        async def stream(self, req, *, timeout_s):
            self.requests.append(req)
            yield "partial "
            raise PortError("connection reset", retryable=True)

    secondary = FakeLLM(["should not be used"])
    llm = chain(Dropping(), secondary)

    async def go():
        got = []
        with pytest.raises(PortError, match="connection reset"):
            async for chunk in llm.stream(REQ, timeout_s=5.0):
                got.append(chunk)
        return got

    assert asyncio.run(go()) == ["partial "]
    assert secondary.requests == []


def test_stream_with_every_route_failing_raises():
    llm = chain(FakeLLM(faults=FaultPlan("fatal")), FakeLLM(faults=FaultPlan("error")))
    with pytest.raises(PortError):
        collect(llm)


def test_stream_enforces_the_caller_timeout_on_a_hanging_route():
    """A route that never sends its first chunk must be cut off at timeout_s and the next route used."""
    llm = chain(HangingLLM(hang_s=30.0), FakeLLM(["from sonnet"]))

    async def go():
        return "".join([c async for c in llm.stream(REQ, timeout_s=0.05)])

    # Bounded by the test itself so a hang shows up as a failure, not a stuck run.
    async def bounded():
        return await asyncio.wait_for(go(), 3.0)

    assert asyncio.run(bounded()) == "from sonnet"

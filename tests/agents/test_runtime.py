import asyncio

import pytest

from app.agents.runtime import CircuitBreaker, CircuitOpen, RetryPolicy, call_with_retry
from app.memory.working import OwnershipError, WorkingMemory
from app.ports.fakes import FakeClock
from app.ports.interfaces import PortError, PortTimeout


def run(c):
    return asyncio.run(c)


def flaky(*faults):
    seq = list(faults)

    async def fn():
        f = seq.pop(0) if seq else None
        if f:
            raise f
        return "ok"
    return fn


def test_retries_then_succeeds_and_backs_off_without_real_sleep():
    clock = FakeClock()
    res, attempts = run(call_with_retry(flaky(PortTimeout(), PortError("x", retryable=True)),
                                        policy=RetryPolicy(max_attempts=3, base_delay_s=0.1), clock=clock))
    assert (res, attempts) == ("ok", 3)
    assert clock.now == pytest.approx(0.1 + 0.2)


def test_non_retryable_raises_immediately():
    clock = FakeClock()
    with pytest.raises(PortError):
        run(call_with_retry(flaky(PortError("bad", retryable=False)), policy=RetryPolicy(), clock=clock))
    assert clock.now == 0


def test_attempts_exhausted_raises():
    with pytest.raises(PortTimeout):
        run(call_with_retry(flaky(PortTimeout(), PortTimeout()), policy=RetryPolicy(max_attempts=2), clock=FakeClock()))


def test_deadline_stops_retries_early():
    clock = FakeClock()
    with pytest.raises(PortTimeout):
        run(call_with_retry(flaky(*[PortTimeout()] * 10), policy=RetryPolicy(max_attempts=10, base_delay_s=1, max_delay_s=1),
                            clock=clock, deadline_s=2.5))
    assert clock.now <= 2.5


def test_backoff_capped():
    p = RetryPolicy(base_delay_s=1, factor=10, max_delay_s=3)
    assert [p.delay(i) for i in (1, 2, 3)] == [1, 3, 3]


def test_breaker_opens_then_half_opens():
    clock = FakeClock()
    b = CircuitBreaker(clock, threshold=2, cooldown_s=10)
    for _ in range(2):
        with pytest.raises(PortError):
            run(call_with_retry(flaky(PortError("x")), policy=RetryPolicy(max_attempts=1), clock=clock, breaker=b))
    with pytest.raises(CircuitOpen):
        run(call_with_retry(flaky(), policy=RetryPolicy(), clock=clock, breaker=b))
    clock.now = 11
    assert run(call_with_retry(flaky(), policy=RetryPolicy(), clock=clock, breaker=b))[0] == "ok"
    assert not b.is_open


def test_working_memory_single_owner_and_json_only():
    m = WorkingMemory("c1")
    m.write("cleaner", "roles", {"a": "student"})
    m.write("cleaner", "roles", {"a": "parent"})  # owner may overwrite
    with pytest.raises(OwnershipError):
        m.write("extractor", "roles", {})
    with pytest.raises(TypeError):
        m.write("cleaner", "bad", object())
    snap = m.snapshot()
    snap["roles"]["a"] = "hacked"
    assert m.read("roles") == {"a": "parent"}  # snapshot is a copy

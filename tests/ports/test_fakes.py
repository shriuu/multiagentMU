import asyncio

import pytest

from app.ports import interfaces as I
from app.ports.fakes import (FakeCache, FakeClock, FakeEmbedder, FakeLeadStore, FakeLLM, FakeQueue, FakeSTT,
                             FakeVectorStore, FaultPlan, SystemClock)


def run(c):
    return asyncio.run(c)


@pytest.mark.parametrize("obj,proto", [
    (FakeLLM(), I.LLMClient), (FakeSTT([]), I.SpeechToText), (FakeEmbedder(), I.Embedder),
    (FakeVectorStore(), I.VectorStore), (FakeLeadStore(), I.LeadStore), (FakeCache(), I.ResultCache),
    (FakeQueue(), I.JobQueue), (FakeClock(), I.Clock), (SystemClock(), I.Clock),
])
def test_fakes_satisfy_ports(obj, proto):
    assert isinstance(obj, proto)


def test_llm_fault_script_then_success():
    llm = FakeLLM(["a"], faults=FaultPlan("timeout", "error", "ok"))
    req = I.LLMRequest(system="s", user="u", model="m")
    with pytest.raises(I.PortTimeout):
        run(llm.complete(req, timeout_s=1))
    with pytest.raises(I.PortError) as e:
        run(llm.complete(req, timeout_s=1))
    assert e.value.retryable
    assert run(llm.complete(req, timeout_s=1)).text == "a"


def test_llm_slow_call_times_out():
    llm = FakeLLM(delay_s=0.5)
    with pytest.raises(I.PortTimeout):
        run(llm.complete(I.LLMRequest(system="s", user="u", model="m"), timeout_s=0.01))


def test_llm_stream_reassembles():
    llm = FakeLLM(["x" * 40])
    async def go():
        return "".join([c async for c in llm.stream(I.LLMRequest(system="s", user="u", model="m"), timeout_s=1)])
    assert run(go()) == "x" * 40


def test_vector_store_ranks_and_filters():
    emb, vs = FakeEmbedder(), FakeVectorStore()
    async def go():
        docs = {"a": "fees too high loan", "b": "relocation to delhi", "c": "fees and scholarship"}
        for id, t in docs.items():
            await vs.upsert("calls", id, (await emb.embed([t], timeout_s=1))[0], {"lead": "L1" if id != "b" else "L2"})
        q = (await emb.embed(["fees loan"], timeout_s=1))[0]
        top = await vs.query("calls", q, k=3)
        only_l2 = await vs.query("calls", q, k=3, flt={"lead": "L2"})
        return top, only_l2
    top, only_l2 = run(go())
    assert top[0].id == "a" and [h.id for h in only_l2] == ["b"]


def test_embedder_deterministic_and_normalised():
    a = run(FakeEmbedder().embed(["Fees kitni hai"], timeout_s=1))[0]
    assert a == run(FakeEmbedder().embed(["fees kitni hai"], timeout_s=1))[0]
    assert abs(sum(x * x for x in a) - 1) < 1e-9


def test_lead_store_optimistic_concurrency():
    s = FakeLeadStore()
    assert run(s.put("L", {"x": 1}, expected_version=None)) == 1
    assert run(s.put("L", {"x": 2}, expected_version=1)) == 2
    with pytest.raises(I.PortError):
        run(s.put("L", {"x": 3}, expected_version=1))
    assert run(s.get("L"))["x"] == 2 and run(s.get("nope")) is None
    with pytest.raises(I.PortError):  # create-only-if-absent: second creator loses
        run(s.put("L", {"x": 9}, expected_version=None))
    assert run(s.delete("L")) is True and run(s.delete("L")) is False and run(s.get("L")) is None


def test_cache_ttl_uses_clock():
    clock = FakeClock()
    c = FakeCache(clock)
    run(c.set("k", "v", ttl_s=10))
    assert run(c.get("k")) == "v"
    clock.now = 10
    assert run(c.get("k")) is None


def test_queue_dedupes():
    q = FakeQueue()
    assert run(q.publish("t", {"a": 1}, dedupe_key="k")) is True
    assert run(q.publish("t", {"a": 1}, dedupe_key="k")) is False
    assert len(q.messages) == 1


def test_fake_clock_sleep_is_instant():
    c = FakeClock()
    run(c.sleep(30))
    assert c.monotonic() == 30


def test_vector_delete_where_removes_only_matching():
    vs = FakeVectorStore()
    async def go():
        for id, lead in [("a", "L1"), ("b", "L1"), ("c", "L2")]:
            await vs.upsert("e", id, [1.0], {"lead_id": lead})
        n = await vs.delete_where("e", {"lead_id": "L1"})
        return n, await vs.query("e", [1.0], k=5)
    n, rest = run(go())
    assert n == 2 and [h.id for h in rest] == ["c"]

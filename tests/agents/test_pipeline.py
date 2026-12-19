"""Integration: Person A's agents composed with memory, all on fakes, with failure injection."""
import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from app.agents.cleaner import CleanerAgent
from app.agents.extractor import ExtractorAgent
from app.agents.objections import ObjectionAgent
from app.agents.pipeline import PersonAPipeline
from app.agents.scorer import ScorerAgent
from app.contracts.cleaner import CleanerInput, RawSegment
from app.contracts.objections import Category as C
from app.memory.service import MemoryService
from app.ports.fakes import FakeAnalytics, FakeClock, FakeEmbedder, FakeLeadStore, FakeLLM, FakeVectorStore, FaultPlan

T0 = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
CALL1 = [("Counsellor", "Namaste, thanks for calling about the MBA programme."),
         ("Parent", "Mera beta MBA karna chahta hai. Fees bahut zyada hai, hum itna afford nahi kar sakte. Hamara budget dedh lakh tak hai."),
         ("Parent", "Ghar pe puchna padega. Fees kitni hai exactly?"),
         ("Counsellor", "We have loan partners, I will send the details.")]
CALL2 = [("Counsellor", "Hello again, any questions?"),
         ("Parent", "Fees ab bhi mehnga lag raha hai. How do I apply? Admission process kya hai?")]


def raw(call_id, rows):
    return CleanerInput(call_id=call_id, segments=[RawSegment(speaker_label=l, text=t) for l, t in rows])


def run(c):
    return asyncio.run(c)


def build(clock=None, memory=True, llm=None, **over):
    clock = clock or FakeClock()
    mem = MemoryService(clock=clock, leads=FakeLeadStore(), vectors=FakeVectorStore(), embedder=FakeEmbedder()) if memory else None
    p = PersonAPipeline(cleaner=CleanerAgent(clock=clock), extractor=over.get("extractor") or ExtractorAgent(clock=clock, llm=llm),
                        scorer=over.get("scorer") or ScorerAgent(clock=clock, analytics=FakeAnalytics()),
                        objections=over.get("objections") or ObjectionAgent(clock=clock, llm=llm), memory=mem)
    return p, mem


def test_full_flow_rules_only_hinglish_call():
    p, mem = build()
    a = run(p.analyse(raw("c1", CALL1), lead_id="L1", as_of=T0))
    assert a.status == "ok" and a.errors == [] and not a.needs_human
    assert a.extractor.output.budget.value.max_amount == 150000
    assert {o.category for o in a.objections.output.objections} >= {C.FEES, C.FAMILY_APPROVAL}
    assert a.scorer.output.score > 0 and a.memory.stored and a.memory.episode_indexed
    assert set(a.working) >= {"speaker_roles", "cleaned_transcript_hash", "lead_facts", "intent", "objections"}


def test_second_call_sees_memory_recurring_objection_and_trend():
    p, mem = build()
    run(p.analyse(raw("c1", CALL1), lead_id="L1", as_of=T0))
    a2 = run(p.analyse(raw("c2", CALL2), lead_id="L1", as_of=T0 + timedelta(days=7)))
    assert a2.context.known and C.FEES in a2.context.prior_categories and a2.context.facts["budget"].value["max_amount"] == 150000
    fee = next(o for o in a2.objections.output.objections if o.category is C.FEES)
    assert fee.recurring
    prof = run(mem.leads.get("L1"))
    assert prof["call_ids"] == ["c1", "c2"] and len(prof["intents"]) == 2
    assert a2.context.known and run(mem.load_context("L1", as_of=T0 + timedelta(days=8))).trend in ("up", "down", "flat")


def test_reanalysing_same_call_is_idempotent_for_memory_and_results():
    p, mem = build()
    a = run(p.analyse(raw("c1", CALL1), lead_id="L1", as_of=T0))
    b = run(p.analyse(raw("c1", CALL1), lead_id="L1", as_of=T0))
    assert b.memory.already_recorded and run(mem.leads.get("L1"))["call_ids"] == ["c1"]
    assert a.objections.output.objections == b.objections.output.objections and not any(o.recurring for o in b.objections.output.objections)


def test_scorer_and_objections_run_in_parallel():
    clock_real = FakeClock()
    s_llm = FakeLLM([json.dumps({"signals": []})], delay_s=0.15)
    o_llm = FakeLLM([json.dumps({"objections": []})], delay_s=0.15)
    p, _ = build(scorer=ScorerAgent(clock=clock_real, llm=s_llm), objections=ObjectionAgent(clock=clock_real, llm=o_llm), memory=False)
    t0 = time.perf_counter()
    a = run(p.analyse(raw("c1", CALL1), lead_id=None, as_of=T0))
    elapsed = time.perf_counter() - t0
    assert a.scorer.output and a.objections.output and elapsed < 0.27  # sequential would be >= 0.30


def test_unusable_transcript_stops_with_actionable_reason_and_stores_nothing():
    p, mem = build()
    a = run(p.analyse(raw("c1", [("student", "hello"), ("counsellor", "hi")]), lead_id="L1", as_of=T0))
    assert a.status == "failed" and "too short" in a.stop_reason and a.extractor is None and run(mem.leads.get("L1")) is None


def test_unmasked_input_stops():
    p, _ = build()
    inp = CleanerInput(call_id="u", masked=False, segments=[RawSegment(speaker_label="student", text="my number is 9876543210")])
    a = run(p.analyse(inp, lead_id="L1", as_of=T0))
    assert a.status == "failed" and "not masked" in a.stop_reason


def test_model_outage_everywhere_degrades_but_still_answers_and_escalates():
    llm = FakeLLM(faults=FaultPlan(*["fatal"] * 20))
    clock = FakeClock()
    p, _ = build(clock, extractor=ExtractorAgent(clock=clock, llm=llm),
                 scorer=ScorerAgent(clock=clock, llm=llm, analytics=FakeAnalytics()), objections=ObjectionAgent(clock=clock, llm=llm))
    refund = [("Counsellor", "Hello"), ("Student", "Aapne mujhe misleading information di thi, I want a refund and my money back please.")]
    a = run(p.analyse(raw("c3", refund), lead_id="L9", as_of=T0))
    assert a.status == "degraded" and a.needs_human and a.objections.output.needs_human
    assert all(r.status.value in ("ok", "degraded") for r in (a.cleaner, a.extractor, a.scorer, a.objections))


class Crashing:
    async def run(self, *a, **k):
        raise RuntimeError("boom")


def test_crashing_agent_is_contained_and_others_survive():
    p, _ = build(scorer=Crashing())
    a = run(p.analyse(raw("c1", CALL1), lead_id="L1", as_of=T0))
    assert a.scorer is None and a.objections.output and a.extractor.output and a.status == "degraded"
    assert any("scorer crashed" in e for e in a.errors)


def test_memory_outage_does_not_fail_or_slow_the_analysis():
    clock = FakeClock()
    class Down(FakeLeadStore):
        async def get(self, lead_id):
            from app.ports.interfaces import PortError
            raise PortError("db down", retryable=False)
    mem = MemoryService(clock=clock, leads=Down(), vectors=FakeVectorStore(), embedder=FakeEmbedder())
    p = PersonAPipeline(cleaner=CleanerAgent(clock=clock), extractor=ExtractorAgent(clock=clock), scorer=ScorerAgent(clock=clock),
                        objections=ObjectionAgent(clock=clock), memory=mem)
    a = run(p.analyse(raw("c1", CALL1), lead_id="L1", as_of=T0))
    assert a.status == "degraded" and a.context.degraded and a.memory and not a.memory.stored
    assert a.extractor.output.budget.value.max_amount == 150000 and a.objections.output.objections


def test_many_leads_concurrently_are_isolated():
    p, mem = build()
    async def go():
        return await asyncio.gather(*[p.analyse(raw(f"c{i}", CALL1 if i % 2 else CALL2), lead_id=f"L{i}", as_of=T0) for i in range(20)])
    results = run(go())
    assert all(r.status == "ok" for r in results)
    for i in range(20):
        assert run(mem.leads.get(f"L{i}"))["call_ids"] == [f"c{i}"]


@pytest.mark.latency
def test_pipeline_rules_only_latency_budget():
    p, _ = build()
    big = [("Counsellor" if i % 2 == 0 else "Parent", "Fees kitni hai? Ghar pe puchna padega. Budget dedh lakh tak hai, loan chahiye.") for i in range(300)]
    t0 = time.perf_counter()
    a = run(p.analyse(raw("big", big), lead_id="L1", as_of=T0))
    assert a.status in ("ok", "degraded") and time.perf_counter() - t0 < 2.0

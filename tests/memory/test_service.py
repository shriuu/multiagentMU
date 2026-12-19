import asyncio
import json

import pytest
from hypothesis import given, settings, strategies as st

from app.agents.runtime import CircuitBreaker, RetryPolicy
from app.contracts import Status, Transcript
from app.contracts.objections import Category as C, Escalation
from app.memory.service import MemoryService, NAMESPACE
from app.ports.fakes import FakeClock, FakeEmbedder, FakeLeadStore, FakeVectorStore, FaultPlan
from app.ports.interfaces import PortError

from .helpers import at, extracted, objections, result, scoring


def run(c):
    return asyncio.run(c)


def tr(call_id, text, ):
    return Transcript.from_text(call_id, f"[0] counsellor: hello thanks for calling\n[1] student: {text}\n")


class FlakyStore(FakeLeadStore):
    def __init__(self, faults=None, yield_between=False):
        super().__init__()
        self.faults, self.yield_between = faults or FaultPlan(), yield_between

    async def get(self, lead_id):
        self.faults.hit()
        row = await super().get(lead_id)
        if self.yield_between:
            await asyncio.sleep(0)  # let another writer slip in between read and write
        return row


class FlakyEmbedder(FakeEmbedder):
    def __init__(self, faults=None):
        super().__init__()
        self.faults = faults or FaultPlan()

    async def embed(self, texts, *, timeout_s):
        self.faults.hit()
        return await super().embed(texts, timeout_s=timeout_s)


def svc(**kw):
    kw.setdefault("clock", FakeClock())
    kw.setdefault("leads", FakeLeadStore())
    kw.setdefault("vectors", FakeVectorStore())
    kw.setdefault("embedder", FakeEmbedder())
    kw.setdefault("retry", RetryPolicy(max_attempts=2, base_delay_s=0.01))
    return MemoryService(**kw)


def remember(s, lead, call, text, day, **kw):
    kw.setdefault("extracted", result(extracted(budget=150000), "extractor"))
    kw.setdefault("scoring", result(scoring(70), "scorer"))
    kw.setdefault("objections", result(objections(C.FEES), "objections"))
    return run(s.remember_call(lead, tr(call, text), at=at(day), **kw))


def test_unknown_lead_context_is_empty_not_error():
    ctx = run(svc().load_context("L1", as_of=at(0)))
    assert not ctx.known and not ctx.degraded and ctx.facts == {} and ctx.prior_categories == []


def test_remember_then_load_gives_facts_history_and_priors():
    s = svc()
    rep = remember(s, "L1", "c1", "fees bahut mehnga hai", 1)
    assert rep.stored and rep.episode_indexed and not rep.episode_pending and "budget" in rep.facts_written
    ctx = run(s.load_context("L1", as_of=at(2), current_call_id="c2"))
    assert ctx.known and ctx.facts["budget"].value["max_amount"] == 150000 and ctx.prior_categories == [C.FEES]
    assert ctx.last_intent.score == 70 and not ctx.had_escalation
    assert run(s.load_context("L1", as_of=at(2), current_call_id="c1")).prior_categories == []  # re-run of c1 ignores itself


def test_duplicate_delivery_is_idempotent():
    s = svc()
    remember(s, "L1", "c1", "fees mehnga", 1)
    rep = remember(s, "L1", "c1", "fees mehnga", 1, extracted=result(extracted(budget=999999), "extractor"))
    assert rep.already_recorded and run(s.load_context("L1", as_of=at(2))).facts["budget"].value["max_amount"] == 150000
    assert len(s.vectors._data[NAMESPACE]) == 1


def test_failed_agent_results_are_not_memorised_degraded_are():
    s = svc()
    from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode
    failed = AgentResult(call_id="c1", idempotency_key="b" * 32, status=Status.FAILED, error=AgentError(code=ErrorCode.TIMEOUT, message="slow"),
                         meta=AgentMeta(agent="extractor", agent_version="1", latency_ms=1))
    rep = remember(s, "L1", "c1", "x y z", 1, extracted=failed, objections=None, scoring=result(scoring(50), "scorer", status=Status.DEGRADED))
    assert rep.stored and rep.facts_written == []
    assert run(s.load_context("L1", as_of=at(2))).last_intent.score == 50


def test_unmasked_transcript_never_stored():
    s = svc()
    t = Transcript(call_id="u", masked=False, turns=tr("u", "my number is 9876543210").turns)
    rep = run(s.remember_call("L1", t, at=at(1)))
    assert not rep.stored and "not masked" in rep.error and run(s.leads.get("L1")) is None and s.vectors._data == {}


def test_concurrent_writers_do_not_lose_updates():
    s = svc(leads=FlakyStore(yield_between=True))
    async def go():
        await asyncio.gather(*[s.remember_call("L1", tr(f"c{i}", f"fees {i}"), at=at(i), scoring=result(scoring(10 * i), "scorer")) for i in range(1, 6)])
    run(go())
    prof = run(s.leads.get("L1"))
    assert sorted(prof["call_ids"]) == [f"c{i}" for i in range(1, 6)] and len(prof["intents"]) == 5


def test_transient_store_errors_retried_permanent_do_not_raise():
    s = svc(leads=FlakyStore(FaultPlan("error")))
    assert remember(s, "L1", "c1", "fees", 1).stored
    bad = svc(leads=FlakyStore(FaultPlan("fatal", "fatal", "fatal")))
    rep = remember(bad, "L1", "c1", "fees", 1)
    assert not rep.stored and "unavailable" in rep.error  # reported, not raised: memory is best effort


def test_store_down_load_context_degrades_without_raising():
    ctx = run(svc(leads=FlakyStore(FaultPlan("fatal", "fatal", "fatal"))).load_context("L1", as_of=at(1)))
    assert ctx.degraded and not ctx.known and ctx.notes


def test_store_circuit_breaker_short_circuits():
    clock = FakeClock()
    store = FlakyStore(FaultPlan(*["fatal"] * 10))
    s = svc(clock=clock, leads=store, store_breaker=CircuitBreaker(clock, threshold=1, cooldown_s=60))
    run(s.load_context("L1", as_of=at(1)))
    calls = store.faults.calls
    ctx = run(s.load_context("L2", as_of=at(1)))
    assert store.faults.calls == calls and ctx.degraded


def test_embedder_down_keeps_profile_and_queues_pending_then_reindex_recovers():
    emb = FlakyEmbedder(FaultPlan("fatal"))  # only the indexing call fails
    s = svc(embedder=emb)
    rep = remember(s, "L1", "c1", "fees bahut mehnga hai", 1)
    assert rep.stored and rep.episode_pending and not rep.episode_indexed
    assert run(s.recall("L1", "fees mehnga", as_of=at(2))) == []
    prof = run(s.leads.get("L1"))
    assert [p["call_id"] for p in prof["pending_episodes"]] == ["c1"]
    assert run(s.reindex_pending("L1", as_of=at(3))) == 1
    hits = run(s.recall("L1", "fees mehnga", as_of=at(3)))
    assert [h.call_id for h in hits] == ["c1"] and run(s.leads.get("L1"))["pending_episodes"] == []
    assert run(s.reindex_pending("L1", as_of=at(3))) == 0


def test_recall_same_lead_has_summary_and_ranks_by_similarity_and_recency():
    s = svc()
    remember(s, "L1", "old", "fees bahut mehnga hai loan chahiye", 1)
    remember(s, "L1", "new", "fees bahut mehnga hai loan chahiye", 100)
    remember(s, "L1", "other", "placement guarantee college relocation hostel", 100)
    hits = run(s.recall("L1", "फीस महंगा लोन", as_of=at(101), k=3))
    assert [h.call_id for h in hits][:2] == ["new", "old"] and hits[0].summary and "fees" in hits[0].summary
    assert hits[0].score > hits[1].score and all(h.same_lead for h in hits)


def test_global_recall_is_anonymised_excludes_own_lead_and_has_no_text():
    s = svc()
    remember(s, "L1", "c1", "fees bahut mehnga hai", 1)
    remember(s, "L2", "c2", "fees bahut mehnga hai loan", 1, objections=result(objections(C.FEES, C.SCHOLARSHIP_OR_LOAN), "objections"))
    hits = run(s.recall("L1", "fees mehnga", as_of=at(2), scope="global"))
    assert len(hits) == 1 and not hits[0].same_lead and hits[0].summary is None
    assert hits[0].call_id not in ("c1", "c2") and len(hits[0].call_id) == 12 and C.SCHOLARSHIP_OR_LOAN in hits[0].categories
    assert "L2" not in hits[0].model_dump_json() and "mehnga" not in hits[0].model_dump_json()


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["L1", "L2", "L3"]), st.sampled_from(["fees mehnga", "loan chahiye", "placement kya hai", "ghar pe puchna"])),
                min_size=1, max_size=12))
def test_property_lead_scope_recall_never_leaks_other_leads(rows):
    s = svc()
    for i, (lead, txt) in enumerate(rows):
        remember(s, lead, f"c{i}", txt, i)
    for lead in ("L1", "L2", "L3"):
        mine = {f"c{i}" for i, (l, _) in enumerate(rows) if l == lead}
        got = {h.call_id for h in run(s.recall(lead, "fees loan placement ghar", as_of=at(50), k=10))}
        assert got <= mine


def test_forget_erases_profile_and_all_episodes_only_for_that_lead():
    s = svc()
    for i in range(3):
        remember(s, "L1", f"c{i}", f"fees {i}", i)
    remember(s, "L2", "x1", "fees", 1)
    rep = run(s.forget("L1"))
    assert rep.profile_deleted and rep.episodes_deleted == 3
    assert not run(s.load_context("L1", as_of=at(5))).known and run(s.recall("L1", "fees", as_of=at(5))) == []
    assert run(s.load_context("L2", as_of=at(5))).known and len(run(s.recall("L2", "fees", as_of=at(5)))) == 1
    assert run(s.forget("L1")).profile_deleted is False  # idempotent


def test_retention_expiry_hides_then_replaces_profile():
    s = svc(retention_days=30)
    remember(s, "L1", "c1", "fees", 1)
    assert run(s.load_context("L1", as_of=at(20))).known
    assert not run(s.load_context("L1", as_of=at(40))).known
    remember(s, "L1", "c2", "fees", 40, extracted=result(extracted(budget=777), "extractor"))
    ctx = run(s.load_context("L1", as_of=at(41)))
    assert ctx.known and ctx.facts["budget"].value["max_amount"] == 777 and ctx.facts["budget"].history == []


def test_context_with_query_includes_similar_and_degrades_when_vectors_fail():
    s = svc()
    remember(s, "L1", "c1", "fees bahut mehnga hai", 1)
    ctx = run(s.load_context("L1", as_of=at(2), current_call_id="c2", query_text="fees mehnga", k=2))
    assert [h.call_id for h in ctx.similar] == ["c1"]
    s2 = svc(embedder=FlakyEmbedder(FaultPlan("ok", "fatal")))  # indexing works, the later query embedding fails
    remember(s2, "L1", "c1", "fees", 1)
    ctx2 = run(s2.load_context("L1", as_of=at(2), query_text="fees"))
    assert ctx2.known and ctx2.degraded and ctx2.facts


def test_escalation_flag_persists_in_context():
    s = svc()
    remember(s, "L1", "c1", "refund chahiye", 1, objections=result(objections(C.FEES, esc=Escalation.REFUND), "objections"))
    assert run(s.load_context("L1", as_of=at(2))).had_escalation

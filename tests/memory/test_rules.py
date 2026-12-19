import pytest
from hypothesis import given, settings, strategies as st

from app.contracts.objections import Category as C, Escalation
from app.memory import rules
from app.memory.models import FactRecord
from app.contracts import Evidence

from .helpers import at, extracted, objections, scoring


def prof():
    return rules.new_profile("L1", at(0))


def upd(p, call, day, **kw):
    kw.setdefault("extracted", None); kw.setdefault("scoring", None); kw.setdefault("objections", None)
    return rules.update_profile(p, call_id=call, at=at(day), **kw)


def test_first_write_records_facts_with_provenance():
    p, rep = upd(prof(), "c1", 1, extracted=extracted(budget=150000, course="MBA"))
    assert set(p.facts) == {"budget", "course"} and rep.written == ["course", "budget"]
    f = p.facts["budget"]
    assert f.call_id == "c1" and f.evidence.quote == "budget hai" and f.observed_at == at(1) and f.value["max_amount"] == 150000


def test_low_confidence_skipped_and_absence_never_erases():
    p, _ = upd(prof(), "c1", 1, extracted=extracted(budget=150000))
    p2, rep = upd(p, "c2", 2, extracted=extracted(course="MBA", conf=0.4))
    assert "budget" in p2.facts and "course" not in p2.facts and rep.skipped and p2.facts["budget"].value["max_amount"] == 150000
    p3, _ = upd(p2, "c3", 3, extracted=extracted())  # nothing mentioned on this call
    assert p3.facts == p2.facts


def test_newer_observation_replaces_and_old_value_goes_to_history():
    p, _ = upd(prof(), "c1", 1, extracted=extracted(budget=100000))
    p, _ = upd(p, "c2", 5, extracted=extracted(budget=200000))
    f = p.facts["budget"]
    assert f.value["max_amount"] == 200000 and f.call_id == "c2" and [h.value["max_amount"] for h in f.history] == [100000]


def test_late_arriving_older_call_never_overwrites_newer_fact():
    p, _ = upd(prof(), "c9", 9, extracted=extracted(budget=300000))
    p, _ = upd(p, "c1", 1, extracted=extracted(budget=100000))  # processed later, happened earlier
    f = p.facts["budget"]
    assert f.value["max_amount"] == 300000 and f.call_id == "c9" and f.history[0].value["max_amount"] == 100000


def test_same_value_refreshes_without_history():
    p, _ = upd(prof(), "c1", 1, extracted=extracted(budget=100000, conf=0.6))
    p, _ = upd(p, "c2", 4, extracted=extracted(budget=100000, conf=0.9))
    f = p.facts["budget"]
    assert f.history == [] and f.confidence == 0.9 and f.observed_at == at(4) and f.call_id == "c2"


def test_name_is_sticky_unless_clearly_more_confident():
    p, _ = upd(prof(), "c1", 1, extracted=extracted(name="<PERSON_1>", conf=0.7))
    p, _ = upd(p, "c2", 2, extracted=extracted(name="<PERSON_2>", conf=0.8))
    assert p.facts["name"].value["text"] == "<PERSON_1>" and p.facts["name"].history[0].value["text"] == "<PERSON_2>"
    p, _ = upd(p, "c3", 3, extracted=extracted(name="<PERSON_3>", conf=0.95))
    assert p.facts["name"].value["text"] == "<PERSON_3>"


def test_history_bounded_to_five():
    p = prof()
    for i in range(1, 12):
        p, _ = upd(p, f"c{i}", i, extracted=extracted(budget=i * 10000))
    assert len(p.facts["budget"].history) == 5 and p.facts["budget"].value["max_amount"] == 110000


def test_same_call_twice_is_a_noop():
    p, _ = upd(prof(), "c1", 1, extracted=extracted(budget=1), scoring=scoring(80), objections=objections(C.FEES))
    p2, rep = upd(p, "c1", 1, extracted=extracted(budget=999), scoring=scoring(10), objections=objections(C.CREDIBILITY))
    assert rep.already_recorded and p2 == p


def test_objection_and_intent_history_and_trend():
    p = prof()
    p, _ = upd(p, "c1", 1, scoring=scoring(40), objections=objections(C.FEES, C.FAMILY_APPROVAL))
    assert p.trend == "unknown"
    p, _ = upd(p, "c2", 5, scoring=scoring(70), objections=objections(C.FEES))
    assert p.trend == "up" and len(p.objections) == 3
    p, _ = upd(p, "c3", 9, scoring=scoring(65))
    assert p.trend == "flat"
    p, _ = upd(p, "c4", 12, scoring=scoring(30))
    assert p.trend == "down"


def test_prior_categories_exclude_current_call_so_reruns_are_stable():
    p, _ = upd(prof(), "c1", 1, objections=objections(C.FEES, C.CREDIBILITY))
    p, _ = upd(p, "c2", 2, objections=objections(C.FEES, C.RELOCATION))
    assert rules.prior_categories(p, "c2") == [C.FEES, C.CREDIBILITY]
    assert rules.prior_categories(p, "c3") == [C.FEES, C.CREDIBILITY, C.RELOCATION]


def test_escalations_are_remembered():
    p, _ = upd(prof(), "c1", 1, objections=objections(C.FEES, esc=Escalation.REFUND))
    assert any(e.escalation is Escalation.REFUND for e in p.objections)


def test_lists_are_bounded():
    p = prof()
    for i in range(130):
        p, _ = upd(p, f"c{i}", i % 300, scoring=scoring(i % 100), objections=objections(C.FEES))
    assert len(p.call_ids) == 100 and len(p.intents) <= 20 and len(p.objections) <= 30


@settings(max_examples=80, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 60), st.integers(10_000, 90_000)), min_size=1, max_size=8, unique_by=lambda t: t[0]), st.randoms(use_true_random=False))
def test_property_final_fact_is_independent_of_arrival_order(calls, rnd):
    """Event-time ordering: whatever order calls are processed in, the latest call's budget wins."""
    def fold(order):
        p = prof()
        for day, amount in order:
            p, _ = upd(p, f"c{day}", day, extracted=extracted(budget=amount))
        return p.facts["budget"]
    shuffled = calls[:]
    rnd.shuffle(shuffled)
    a, b = fold(calls), fold(shuffled)
    latest = max(calls)[1]
    assert a.value["max_amount"] == b.value["max_amount"] == latest
    assert a.call_id == b.call_id

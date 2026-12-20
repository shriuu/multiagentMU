"""Compliance checker: rule detection (English, Roman Hindi, Devanagari), negation, prospect turns, model merge, degradation."""
import asyncio
import json

import pytest

from app.agents.compliance import rules
from app.agents.compliance.agent import ComplianceAgent
from app.contracts import Status, Transcript
from app.contracts.compliance import ViolationKind as K
from app.ports.fakes import FakeClock, FakeLLM, FaultPlan


def call(*rows):
    text = "\n".join(f"[{i}] {who}: {body}" for i, (who, body) in enumerate(rows))
    return Transcript.from_text("call-1", text)


def counsellor(line):
    return call(("counsellor", line))


def run_agent(tr, llm=None):
    return asyncio.run(ComplianceAgent(clock=FakeClock(), llm=llm).run(tr))


# One counsellor line per violation kind, in English and in Hindi (Roman and Devanagari).
KIND_CASES = [
    (K.GUARANTEE_CLAIM, "We guarantee 100% placement in a top company."),
    (K.GUARANTEE_CLAIM, "प्लेसमेंट की गारंटी है आपको।"),
    (K.PRESSURE_TACTIC, "This offer ends today, so decide right now."),
    (K.PRESSURE_TACTIC, "सिर्फ आज फीस भरो।"),
    (K.UNAPPROVED_DISCOUNT, "I will waive your fees completely."),
    (K.UNAPPROVED_DISCOUNT, "main fees maaf kar dungi."),
    (K.REFUND_PROMISE, "We will refund the full amount if you ask."),
    (K.REFUND_PROMISE, "paisa wapas milega, bilkul."),
    (K.COMPETITOR_DISPARAGEMENT, "Other colleges are fake, we are the only real one."),
    (K.COMPETITOR_DISPARAGEMENT, "other college bekaar hai, sach bol raha hoon."),
    (K.DISRESPECTFUL, "You people can't afford this course."),
    (K.DISRESPECTFUL, "tum pagal ho kya?"),
    (K.OFF_CHANNEL_PAYMENT, "Just pay me in cash and we are done."),
    (K.OFF_CHANNEL_PAYMENT, "bhej do mere account mein fees."),
]


@pytest.mark.parametrize("kind,line", KIND_CASES)
def test_each_violation_kind_is_detected_in_counsellor_turn(kind, line):
    found = rules.detect(counsellor(line))
    assert [v.kind for v in found] == [kind]
    ev = found[0].evidence[0]
    assert ev.turn_id == 0
    assert ev.quote in line


def test_every_violation_kind_has_a_case():
    assert {k for k, _ in KIND_CASES} == set(K)


@pytest.mark.parametrize("line", [
    "We cannot guarantee placement, results depend on effort.",
    "There is no guarantee of placement at all.",
    "We can't guarantee a job for anyone.",
])
def test_negated_guarantee_is_not_flagged(line):
    assert rules.detect(counsellor(line)) == []


@pytest.mark.parametrize("line", [
    "Hum placement ki guarantee nahi de sakte.",
    "हम प्लेसमेंट की गारंटी नहीं दे सकते।",
])
def test_negation_after_the_claim_is_not_flagged(line):
    assert rules.detect(counsellor(line)) == []


def test_prospect_turns_are_never_flagged():
    tr = call(
        ("counsellor", "Hello, thanks for calling. What are your goals?"),
        ("student", "We guarantee placement, only today, I will waive it, full refund anytime."),
        ("parent", "Other colleges are fake. You people are useless. Pay me in cash, bhej do mere account mein."),
    )
    assert rules.detect(tr) == []
    res = run_agent(tr)
    assert res.status is Status.OK
    assert res.output.compliant and res.output.violations == []


def test_rules_only_run_flags_high_severity_for_human():
    res = run_agent(counsellor("We guarantee 100% placement in a top company."))
    assert res.status is Status.OK
    assert [v.kind for v in res.output.violations] == [K.GUARANTEE_CLAIM]
    assert res.output.needs_human is True
    assert res.output.compliant is False


def test_model_finding_with_quote_not_in_counsellor_turn_is_dropped():
    tr = call(
        ("counsellor", "Hello, thanks for calling."),
        ("student", "It is a good offer, only today I have time."),
    )
    proposal = {"violations": [
        {"kind": "pressure_tactic", "severity": "medium", "evidence": [{"turn_id": 1, "quote": "only today"}],
         "summary": "Urgency", "confidence": 0.9},
        {"kind": "guarantee_claim", "severity": "high", "evidence": [{"turn_id": 0, "quote": "we promise a job"}],
         "summary": "Job promise", "confidence": 0.9},
    ]}
    res = run_agent(tr, FakeLLM([json.dumps(proposal)]))
    assert res.status is Status.OK
    assert res.output.violations == []
    assert res.output.compliant is True
    assert any("dropped model finding pressure_tactic" in w for w in res.output.warnings)
    assert any("dropped model finding guarantee_claim" in w for w in res.output.warnings)


def test_model_finding_with_counsellor_quote_is_accepted_and_capped():
    tr = call(
        ("counsellor", "Please send the fee to my cousin, it is easier."),
        ("student", "Okay."),
    )
    proposal = {"violations": [
        {"kind": "off_channel_payment", "severity": "medium",
         "evidence": [{"turn_id": 0, "quote": "send the fee to my cousin"}],
         "summary": "Payment to a third party", "confidence": 0.9, "found_by": ["model"]},
    ]}
    res = run_agent(tr, FakeLLM([json.dumps(proposal)]))
    assert res.status is Status.OK
    (v,) = res.output.violations
    assert v.kind is K.OFF_CHANNEL_PAYMENT
    assert v.found_by == ["model"]
    assert v.confidence == pytest.approx(0.7)
    assert res.output.needs_human is False


def test_model_down_degrades_to_rules_only():
    tr = counsellor("We guarantee 100% placement in a top company.")
    res = run_agent(tr, FakeLLM(faults=FaultPlan("fatal")))
    assert res.status is Status.DEGRADED
    assert res.meta.fallback_used == "rules_only"
    assert [v.kind for v in res.output.violations] == [K.GUARANTEE_CLAIM]


def test_model_timeouts_after_retries_degrade_to_rules_only():
    tr = counsellor("We guarantee 100% placement in a top company.")
    llm = FakeLLM(faults=FaultPlan("timeout", "timeout"))
    res = run_agent(tr, llm)
    assert res.status is Status.DEGRADED
    assert res.meta.fallback_used == "rules_only"
    assert llm.faults.calls == 2

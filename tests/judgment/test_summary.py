"""Summary and next-action writer: ordered action rules, model-text rejection, degraded template."""
import asyncio
import json

import pytest

from app.agents.summary.agent import SummaryAgent, next_action, template
from app.contracts import Status, Transcript
from app.contracts.compliance import ComplianceOutput, Violation, ViolationKind
from app.contracts.evidence import Evidence
from app.contracts.objections import Category as C, Escalation, Objection, ObjectionOutput, Severity
from app.contracts.scoring import Alignment, IntentBand, Polarity, ScoringOutput, Signal, SignalKind
from app.contracts.summary import ActionType as A
from app.ports.fakes import FakeClock, FakeLLM, FaultPlan


def ev(turn_id=1, quote="x"):
    return Evidence(turn_id=turn_id, quote=quote)


def sc(*kinds, score=50):
    band = IntentBand.HOT if score >= 70 else IntentBand.WARM if score >= 40 else IntentBand.COLD
    return ScoringOutput(score=score, band=band, call_score=score, alignment=Alignment.NO_ANALYTICS,
                         signals=[Signal(kind=k, polarity=Polarity.POSITIVE, evidence=[ev()], confidence=0.8)
                                  for k in kinds])


def ob(*cats, escalation=None):
    objs = [Objection(category=c, explicit=True, severity=Severity.MEDIUM, evidence=[ev()], summary="concern",
                      escalation=escalation if i == 0 else None, confidence=0.8)
            for i, c in enumerate(cats)]
    return ObjectionOutput(objections=objs, no_objections_found=not objs,
                           needs_human=escalation is not None and bool(objs))


def comp(high=False):
    if not high:
        return ComplianceOutput(quality_score=100, compliant=True)
    v = Violation(kind=ViolationKind.GUARANTEE_CLAIM, severity=Severity.HIGH, evidence=[ev(0, "guarantee")],
                  summary="promise", confidence=0.9)
    return ComplianceOutput(violations=[v], quality_score=60, compliant=False, needs_human=True)


D, COMMIT, CALLBACK = SignalKind.EXPLICIT_DISINTEREST, SignalKind.EXPLICIT_COMMITMENT, SignalKind.REQUESTED_CALLBACK
ASKED_NEXT = SignalKind.ASKED_NEXT_STEPS

# Each row: (scoring signals, objection categories, expected action). Earlier rows must beat later ones.
PRIORITY_TABLE = [
    (sc(D), ob(C.FEES, escalation=Escalation.REFUND), A.COUNSELLOR_REVIEW),   # escalation beats everything
    (sc(D, COMMIT), ob(C.FAMILY_APPROVAL), A.NO_CONTACT),                      # disinterest beats family
    (sc(D), ob(), A.NO_CONTACT),
    (sc(), ob(C.FAMILY_APPROVAL, C.FEES), A.FOLLOW_UP_FAMILY),                 # family beats fees
    (sc(COMMIT), ob(C.FEES), A.SEND_FEE_DETAILS),                              # fees beat commitment
    (sc(CALLBACK), ob(C.SCHOLARSHIP_OR_LOAN), A.SEND_FEE_DETAILS),             # loan counts as fee concern
    (sc(COMMIT), ob(), A.SEND_APPLICATION_LINK),
    (sc(ASKED_NEXT), ob(), A.SEND_APPLICATION_LINK),
    (sc(COMMIT), ob(C.OTHER), A.CLARIFY_HESITATION),                           # a concern blocks the link
    (sc(CALLBACK), ob(), A.SCHEDULE_CALLBACK),
    (sc(CALLBACK), ob(C.CAREER_FIT), A.SCHEDULE_CALLBACK),                     # callback rule is checked before open concerns
    (sc(), ob(C.OTHER), A.CLARIFY_HESITATION),
    (sc(), ob(C.PLACEMENTS_AND_RETURN), A.ANSWER_QUESTION),
    (sc(), ob(), A.SEND_PROGRAMME_INFO),
]


@pytest.mark.parametrize("scoring,objections,expected", PRIORITY_TABLE)
def test_next_action_priority_order(scoring, objections, expected):
    assert next_action(scoring, objections, comp()).action is expected


def test_compliance_serious_issue_routes_to_counsellor_review():
    na = next_action(sc(D), ob(), comp(high=True))
    assert na.action is A.COUNSELLOR_REVIEW
    assert na.reason.startswith("Serious compliance issue")
    assert na.due_in_days == 0


def test_missing_objections_or_scoring_never_unlocks_a_forward_action():
    assert next_action(sc(COMMIT), None, comp()).action is A.COUNSELLOR_REVIEW
    assert next_action(None, ob(), comp()).action is A.COUNSELLOR_REVIEW
    assert next_action(None, None, comp()).action is A.COUNSELLOR_REVIEW


def test_family_follow_up_is_due_in_three_days():
    na = next_action(sc(), ob(C.FAMILY_APPROVAL), comp())
    assert (na.action, na.due_in_days) == (A.FOLLOW_UP_FAMILY, 3)


def test_next_action_evidence_is_capped_at_three():
    scoring = ScoringOutput(
        score=50, band=IntentBand.WARM, call_score=50, alignment=Alignment.NO_ANALYTICS,
        signals=[Signal(kind=COMMIT, polarity=Polarity.POSITIVE, evidence=[ev(i) for i in range(3)], confidence=0.8)])
    assert len(next_action(scoring, ob(), comp()).evidence) <= 3


SAID = "[0] counsellor: Hello, our MBA fee is 2 lakh.\n[1] student: Okay, interesting."


def agent_with(reply=None, faults=None):
    llm = FakeLLM([json.dumps(reply)] if reply is not None else [], faults=faults)
    return SummaryAgent(clock=FakeClock(), llm=llm), llm


def run(agent, tr, **kw):
    return asyncio.run(agent.run(tr, **kw))


def test_model_summary_with_number_not_in_call_is_rejected():
    tr = Transcript.from_text("call-1", SAID)
    agent, _ = agent_with({"summary": "Parent agreed to pay 5 lakh.", "key_points": []})
    res = run(agent, tr, scoring=sc(COMMIT), objections=ob())
    assert res.status is Status.DEGRADED
    assert res.meta.fallback_used == "template"
    assert "5 lakh" not in res.output.summary
    assert any(w.startswith("model summary rejected") and "'5'" in w for w in res.output.warnings)


def test_model_summary_with_promise_not_in_call_is_rejected():
    tr = Transcript.from_text("call-1", SAID)
    agent, _ = agent_with({"summary": "We guarantee admission for you.", "key_points": []})
    res = run(agent, tr, scoring=sc(), objections=ob())
    assert res.status is Status.DEGRADED
    assert any("promise wording" in w for w in res.output.warnings)


def test_model_summary_supported_by_call_is_accepted():
    tr = Transcript.from_text("call-1", SAID)
    model_text = "Asked about the MBA fee of 2 lakh."
    agent, _ = agent_with({"summary": model_text, "key_points": [
        {"text": "Fee of 2 lakh", "evidence": [{"turn_id": 0, "quote": "our MBA fee is 2 lakh"}]}]})
    res = run(agent, tr, scoring=sc(), objections=ob())
    assert res.status is Status.OK
    assert res.output.summary == model_text
    assert [p.text for p in res.output.key_points] == ["Fee of 2 lakh"]


def test_unsupported_key_point_is_dropped_with_warning():
    tr = Transcript.from_text("call-1", SAID)
    agent, _ = agent_with({"summary": "Asked about the MBA fee of 2 lakh.", "key_points": [
        {"text": "Job guaranteed", "evidence": [{"turn_id": 0, "quote": "our MBA fee is 2 lakh"}]}]})
    res = run(agent, tr, scoring=sc(), objections=ob())
    assert res.status is Status.OK
    assert res.output.key_points == []
    assert any("dropped 1 unsupported key point" in w for w in res.output.warnings)


def test_model_down_degrades_to_template():
    tr = Transcript.from_text("call-1", SAID)
    scoring, objections = sc(COMMIT, score=85), ob(C.FEES)
    agent, _ = agent_with(faults=FaultPlan("fatal"))
    res = run(agent, tr, scoring=scoring, objections=objections)
    assert res.status is Status.DEGRADED
    assert res.meta.fallback_used == "template"
    assert res.output.summary == template(None, scoring, objections)[0]
    assert res.output.summary == "Concerns: fees. Intent: hot (85/100)."
    assert res.output.next_action.action is A.SEND_FEE_DETAILS


def test_no_model_configured_is_ok_template_not_degraded():
    tr = Transcript.from_text("call-1", SAID)
    res = asyncio.run(SummaryAgent(clock=FakeClock()).run(tr, scoring=sc(), objections=ob()))
    assert res.status is Status.OK
    assert res.meta.model is None
    assert res.meta.fallback_used is None

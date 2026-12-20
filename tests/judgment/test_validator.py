"""Validator/merger: quotes re-checked, missing results blocked, escalations red, unclear audio amber, fee contradictions."""
from app.checks.validator import validate_and_merge
from app.contracts import Transcript
from app.contracts.compliance import ComplianceOutput
from app.contracts.envelope import AgentMeta, AgentResult, Status
from app.contracts.evidence import Evidence
from app.contracts.extractor import ExtractorOutput
from app.contracts.objections import Category, Escalation, Objection, ObjectionOutput, Severity
from app.contracts.review import Lane
from app.contracts.scoring import Alignment, IntentBand, ScoringOutput
from app.contracts.summary import ActionType, NextAction, SummaryOutput

CALL = "call-1"
BASE_TEXT = "[0] counsellor: Hello, thanks for calling.\n[1] student: fees is too high for us\n[2] counsellor: Sure, let's talk."


def tr(text=BASE_TEXT):
    return Transcript.from_text(CALL, text)


def ok(name, output, status=Status.OK, fallback=None):
    return AgentResult[type(output)](
        call_id=CALL, idempotency_key="0" * 32, status=status, output=output,
        meta=AgentMeta(agent=name, agent_version="1.0.0", latency_ms=1, fallback_used=fallback))


def green_results(**overrides):
    outputs = {
        "extractor": ExtractorOutput(),
        "scorer": ScoringOutput(score=20, band=IntentBand.COLD, call_score=20, alignment=Alignment.NO_ANALYTICS),
        "objections": ObjectionOutput(no_objections_found=True),
        "compliance": ComplianceOutput(quality_score=100, compliant=True),
        "summary": SummaryOutput(summary="Short call.", next_action=NextAction(
            action=ActionType.SEND_PROGRAMME_INFO, reason="No concern raised; share programme information",
            due_in_days=3)),
    }
    results = {name: ok(name, out) for name, out in outputs.items()}
    results.update(overrides)
    return results


def objection(category, quote, turn_id=1, *, confidence=0.9, escalation=None, severity=Severity.MEDIUM):
    obj = Objection(category=category, explicit=True, severity=severity,
                    evidence=[Evidence(turn_id=turn_id, quote=quote)], summary="concern",
                    escalation=escalation, confidence=confidence)
    return ObjectionOutput(objections=[obj], no_objections_found=False, needs_human=escalation is not None)


def test_baseline_is_all_green():
    rep = validate_and_merge(tr(), green_results())
    assert rep.lane is Lane.GREEN
    assert not rep.actions_blocked and not rep.needs_human_review
    assert rep.dropped == [] and rep.contradictions == []


def test_invented_quote_turns_item_red_and_is_listed_as_dropped():
    results = green_results(objections=ok("objections", objection(Category.FEES, "we will double the fee")))
    rep = validate_and_merge(tr(), results)
    item = next(i for i in rep.items if i.label == "objection: fees")
    assert item.lane is Lane.RED
    assert item.evidence == []
    assert any("quote not found in turn 1" in r for r in item.reasons)
    assert "objections objection: fees" in rep.dropped
    assert rep.lane is Lane.RED
    assert rep.actions_blocked is True
    assert rep.next_action.action is ActionType.COUNSELLOR_REVIEW


def test_missing_agent_result_is_red_and_blocks_actions():
    results = green_results(scorer=None)
    rep = validate_and_merge(tr(), results)
    assert rep.agent_status["scorer"] == "failed"
    assert rep.lane is Lane.RED
    assert rep.actions_blocked is True
    assert rep.next_action.action is ActionType.COUNSELLOR_REVIEW
    assert any(r.startswith("scorer produced no output") for r in rep.reasons)
    assert rep.intent_score is None


def test_escalation_is_red_and_routes_to_counsellor_review():
    results = green_results(
        objections=ok("objections", objection(Category.OTHER, "I want my money back now", turn_id=1,
                                              escalation=Escalation.REFUND, severity=Severity.HIGH)),
        summary=ok("summary", SummaryOutput(summary="Wants refund.", next_action=NextAction(
            action=ActionType.SEND_APPLICATION_LINK, reason="Prospect is ready", due_in_days=1))))
    rep = validate_and_merge(tr("[0] counsellor: Hello.\n[1] student: I want my money back now"), results)
    item = next(i for i in rep.items if i.label == "objection: other")
    assert item.lane is Lane.RED
    assert item.reasons[0] == "escalation: refund"
    assert rep.lane is Lane.RED and rep.actions_blocked is True
    assert rep.next_action.action is ActionType.COUNSELLOR_REVIEW
    assert rep.dropped == []


def test_unclear_turn_is_amber_not_red():
    text = "[0] counsellor: Hello.\n[1] student: I want MBA in Pune {unclear}"
    results = green_results(objections=ok("objections", objection(Category.OTHER, "I want MBA in Pune")))
    rep = validate_and_merge(tr(text), results)
    item = next(i for i in rep.items if i.label == "objection: other")
    assert item.lane is Lane.AMBER
    assert any(r.startswith("unclear audio near turn 1") for r in item.reasons)
    assert rep.lane is Lane.AMBER
    assert rep.needs_human_review is True
    assert rep.actions_blocked is False


def test_low_confidence_is_amber():
    results = green_results(objections=ok("objections", objection(Category.OTHER, "fees is too high", confidence=0.3)))
    rep = validate_and_merge(tr(), results)
    assert rep.lane is Lane.AMBER
    assert any(r.startswith("low confidence 0.30") for r in next(i for i in rep.items if i.source == "objections").reasons)


def test_two_different_counsellor_fee_amounts_in_lakh_is_a_contradiction():
    text = ("[0] counsellor: Hello, the fee is 2 lakh per year.\n"
            "[1] student: ok\n"
            "[2] counsellor: Total fees come to 3.5 lakh.")
    rep = validate_and_merge(tr(text), green_results())
    assert any("different fee amounts" in c and "2.0" in c and "3.5" in c for c in rep.contradictions)
    assert rep.lane is Lane.AMBER
    assert rep.needs_human_review is True


def test_same_counsellor_fee_repeated_is_not_a_contradiction():
    text = ("[0] counsellor: Hello, the fee is 2 lakh per year.\n"
            "[1] student: ok\n"
            "[2] counsellor: Yes, fees are 2 lakh.")
    rep = validate_and_merge(tr(text), green_results())
    assert rep.contradictions == []
    assert rep.lane is Lane.GREEN

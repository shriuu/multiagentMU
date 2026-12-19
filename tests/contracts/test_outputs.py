import pytest
from pydantic import ValidationError

from app.contracts.cleaner import ChangeKind, Change, CleanerOutput
from app.contracts.evidence import Evidence
from app.contracts.extractor import BudgetValue, ExtractorOutput, NameValue
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.objections import Category, Objection, ObjectionOutput, Severity
from app.contracts.scoring import IntentBand, Polarity, ScoringOutput, Signal, SignalKind, band_for

E = Evidence(turn_id=2, quote="Mera budget 15 lakh hai")


def found(value):
    return Extracted(status=FieldStatus.FOUND, value=value, confidence=0.9, evidence=[E])


def test_extractor_defaults_all_not_mentioned():
    out = ExtractorOutput()
    assert out.budget.status is FieldStatus.NOT_MENTIONED and out.budget.value is None


def test_found_requires_value_and_evidence():
    with pytest.raises(ValidationError):
        Extracted[BudgetValue](status="found", value=BudgetValue(max_amount=1), confidence=0.5)
    with pytest.raises(ValidationError):
        Extracted[BudgetValue](status="found", confidence=0.5, evidence=[E])


def test_not_mentioned_forbids_value_or_evidence():
    with pytest.raises(ValidationError):
        Extracted[BudgetValue](status="not_mentioned", evidence=[E])
    with pytest.raises(ValidationError):
        Extracted[BudgetValue](status="not_mentioned", value=BudgetValue(max_amount=1))


def test_extractor_json_roundtrip():
    out = ExtractorOutput(
        name=found(NameValue(text="<PERSON_1>", role="student")),
        budget=found(BudgetValue(min_amount=1_000_000, max_amount=1_500_000, basis="total")),
    )
    assert ExtractorOutput.model_validate_json(out.model_dump_json()) == out


@pytest.mark.parametrize("kw", [dict(), dict(min_amount=5, max_amount=1)])
def test_budget_rules(kw):
    with pytest.raises(ValidationError):
        BudgetValue(**kw)


@pytest.mark.parametrize("c", [-0.1, 1.1])
def test_confidence_bounds(c):
    with pytest.raises(ValidationError):
        Extracted[NameValue](status="found", value=NameValue(text="x", role="parent"), confidence=c, evidence=[E])


def test_objection_needs_evidence_and_consistent_flag():
    with pytest.raises(ValidationError):
        Objection(category="fees", explicit=True, severity="low", evidence=[], summary="s", confidence=0.5)
    obj = Objection(category=Category.FEES, explicit=True, severity=Severity.HIGH, evidence=[E], summary="s", confidence=0.8)
    ObjectionOutput(objections=[obj], no_objections_found=False)
    with pytest.raises(ValidationError):
        ObjectionOutput(objections=[obj], no_objections_found=True)
    with pytest.raises(ValidationError):
        ObjectionOutput(objections=[], no_objections_found=False)
    assert ObjectionOutput(no_objections_found=True).objections == []


def test_unknown_category_rejected():
    with pytest.raises(ValidationError):
        Objection(category="vibes", explicit=True, severity="low", evidence=[E], summary="s", confidence=0.5)


@pytest.mark.parametrize("score,band", [(0, "cold"), (39, "cold"), (40, "warm"), (69, "warm"), (70, "hot"), (100, "hot")])
def test_band_boundaries(score, band):
    assert band_for(score) == IntentBand(band)
    ScoringOutput(score=score, band=band, call_score=score, alignment="no_analytics")


def test_band_mismatch_rejected():
    with pytest.raises(ValidationError):
        ScoringOutput(score=80, band="cold", call_score=80, alignment="no_analytics")


def test_signal_needs_evidence():
    with pytest.raises(ValidationError):
        Signal(kind=SignalKind.ASKED_ABOUT_FEES, polarity=Polarity.POSITIVE, evidence=[], confidence=0.5)


def test_cleaner_usable_reason_rule(transcript):
    base = dict(transcript=transcript, turns_in=5, unknown_speaker_turns=0)
    CleanerOutput(usable=True, **base)
    CleanerOutput(usable=False, unusable_reason="too short", **base)
    with pytest.raises(ValidationError):
        CleanerOutput(usable=False, **base)
    with pytest.raises(ValidationError):
        CleanerOutput(usable=True, unusable_reason="x", **base)
    CleanerOutput(usable=True, changes=[Change(kind=ChangeKind.FILLER_REMOVED, turn_id=1)], **base)


def test_extra_keys_rejected():
    with pytest.raises(ValidationError):
        ScoringOutput(score=1, band="cold", call_score=1, alignment="no_analytics", surprise=True)


def test_scoring_engagement_fields_move_together():
    from app.contracts.scoring import EngagementSummary
    summ = EngagementSummary(window_days=30, events_considered=0, events_ignored=0)
    ScoringOutput(score=10, band="cold", call_score=10, engagement_score=0, engagement=summ, alignment="no_activity")
    with pytest.raises(ValidationError):
        ScoringOutput(score=10, band="cold", call_score=10, engagement_score=0, alignment="no_activity")
    with pytest.raises(ValidationError):
        ScoringOutput(score=10, band="cold", call_score=10, engagement=summ, alignment="no_activity")
    with pytest.raises(ValidationError):  # no_analytics cannot claim engagement data
        ScoringOutput(score=10, band="cold", call_score=10, engagement_score=0, engagement=summ, alignment="no_analytics")


def test_analytics_event_requires_aware_ts_and_normalises_to_utc():
    from datetime import datetime, timedelta, timezone
    from app.contracts.analytics import AnalyticsEvent
    base = dict(event_id="e1", lead_id="L1", kind="email_click", source="email")
    with pytest.raises(ValidationError):
        AnalyticsEvent(ts=datetime(2026, 1, 1), **base)
    ist = timezone(timedelta(hours=5, minutes=30))
    e = AnalyticsEvent(ts=datetime(2026, 1, 1, 5, 30, tzinfo=ist), **base)
    assert e.ts == datetime(2026, 1, 1, tzinfo=timezone.utc) and e.ts.utcoffset() == timedelta(0)
    with pytest.raises(ValidationError):
        AnalyticsEvent(ts=datetime(2026, 1, 1, tzinfo=timezone.utc), event_id="e", lead_id="L", kind="teleport", source="email")


def test_objection_needs_human_must_match_escalations():
    from app.contracts.objections import Escalation
    plain = Objection(category=Category.FEES, explicit=True, severity=Severity.HIGH, evidence=[E], summary="s", confidence=0.8)
    esc = Objection(category=Category.FEES, explicit=True, severity=Severity.HIGH, evidence=[E], summary="s", confidence=0.8, escalation=Escalation.REFUND)
    ObjectionOutput(objections=[esc], no_objections_found=False, needs_human=True)
    ObjectionOutput(objections=[plain], no_objections_found=False)
    with pytest.raises(ValidationError):
        ObjectionOutput(objections=[esc], no_objections_found=False)  # escalation without needs_human
    with pytest.raises(ValidationError):
        ObjectionOutput(objections=[plain], no_objections_found=False, needs_human=True)
    with pytest.raises(ValidationError):
        Objection(category=Category.FEES, explicit=True, severity=Severity.LOW, evidence=[E], summary="s", confidence=0.5, found_by=[])

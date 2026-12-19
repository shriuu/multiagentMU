from datetime import datetime, timedelta, timezone

from app.contracts import AgentMeta, AgentResult, Evidence, Status
from app.contracts.extractor import BudgetValue, CourseValue, ExtractorOutput, NameValue
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.objections import Category, Escalation, Objection, ObjectionOutput, Severity
from app.contracts.scoring import ScoringOutput

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


def at(days=0):
    return T0 + timedelta(days=days)


def found(value, quote="q", turn=1, conf=0.9):
    return Extracted(status=FieldStatus.FOUND, value=value, confidence=conf, evidence=[Evidence(turn_id=turn, quote=quote)])


def extracted(budget=None, course=None, name=None, conf=0.9):
    kw = {}
    if budget is not None:
        kw["budget"] = found(BudgetValue(max_amount=budget), "budget hai", conf=conf)
    if course is not None:
        kw["course"] = found(CourseValue(name=course), course, conf=conf)
    if name is not None:
        kw["name"] = found(NameValue(text=name, role="student"), f"naam {name}", conf=conf)
    return ExtractorOutput(**kw)


def scoring(score=60):
    from app.contracts.scoring import band_for
    return ScoringOutput(score=score, band=band_for(score), call_score=score, alignment="no_analytics")


def objections(*cats, esc=None):
    objs = [Objection(category=c, explicit=True, severity=Severity.MEDIUM, evidence=[Evidence(turn_id=1, quote="q")], summary="s",
                      confidence=0.8, escalation=esc if i == 0 else None) for i, c in enumerate(cats)]
    return ObjectionOutput(objections=objs, no_objections_found=not objs, needs_human=esc is not None)


def result(output, agent="x", status=Status.OK, call_id="c"):
    return AgentResult(call_id=call_id, idempotency_key="a" * 32, status=status, output=output,
                       meta=AgentMeta(agent=agent, agent_version="1", latency_ms=1, fallback_used="f" if status is Status.DEGRADED else None))

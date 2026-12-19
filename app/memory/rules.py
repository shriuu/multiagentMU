"""Pure write rules for long-term memory. No I/O: easy to test, safe to re-run on a CAS retry.

Rules (documented in docs/architecture/memory.md):
  W1 only verified, evidence-backed `found` facts with confidence >= 0.5 are written; absence never erases;
  W2 event-time ordering: a late-arriving OLDER call never overwrites a newer fact, it only enters history;
  W3 the name is sticky: replaced only by a clearly more confident observation;
  W4 same call written twice is a no-op (idempotent), so retries and duplicate deliveries are safe;
  W5 every list is bounded; the oldest entries fall off.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from app.contracts.extractor import ExtractorOutput
from app.contracts.fields import FieldStatus
from app.contracts.objections import ObjectionOutput
from app.contracts.scoring import ScoringOutput

from .models import FactRecord, IntentPoint, LeadProfile, ObjectionEvent, PastValue

MIN_WRITE_CONF = 0.5
NAME_REPLACE_MARGIN = 0.2
RETENTION_DAYS = 365
FIELDS = ("name", "course", "budget", "timeline", "background")


@dataclass
class WriteReport:
    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    already_recorded: bool = False


def new_profile(lead_id: str, at: datetime, retention_days: int = RETENTION_DAYS) -> LeadProfile:
    return LeadProfile(lead_id=lead_id, created_at=at, updated_at=at, expires_at=at + timedelta(days=retention_days))


def _same(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def merge_fact(old: FactRecord | None, new: FactRecord) -> FactRecord:
    if old is None:
        return new
    if _same(old.value, new.value):
        newest = new if new.observed_at >= old.observed_at else old
        return old.model_copy(update={"confidence": max(old.confidence, new.confidence), "observed_at": newest.observed_at,
                                      "evidence": newest.evidence, "call_id": newest.call_id})
    keep_old = (new.observed_at < old.observed_at  # W2
                or (new.field == "name" and new.confidence < old.confidence + NAME_REPLACE_MARGIN))  # W3
    if keep_old:
        past = PastValue(value=new.value, call_id=new.call_id, observed_at=new.observed_at)
        hist = sorted([*old.history, past], key=lambda p: p.observed_at, reverse=True)[:5]
        return old.model_copy(update={"history": hist})
    past = PastValue(value=old.value, call_id=old.call_id, observed_at=old.observed_at)
    return new.model_copy(update={"history": [past, *old.history][:5]})


def update_profile(profile: LeadProfile, *, call_id: str, at: datetime, extracted: ExtractorOutput | None,
                   scoring: ScoringOutput | None, objections: ObjectionOutput | None) -> tuple[LeadProfile, WriteReport]:
    report = WriteReport()
    if call_id in profile.call_ids:  # W4
        report.already_recorded = True
        return profile, report
    facts = dict(profile.facts)
    if extracted is not None:
        for f in FIELDS:
            obs = getattr(extracted, f)
            if obs.status is not FieldStatus.FOUND or obs.value is None or not obs.evidence:
                continue  # W1: absence and ambiguity never erase or overwrite
            if obs.confidence < MIN_WRITE_CONF:
                report.skipped.append(f"{f}: confidence {obs.confidence:.2f} below {MIN_WRITE_CONF}")
                continue
            rec = FactRecord(field=f, value=json.loads(obs.value.model_dump_json()), confidence=obs.confidence,
                             evidence=obs.evidence[0], call_id=call_id, observed_at=at)
            facts[f] = merge_fact(facts.get(f), rec)
            report.written.append(f)
    events = list(profile.objections)
    if objections is not None:
        seen = {(e.call_id, e.category, e.escalation) for e in events}
        for o in objections.objections:
            if (call_id, o.category, o.escalation) not in seen:
                events.append(ObjectionEvent(category=o.category, severity=o.severity, escalation=o.escalation, call_id=call_id, at=at))
    intents = list(profile.intents)
    if scoring is not None:
        intents.append(IntentPoint(call_id=call_id, at=at, score=scoring.score, band=scoring.band, alignment=scoring.alignment.value))
    updated = profile.model_copy(update={
        "facts": facts, "objections": sorted(events, key=lambda e: e.at)[-30:], "intents": sorted(intents, key=lambda p: p.at)[-20:],
        "call_ids": [*profile.call_ids, call_id][-100:], "updated_at": max(profile.updated_at, at)})  # W5
    return updated, report


def prior_categories(profile: LeadProfile, current_call_id: str):
    """Categories raised on OTHER calls (excluding the one being analysed, so a re-run gives the same answer)."""
    seen: list = []
    for e in profile.objections:
        if e.call_id != current_call_id and e.category not in seen:
            seen.append(e.category)
    return seen

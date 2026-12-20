"""Validator/merger: deterministic code, no model.

Re-validates every envelope, re-checks every quote against the transcript, looks for contradictions
and assigns lanes (docs/design.md): a person reviews anything that is not green, and one red blocks
automatic next actions.
"""
from __future__ import annotations

import re

from app.contracts import (AGENT_OUTPUTS, AgentResult, MatchKind, Speaker, Status, Transcript, check_evidence,
                           validate_result)
from app.contracts.evidence import Evidence
from app.contracts.fields import FieldStatus
from app.contracts.objections import Severity
from app.contracts.review import Lane, MergedReport, ReviewItem
from app.contracts.scoring import IntentBand, SignalKind
from app.contracts.summary import ActionType, NextAction

LOW_CONFIDENCE = 0.5  # strictly below goes to a person; 0.55 is what the rule extractor gives an exact-quote fact
REQUIRED = ("extractor", "scorer", "objections", "compliance", "summary")
_ORDER = {Lane.GREEN: 0, Lane.AMBER: 1, Lane.RED: 2}
_FEE = re.compile(r"\b(?:fees?|cost)\b|फीस", re.IGNORECASE)
_AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lac|लाख)", re.IGNORECASE)
PROSPECT = frozenset({Speaker.STUDENT, Speaker.PARENT})
COUNSELLOR = frozenset({Speaker.COUNSELLOR})


def _worst(lanes) -> Lane:
    return max(lanes, key=_ORDER.__getitem__, default=Lane.GREEN)


def check_item(tr: Transcript, source: str, label: str, evidence: list[Evidence], confidence: float,
               speakers: frozenset[Speaker] | None = None) -> tuple[ReviewItem, bool]:
    """Returns (item, has_usable_evidence)."""
    reasons, red, good = [], [], []
    for ev in evidence:
        c = check_evidence(tr, ev)
        if c.match is MatchKind.FAILED:
            red.append(f"quote not found in turn {ev.turn_id}")
            continue
        if speakers and c.speaker not in speakers and c.speaker is not Speaker.UNKNOWN:
            red.append(f"turn {ev.turn_id} was spoken by the {c.speaker.value}")
            continue
        good.append(ev)
        if c.match is MatchKind.FUZZY:
            reasons.append(f"fuzzy quote in turn {ev.turn_id}")
        if c.speaker is Speaker.UNKNOWN:
            reasons.append(f"unknown speaker in turn {ev.turn_id}")
        if any(t.unclear for t in tr.turns[max(0, ev.turn_id - 1): ev.turn_id + 2]):
            reasons.append(f"unclear audio near turn {ev.turn_id}")
    if confidence < LOW_CONFIDENCE:
        reasons.append(f"low confidence {confidence:.2f}")
    lane = Lane.RED if not good else Lane.AMBER if reasons or red else Lane.GREEN
    return ReviewItem(source=source, label=label[:200], lane=lane, reasons=red + reasons, evidence=good,
                      confidence=confidence), bool(good)


def _claims(name: str, out):
    """(label, evidence, confidence, required speakers, forced lane, forced reason) per claim."""
    if name == "extractor":
        for f in ("name", "course", "budget", "timeline", "background"):
            x = getattr(out, f)
            if x.status is not FieldStatus.NOT_MENTIONED:
                amb = x.status is FieldStatus.AMBIGUOUS
                yield f, x.evidence, x.confidence, None, Lane.AMBER if amb else None, "conflicting or vague statements"
    elif name == "scorer":
        for s in out.signals:
            yield f"signal: {s.kind.value}", s.evidence, s.confidence, PROSPECT, None, ""
    elif name == "objections":
        for o in out.objections:
            yield (f"objection: {o.category.value}", o.evidence, o.confidence, PROSPECT,
                   Lane.RED if o.escalation else None, f"escalation: {o.escalation.value}" if o.escalation else "")
    elif name == "compliance":
        for v in out.violations:
            yield (f"violation: {v.kind.value}", v.evidence, v.confidence, COUNSELLOR,
                   Lane.RED if v.severity is Severity.HIGH else Lane.AMBER, f"{v.severity.value} compliance violation")
    elif name == "summary":
        for p in out.key_points:
            yield f"key point: {p.text}", p.evidence, 1.0, None, None, ""


def contradictions(tr: Transcript, outputs: dict) -> list[str]:
    found = []
    ext, sc, ob = outputs.get("extractor"), outputs.get("scorer"), outputs.get("objections")
    kinds = {s.kind for s in sc.signals} if sc else set()
    if SignalKind.EXPLICIT_DISINTEREST in kinds and SignalKind.EXPLICIT_COMMITMENT in kinds:
        found.append("Prospect both committed and said they are not interested")
    if sc and sc.band is IntentBand.HOT and ob and ob.needs_human:
        found.append("Lead scored hot but the call has an escalation")
    if ext and ext.budget.status is FieldStatus.NOT_MENTIONED and SignalKind.SHARED_BUDGET in kinds:
        found.append("Scorer saw a shared budget but the extractor found none")
    if ext and ext.timeline.status is FieldStatus.NOT_MENTIONED and SignalKind.SHARED_TIMELINE in kinds:
        found.append("Scorer saw a shared timeline but the extractor found none")
    fees = {float(m.group(1)) for t in tr.turns if t.speaker is Speaker.COUNSELLOR and _FEE.search(t.text)
            for m in _AMOUNT.finditer(t.text)}
    if len(fees) > 1:
        found.append(f"Counsellor quoted different fee amounts (lakh): {sorted(fees)}")
    return found


def validate_and_merge(tr: Transcript, results: dict[str, AgentResult | None], *,
                       lead_id: str | None = None) -> MergedReport:
    items: list[ReviewItem] = []
    reasons: list[str] = []
    dropped: list[str] = []
    outputs: dict = {}
    status: dict[str, str] = {}
    lanes: list[Lane] = []

    for name in REQUIRED:
        res = results.get(name)
        if res is not None and name in AGENT_OUTPUTS:
            try:
                res = validate_result(name, res.model_dump_json())
                if res.call_id != tr.call_id:
                    raise ValueError("result belongs to another call")
            except ValueError:
                status[name] = "invalid"
                lanes.append(Lane.RED)
                reasons.append(f"{name} output failed validation")
                continue
        if res is None or res.output is None:
            status[name] = "failed"
            lanes.append(Lane.RED)
            reasons.append(f"{name} produced no output" + (f": {res.error.message}" if res and res.error else ""))
            continue
        status[name] = res.status.value
        outputs[name] = res.output
        if res.status is Status.DEGRADED:
            lanes.append(Lane.AMBER)
            reasons.append(f"{name} ran in fallback mode ({res.meta.fallback_used})")
        for label, evidence, conf, speakers, forced, why in _claims(name, res.output):
            item, usable = check_item(tr, name, label, evidence, conf, speakers)
            if not usable:
                dropped.append(f"{name} {label}")
            if forced and _ORDER[forced] > _ORDER[item.lane]:
                item = item.model_copy(update={"lane": forced})
            if forced:
                item = item.model_copy(update={"reasons": [why, *item.reasons]})
            items.append(item)

    found = contradictions(tr, outputs)
    if found:
        lanes.append(Lane.AMBER)
    if any(t.speaker is Speaker.UNKNOWN for t in tr.turns):
        lanes.append(Lane.AMBER)
        reasons.append("some turns have an unknown speaker")
    lane = _worst([*lanes, *(i.lane for i in items)])
    for i in items:
        if i.lane is Lane.RED:
            reasons.append(f"{i.label}: {i.reasons[0]}")

    sm, sc, co = outputs.get("summary"), outputs.get("scorer"), outputs.get("compliance")
    action = sm.next_action if sm else None
    blocked = lane is Lane.RED
    if blocked and (action is None or action.action not in (ActionType.COUNSELLOR_REVIEW, ActionType.NO_CONTACT)):
        action = NextAction(action=ActionType.COUNSELLOR_REVIEW, due_in_days=0,
                            reason=(reasons[0] if reasons else "Red lane")[:200])
    return MergedReport(
        call_id=tr.call_id, lead_id=lead_id, lane=lane, needs_human_review=lane is not Lane.GREEN,
        actions_blocked=blocked, reasons=reasons, items=items, contradictions=found, dropped=dropped,
        summary=sm.summary if sm else "", next_action=action, intent_score=sc.score if sc else None,
        intent_band=sc.band.value if sc else None, quality_score=co.quality_score if co else None, agent_status=status)

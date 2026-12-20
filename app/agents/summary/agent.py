"""Summary and next-action writer.

The next action is chosen by ordered rules over verified agent outputs. A model may only reword the
summary, and its text is rejected if it introduces a number or a promise that the call does not contain.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

from pydantic import Field

from app.agents.common import ask_json, base_meta, failed, make_key
from app.agents.runtime import CircuitBreaker, CircuitOpen
from app.contracts import AgentResult, ErrorCode, MatchKind, Status, Transcript, check_evidence
from app.contracts.base import StrictModel
from app.contracts.compliance import ComplianceOutput
from app.contracts.extractor import ExtractorOutput
from app.contracts.objections import Category, ObjectionOutput
from app.contracts.scoring import ScoringOutput, SignalKind
from app.contracts.summary import ActionType as A, KeyPoint, NextAction, SummaryOutput
from app.memory.working import WorkingMemory
from app.ports.interfaces import Clock, LLMClient, PortError

AGENT, AGENT_VERSION, PROMPT_VERSION = "summary", "1.0.0", "summary_v1"
DEFAULT_MODEL = "claude-haiku-5-5"
_PROMPT = (Path(__file__).parents[2] / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
_DIGITS = re.compile(r"\d+")
_PROMISE = re.compile(r"\b(?:guarantee\w*|assured|will (?:get|receive|definitely)|promise\w*)\b", re.IGNORECASE)


class _Draft(StrictModel):
    summary: Annotated[str, Field(min_length=1, max_length=800)]
    key_points: Annotated[list[KeyPoint], Field(max_length=8)] = []


def next_action(sc: ScoringOutput | None, ob: ObjectionOutput | None, co: ComplianceOutput | None) -> NextAction:
    """First matching rule wins. Missing inputs never unlock a more forward action."""
    signals = {s.kind: s for s in sc.signals} if sc else {}
    objections = {o.category: o for o in ob.objections} if ob else {}

    def act(a: A, reason: str, days: int | None, evidence=()) -> NextAction:
        return NextAction(action=a, reason=reason, due_in_days=days, evidence=list(evidence)[:3])

    if ob and ob.needs_human:
        o = next(o for o in ob.objections if o.escalation)
        return act(A.COUNSELLOR_REVIEW, f"Escalation: {o.escalation.value}", 0, o.evidence)
    if co and co.needs_human:
        return act(A.COUNSELLOR_REVIEW, "Serious compliance issue on the call", 0,
                   [e for v in co.violations for e in v.evidence])
    if ob is None or sc is None:
        return act(A.COUNSELLOR_REVIEW, "The call could not be fully analysed", 0)
    if SignalKind.EXPLICIT_DISINTEREST in signals:
        return act(A.NO_CONTACT, "Prospect said they are not interested", None,
                   signals[SignalKind.EXPLICIT_DISINTEREST].evidence)
    if Category.FAMILY_APPROVAL in objections:
        return act(A.FOLLOW_UP_FAMILY, "Family needs to approve", 3, objections[Category.FAMILY_APPROVAL].evidence)
    for cat in (Category.FEES, Category.SCHOLARSHIP_OR_LOAN):
        if cat in objections:
            return act(A.SEND_FEE_DETAILS, "Fee or financing concern raised", 1, objections[cat].evidence)
    for kind in (SignalKind.EXPLICIT_COMMITMENT, SignalKind.ASKED_NEXT_STEPS):
        if kind in signals and not objections:
            return act(A.SEND_APPLICATION_LINK, "Prospect is ready for the next step", 1, signals[kind].evidence)
    if SignalKind.REQUESTED_CALLBACK in signals:
        return act(A.SCHEDULE_CALLBACK, "Prospect asked for a call back", 1, signals[SignalKind.REQUESTED_CALLBACK].evidence)
    if Category.OTHER in objections:
        return act(A.CLARIFY_HESITATION, "Unexplained hesitation", 2, objections[Category.OTHER].evidence)
    if objections:
        o = next(iter(objections.values()))
        return act(A.ANSWER_QUESTION, f"Open concern: {o.category.value}", 2, o.evidence)
    return act(A.SEND_PROGRAMME_INFO, "No concern raised; share programme information", 3)


def template(ext: ExtractorOutput | None, sc: ScoringOutput | None,
             ob: ObjectionOutput | None) -> tuple[str, list[KeyPoint]]:
    parts, points = [], []
    if ext and ext.course.value:
        parts.append(f"Asked about {ext.course.value.name}.")
        points.append(KeyPoint(text=f"Course: {ext.course.value.name}"[:200], evidence=ext.course.evidence[:3]))
    if ext and ext.timeline.value:
        parts.append(f"Timeline: {ext.timeline.value.stated}.")
        points.append(KeyPoint(text=f"Timeline: {ext.timeline.value.stated}"[:200], evidence=ext.timeline.evidence[:3]))
    for o in (ob.objections if ob else []):
        points.append(KeyPoint(text=o.summary, evidence=o.evidence))
    if ob and ob.objections:
        parts.append("Concerns: " + ", ".join(o.category.value.replace("_", " ") for o in ob.objections) + ".")
    elif ob:
        parts.append("No objections found.")
    else:
        parts.append("Objections were not analysed.")
    if sc:
        parts.append(f"Intent: {sc.band.value} ({sc.score}/100).")
    return " ".join(parts)[:800], points[:8]


class SummaryAgent:
    def __init__(self, *, clock: Clock, llm: LLMClient | None = None, model: str = DEFAULT_MODEL,
                 breaker: CircuitBreaker | None = None):
        self.clock, self.llm, self.model = clock, llm, model
        self.breaker = breaker or CircuitBreaker(clock)

    async def run(self, tr: Transcript, *, extracted: ExtractorOutput | None = None, scoring: ScoringOutput | None = None,
                  objections: ObjectionOutput | None = None, compliance: ComplianceOutput | None = None,
                  memory: WorkingMemory | None = None) -> AgentResult[SummaryOutput]:
        t0 = self.clock.monotonic()
        model = self.model if self.llm else None
        key = make_key(tr, AGENT, AGENT_VERSION, PROMPT_VERSION, model)
        if not tr.masked:
            return failed(SummaryOutput, tr, key, ErrorCode.INPUT_REJECTED, "Transcript is not masked.",
                          base_meta(AGENT, AGENT_VERSION, self.clock, t0))
        text, points = template(extracted, scoring, objections)
        warnings: list[str] = []
        usage, fallback = {}, None
        if self.llm:
            try:
                draft, usage = await ask_json(self.llm, _Draft, system=_PROMPT, tr=tr, model=self.model,
                                              clock=self.clock, breaker=self.breaker)
                problem = self._unsupported(draft.summary, tr)
                if problem:
                    warnings.append(f"model summary rejected: {problem}"[:200])
                    fallback = "template"
                else:
                    kept = [p for p in draft.key_points
                            if not self._unsupported(p.text, tr)
                            and all(check_evidence(tr, e).match is not MatchKind.FAILED for e in p.evidence)]
                    if len(kept) < len(draft.key_points):
                        warnings.append(f"dropped {len(draft.key_points) - len(kept)} unsupported key point(s)")
                    text, points = draft.summary, kept or points
            except (PortError, CircuitOpen):
                fallback = "template"
        out = SummaryOutput(
            summary=text, key_points=points,
            open_questions=[o.summary for o in (objections.objections if objections else []) if not o.explicit][:10],
            next_action=next_action(scoring, objections, compliance), warnings=warnings[:30])
        if memory:
            memory.write(AGENT, "next_action", out.next_action.action.value)
        return AgentResult[SummaryOutput](
            call_id=tr.call_id, idempotency_key=key, status=Status.DEGRADED if fallback else Status.OK, output=out,
            meta=base_meta(AGENT, AGENT_VERSION, self.clock, t0, prompt_version=PROMPT_VERSION if model else None,
                           model=model, fallback_used=fallback, **usage))

    @staticmethod
    def _unsupported(text: str, tr: Transcript) -> str | None:
        said = " ".join(t.text for t in tr.turns)
        extra = set(_DIGITS.findall(text)) - set(_DIGITS.findall(said))
        if extra:
            return f"numbers not in the call: {sorted(extra)[:5]}"
        m = _PROMISE.search(text)
        if m and not _PROMISE.search(said):
            return f"promise wording not in the call: {m.group()!r}"
        return None

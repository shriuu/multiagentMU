"""Combine call evidence with engagement analytics into one score. Pure and deterministic.

Rules (documented in docs/architecture/scorer.md, each tested):
  1. both sources present with activity: engagement weight ramps from 0 to 40% as tracked events grow
     from 0 to 5 (sparse analytics say little), the call gets the rest;
  2. analytics missing (no lead id, source down) or the lead has no events in the window: call score only.
     A brand-new lead is never punished for having no tracked activity;
  3. hard rules beat the blend: explicit disinterest caps the score at 25 (and unsubscribe plus any
     negative call signal caps it at 25); explicit commitment floors it at 60 unless disinterest was also
     heard; a submitted application floors it at 70;
  4. alignment (keen call + quiet online, or guarded call + active online) tells the counsellor when call and behaviour disagree, which is the actionable part.
"""
from __future__ import annotations

from app.contracts.scoring import Alignment, EngagementSummary, IntentBand, Signal, SignalKind, band_for

W_ENGAGEMENT_MAX = 0.4  # engagement's weight at full trust; the call gets the rest
EVENTS_FOR_FULL_TRUST = 5  # a lead with 2 tracked events says little: weight ramps up linearly to 5 events
CALL_HIGH, CALL_LOW = 70, 40        # call bands (same as hot / cold)
ENG_LOW, ENG_HIGH = 25, 50          # engagement is scaled so 60 raw points = 100; 50+ is clearly active
DISINTEREST_CAP = 25
COMMITMENT_FLOOR = 60
APPLICATION_FLOOR = 70


def combine(call: int, engagement: int | None, summary: EngagementSummary | None, signals: list[Signal],
            *, analytics_available: bool) -> tuple[int, Alignment, list[str]]:
    kinds = {s.kind for s in signals}
    flags = set(summary.negative_flags) if summary else set()
    reasons: list[str] = []
    if not analytics_available or summary is None:
        alignment, score = Alignment.NO_ANALYTICS, call
        reasons.append("Call evidence only: no analytics available for this lead")
    elif summary.events_considered == 0:
        alignment, score = Alignment.NO_ACTIVITY, call
        reasons.append(f"No tracked activity in the last {summary.window_days} days, scored on the call alone")
    else:
        w_eng = W_ENGAGEMENT_MAX * min(1.0, summary.events_considered / EVENTS_FOR_FULL_TRUST)
        score = round((1 - w_eng) * call + w_eng * engagement)
        alignment = (Alignment.CALL_STRONGER if call >= CALL_HIGH and engagement < ENG_LOW
                     else Alignment.ENGAGEMENT_STRONGER if call < CALL_LOW and engagement >= ENG_HIGH else Alignment.ALIGNED)
        reasons.append(f"Blend: call {call} x{1 - w_eng:.2f} + engagement {engagement} x{w_eng:.2f} ({summary.events_considered} tracked events)")
    applied = any(c.bucket == "application_submitted" for c in summary.contributions) if summary else False
    negative_call = any(s.polarity.value == "negative" for s in signals)
    if SignalKind.EXPLICIT_DISINTEREST in kinds:
        if score > DISINTEREST_CAP:
            reasons.append(f"Capped at {DISINTEREST_CAP}: lead said they are not interested")
        score = min(score, DISINTEREST_CAP)
    elif "unsubscribed" in flags and negative_call:
        score = min(score, DISINTEREST_CAP)
        reasons.append(f"Capped at {DISINTEREST_CAP}: unsubscribed from email and guarded on the call")
    elif SignalKind.EXPLICIT_COMMITMENT in kinds and score < COMMITMENT_FLOOR:
        score = COMMITMENT_FLOOR
        reasons.append(f"Raised to {COMMITMENT_FLOOR}: lead stated they want to join")
    if applied and SignalKind.EXPLICIT_DISINTEREST not in kinds and score < APPLICATION_FLOOR:
        score = APPLICATION_FLOOR
        reasons.append(f"Raised to {APPLICATION_FLOOR}: application already submitted")
    if alignment is Alignment.CALL_STRONGER:
        reasons.append("Keen on the call but little online activity: confirm contact details and send the application link")
    elif alignment is Alignment.ENGAGEMENT_STRONGER:
        reasons.append("Very active online but guarded on the call: a timely follow-up could convert")
    return max(0, min(100, score)), alignment, reasons


def next_best_action(band: IntentBand, signals: list[Signal], alignment: Alignment) -> str:
    k = {s.kind for s in signals}
    if SignalKind.EXPLICIT_DISINTEREST in k:
        return "Do not chase. Move to low-frequency nurture and respect any do-not-contact request."
    if SignalKind.EXPLICIT_COMMITMENT in k:
        return "Send the application link and confirm the next step today."
    if SignalKind.NEEDS_FAMILY_APPROVAL in k:
        return "Offer a call or brochure the family can review together."
    if SignalKind.ASKED_ABOUT_DEADLINE in k:
        return "Share the application deadline and the application link."
    if alignment is Alignment.ENGAGEMENT_STRONGER:
        return "Follow up within 24 hours; they are engaging online but were guarded on the call."
    if SignalKind.COMPARING_OTHERS in k:
        return "Share approved comparison and placement facts; ask what they are weighing."
    if band is IntentBand.HOT:
        return "Call back within 24 hours to agree the next step."
    if band is IntentBand.WARM:
        return "Send a short follow-up with the programme details they asked about."
    return "Keep in nurture; revisit if engagement picks up."

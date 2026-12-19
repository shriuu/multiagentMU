"""Engagement analytics scoring: pure, deterministic, order-independent.

Turns a lead's events (email clicks, website visits, sessions attended...) into a 0-100 score.
Design points, each covered by tests:
  * bot and scanner filtering: opens are noisy (Apple Mail privacy prefetch) so they are worth almost
    nothing and capped; clicks within seconds of send are link scanners and ignored;
  * per-bucket caps: ten clicks are not ten times a click, so one noisy channel cannot max the score;
  * time decay (half-life) for positive events; negative events (unsubscribe, bounce, spam) do not decay;
  * the 0-100 score is raw points scaled so 60 points = 100 (contributions keep raw points for explainability);
  * dedupe by event_id so redelivered events never double count;
  * window and future filter; shuffling input never changes the result.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from app.contracts.analytics import AnalyticsEvent, EventKind
from app.contracts.scoring import Contribution, EngagementSummary

WINDOW_DAYS = 30
HALF_LIFE_DAYS = 14.0
SCANNER_CLICK_SECONDS = 3
FULL_ENGAGEMENT_POINTS = 60.0  # raw points that map to 100: roughly a submitted application, or a full session plus several pricing views
FULL_SESSION_SECONDS = 600  # attended 10+ minutes counts as a real attendance

# bucket -> (points per event, cap for the bucket)
_PAGE_POINTS = {"pricing": 6.0, "apply": 6.0, "admissions": 5.0, "placements": 4.0, "curriculum": 3.0, "blog": 1.0, "other": 1.5}
CAPS = {"email_open": 5.0, "email_click": 20.0, "web_visit": 10.0, "page_view": 20.0, "brochure": 10.0,
        "session_registered": 8.0, "session_attended": 40.0, "form_submit": 15.0, "application_started": 30.0,
        "application_submitted": 60.0}
NEGATIVE = {EventKind.UNSUBSCRIBE: ("unsubscribed", -25.0), EventKind.EMAIL_BOUNCE: ("email_bounced", -10.0),
            EventKind.SPAM_COMPLAINT: ("spam_complaint", -40.0)}

_URL_HINTS = (("pricing", ("fee", "pricing", "cost", "scholarship")), ("apply", ("apply", "application", "enrol", "register")),
              ("admissions", ("admission", "eligibility")), ("placements", ("placement", "career", "alumni")),
              ("curriculum", ("curriculum", "syllabus", "program", "course")), ("blog", ("blog", "news", "article")))


def categorise(e: AnalyticsEvent) -> str:
    if e.page_category:
        return e.page_category
    url = (e.url or "").casefold()
    for cat, hints in _URL_HINTS:
        if any(h in url for h in hints):
            return cat
    return "other"


def _points(e: AnalyticsEvent) -> tuple[str, float]:
    k = e.kind
    if k is EventKind.EMAIL_OPEN:
        return "email_open", 1.0
    if k is EventKind.EMAIL_CLICK:
        return "email_click", 8.0 if categorise(e) in ("pricing", "apply") else 4.0
    if k is EventKind.WEB_VISIT:
        return "web_visit", 2.0
    if k is EventKind.PAGE_VIEW:
        return "page_view", _PAGE_POINTS[categorise(e)]
    if k is EventKind.BROCHURE_DOWNLOAD:
        return "brochure", 10.0
    if k is EventKind.SESSION_REGISTERED:
        return "session_registered", 8.0
    if k is EventKind.SESSION_ATTENDED:
        d = e.duration_s
        return "session_attended", 25.0 if (d is not None and d >= FULL_SESSION_SECONDS) else 8.0 if d is not None else 15.0
    if k is EventKind.FORM_SUBMIT:
        return "form_submit", 15.0
    if k is EventKind.APPLICATION_STARTED:
        return "application_started", 30.0
    if k is EventKind.APPLICATION_SUBMITTED:
        return "application_submitted", 60.0
    return NEGATIVE[k]


@dataclass(frozen=True)
class EngagementResult:
    score: int
    summary: EngagementSummary


def score_engagement(events: list[AnalyticsEvent], as_of: datetime, *, window_days: int = WINDOW_DAYS,
                     half_life_days: float = HALF_LIFE_DAYS) -> EngagementResult:
    since = as_of - timedelta(days=window_days)
    seen: set[str] = set()
    considered = ignored = 0
    pos: dict[str, list[float]] = {}
    neg: dict[str, float] = {}
    last: datetime | None = None
    for e in sorted(events, key=lambda e: (e.ts, e.event_id)):  # sorted: result independent of input order
        if e.event_id in seen or e.is_bot or e.ts > as_of or e.ts < since:
            ignored += 1
            continue
        seen.add(e.event_id)
        if e.kind is EventKind.EMAIL_CLICK and e.seconds_after_send is not None and e.seconds_after_send < SCANNER_CLICK_SECONDS:
            ignored += 1  # link-scanner click
            continue
        considered += 1
        bucket, pts = _points(e)
        if e.kind in NEGATIVE:
            neg[bucket] = pts  # one flag per type, no stacking, no decay
            continue
        age_days = (as_of - e.ts).total_seconds() / 86400
        pos.setdefault(bucket, []).append(pts * 0.5 ** (age_days / half_life_days))
        last = e.ts if last is None or e.ts > last else last
    contributions: list[Contribution] = []
    total = 0.0
    for bucket, vals in sorted(pos.items()):
        pts = min(sum(vals), CAPS[bucket])
        total += pts
        contributions.append(Contribution(bucket=bucket, points=round(pts, 2), count=len(vals)))
    for bucket, pts in sorted(neg.items()):
        total += pts
        contributions.append(Contribution(bucket=bucket, points=pts, count=1))
    score = max(0, min(100, round(total * 100 / FULL_ENGAGEMENT_POINTS)))
    summary = EngagementSummary(
        window_days=window_days, events_considered=considered, events_ignored=ignored,
        last_activity_days=None if last is None else round((as_of - last).total_seconds() / 86400, 2),
        contributions=sorted(contributions, key=lambda c: -abs(c.points))[:16], negative_flags=sorted(neg))
    return EngagementResult(score=score, summary=summary)


def events_digest(events: list[AnalyticsEvent]) -> str:
    """Stable fingerprint of the event set, used in the idempotency key so new activity invalidates caches."""
    import hashlib
    ids = sorted(f"{e.event_id}@{e.ts.isoformat()}" for e in events)
    return hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]

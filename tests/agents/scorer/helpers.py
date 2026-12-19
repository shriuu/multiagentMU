from datetime import datetime, timedelta, timezone

from app.contracts.analytics import AnalyticsEvent

AS_OF = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
_n = 0


def ev(kind, days_ago=1.0, lead="L1", **kw):
    global _n
    _n += 1
    kw.setdefault("source", {"email_open": "email", "email_click": "email", "unsubscribe": "email", "email_bounce": "email",
                             "spam_complaint": "email", "session_registered": "session", "session_attended": "session"}.get(kind, "web"))
    kw.setdefault("event_id", f"e{_n}")
    return AnalyticsEvent(lead_id=lead, kind=kind, ts=AS_OF - timedelta(days=days_ago), **kw)

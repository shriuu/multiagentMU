"""Engagement analytics events: what a lead did outside the call (email, web, sessions).

Produced by an AnalyticsSource adapter (marketing automation, web analytics, webinar tool);
the scorer only ever sees this normalised shape.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, field_validator

from .base import StrictModel


class EventKind(StrEnum):
    EMAIL_OPEN = "email_open"
    EMAIL_CLICK = "email_click"
    WEB_VISIT = "web_visit"            # a session start on the website
    PAGE_VIEW = "page_view"
    BROCHURE_DOWNLOAD = "brochure_download"
    SESSION_REGISTERED = "session_registered"  # webinar / info session signup (usually via an email link)
    SESSION_ATTENDED = "session_attended"
    FORM_SUBMIT = "form_submit"
    APPLICATION_STARTED = "application_started"
    APPLICATION_SUBMITTED = "application_submitted"
    UNSUBSCRIBE = "unsubscribe"
    EMAIL_BOUNCE = "email_bounce"
    SPAM_COMPLAINT = "spam_complaint"


PageCategory = Literal["pricing", "apply", "admissions", "placements", "curriculum", "blog", "other"]


class AnalyticsEvent(StrictModel):
    event_id: Annotated[str, Field(min_length=1, max_length=128)]  # source-unique; used to dedupe re-deliveries
    lead_id: Annotated[str, Field(min_length=1, max_length=128)]
    kind: EventKind
    ts: datetime
    source: Literal["email", "web", "session", "crm"]
    url: Annotated[str, Field(max_length=500)] | None = None
    page_category: PageCategory | None = None
    campaign_id: Annotated[str, Field(max_length=128)] | None = None
    duration_s: Annotated[int, Field(ge=0, le=86_400)] | None = None
    seconds_after_send: Annotated[int, Field(ge=0)] | None = None  # click timing: link scanners click within seconds
    is_bot: bool = False  # source already flagged it (Apple MPP prefetch, security scanner, crawler)

    @field_validator("ts")
    @classmethod
    def _aware_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("ts must be timezone-aware")
        return v.astimezone(timezone.utc)

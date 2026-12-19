"""Long-term memory records. Everything stored is masked text with provenance (call, quote, time)."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import Field

from app.contracts.base import StrictModel
from app.contracts.evidence import Evidence
from app.contracts.objections import Category, Escalation, Severity
from app.contracts.scoring import IntentBand

FactField = Literal["name", "course", "budget", "timeline", "background"]
PROFILE_SCHEMA = "1"


class PastValue(StrictModel):
    value: dict[str, Any]
    call_id: str
    observed_at: datetime


class FactRecord(StrictModel):
    field: FactField
    value: dict[str, Any]  # the verified extractor value, as JSON
    confidence: Annotated[float, Field(ge=0, le=1)]
    evidence: Evidence      # the quote that supports it (provenance)
    call_id: str
    observed_at: datetime   # EVENT time of the call, not when we processed it
    history: Annotated[list[PastValue], Field(max_length=5)] = []  # superseded values, newest first


class ObjectionEvent(StrictModel):
    category: Category
    severity: Severity
    escalation: Escalation | None = None
    call_id: str
    at: datetime


class IntentPoint(StrictModel):
    call_id: str
    at: datetime
    score: Annotated[int, Field(ge=0, le=100)]
    band: IntentBand
    alignment: str


class PendingEpisode(StrictModel):
    """An episode whose vector entry could not be written yet (embedder or vector store down); retried later."""
    call_id: str
    at: datetime
    text: Annotated[str, Field(max_length=1500)]
    summary: Annotated[str, Field(max_length=300)]
    band: IntentBand | None = None
    categories: list[Category] = []
    needs_human: bool = False


class LeadProfile(StrictModel):
    schema_version: str = PROFILE_SCHEMA
    lead_id: Annotated[str, Field(min_length=1, max_length=128)]
    facts: dict[str, FactRecord] = {}
    objections: Annotated[list[ObjectionEvent], Field(max_length=30)] = []
    intents: Annotated[list[IntentPoint], Field(max_length=20)] = []
    call_ids: Annotated[list[str], Field(max_length=100)] = []      # processed calls: makes writes idempotent
    pending_episodes: Annotated[list[PendingEpisode], Field(max_length=20)] = []  # vector entries still to be written
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None

    @property
    def trend(self) -> Literal["up", "down", "flat", "unknown"]:
        if len(self.intents) < 2:
            return "unknown"
        a, b = sorted(self.intents, key=lambda p: p.at)[-2:]
        return "up" if b.score - a.score >= 10 else "down" if a.score - b.score >= 10 else "flat"


class EpisodeHit(StrictModel):
    call_id: str        # anonymised (hashed) for cross-lead hits
    score: float
    at: datetime
    band: IntentBand
    categories: list[Category]
    needs_human: bool = False
    summary: str | None = None  # only for same-lead recall; never for cross-lead hits
    same_lead: bool


class LeadContext(StrictModel):
    """What agents and counsellors get at the start of a call."""
    lead_id: str
    known: bool                                  # a profile exists
    facts: dict[str, FactRecord] = {}
    prior_categories: list[Category] = []        # objection categories from OTHER calls: feeds ObjectionAgent
    last_intent: IntentPoint | None = None
    trend: Literal["up", "down", "flat", "unknown"] = "unknown"
    had_escalation: bool = False
    similar: list[EpisodeHit] = []
    degraded: bool = False                       # memory was unavailable: proceed without it
    notes: list[str] = []

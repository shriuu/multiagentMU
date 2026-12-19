"""Agent 3: intent and lead-quality scorer.

The model proposes *signals* with evidence; code turns signals into the score
(see docs/agents/). This keeps the number explainable and reproducible, and
avoids "the model said 90% sure" (design.md: lanes come from checkable facts).
"""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from .base import StrictModel
from .evidence import Evidence
from .fields import Confidence


class SignalKind(StrEnum):
    ASKED_ABOUT_FEES = "asked_about_fees"
    ASKED_ABOUT_DEADLINE = "asked_about_deadline"
    ASKED_NEXT_STEPS = "asked_next_steps"
    SHARED_BUDGET = "shared_budget"
    SHARED_TIMELINE = "shared_timeline"
    COMPARING_OTHERS = "comparing_others"
    NEEDS_FAMILY_APPROVAL = "needs_family_approval"
    NON_COMMITTAL = "non_committal"
    DECISION_MAKER_PRESENT = "decision_maker_present"
    EXPLICIT_COMMITMENT = "explicit_commitment"
    EXPLICIT_DISINTEREST = "explicit_disinterest"
    REQUESTED_CALLBACK = "requested_callback"


class Polarity(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class Signal(StrictModel):
    kind: SignalKind
    polarity: Polarity
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=3)]
    confidence: Confidence


class IntentBand(StrEnum):
    HOT = "hot"      # score >= 70
    WARM = "warm"    # 40-69
    COLD = "cold"    # < 40


def band_for(score: int) -> IntentBand:
    return IntentBand.HOT if score >= 70 else IntentBand.WARM if score >= 40 else IntentBand.COLD


class Alignment(StrEnum):
    """How the call evidence compares with the lead's behaviour outside the call."""
    ALIGNED = "aligned"
    CALL_STRONGER = "call_stronger"                # keen on the call, little activity: new lead or untracked channel
    ENGAGEMENT_STRONGER = "engagement_stronger"    # active online, guarded on the call: follow up
    NO_ACTIVITY = "no_activity"                    # analytics available but the lead has no events in the window
    NO_ANALYTICS = "no_analytics"                  # analytics unavailable (no lead id, source down): call only


class Contribution(StrictModel):
    bucket: Annotated[str, Field(max_length=40)]
    points: float
    count: Annotated[int, Field(ge=0)]


class EngagementSummary(StrictModel):
    window_days: Annotated[int, Field(ge=1, le=365)]
    events_considered: Annotated[int, Field(ge=0)]
    events_ignored: Annotated[int, Field(ge=0)]  # bots, duplicates, outside the window, in the future
    last_activity_days: Annotated[float, Field(ge=0)] | None = None
    contributions: Annotated[list[Contribution], Field(max_length=16)] = []
    negative_flags: Annotated[list[str], Field(max_length=5)] = []  # e.g. "unsubscribed"


class ScoringOutput(StrictModel):
    score: Annotated[int, Field(ge=0, le=100)]          # combined, computed by code
    band: IntentBand
    call_score: Annotated[int, Field(ge=0, le=100)]
    engagement_score: Annotated[int, Field(ge=0, le=100)] | None = None
    alignment: Alignment
    signals: Annotated[list[Signal], Field(max_length=20)] = []
    engagement: EngagementSummary | None = None
    reasons: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=10)] = []
    next_best_action: Annotated[str, Field(max_length=200)] | None = None
    confidence: Confidence = 0.0

    @model_validator(mode="after")
    def _consistent(self) -> "ScoringOutput":
        if self.band is not band_for(self.score):
            raise ValueError(f"band {self.band.value} inconsistent with score {self.score}")
        if (self.engagement_score is None) != (self.engagement is None):
            raise ValueError("engagement_score and engagement summary must be set together")
        if self.alignment is Alignment.NO_ANALYTICS and self.engagement is not None:
            raise ValueError("no_analytics must not carry an engagement summary")
        return self

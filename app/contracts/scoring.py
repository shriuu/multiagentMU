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


class ScoringOutput(StrictModel):
    score: Annotated[int, Field(ge=0, le=100)]
    band: IntentBand
    signals: Annotated[list[Signal], Field(max_length=20)] = []
    next_best_action: Annotated[str, Field(max_length=200)] | None = None
    confidence: Confidence = 0.0

    @model_validator(mode="after")
    def _band_matches_score(self) -> "ScoringOutput":
        if self.band is not band_for(self.score):
            raise ValueError(f"band {self.band.value} inconsistent with score {self.score}")
        return self

"""Agent 4: objection and concern detector. Categories follow docs/design.md."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from .base import StrictModel
from .evidence import Evidence
from .fields import Confidence


class Category(StrEnum):
    FEES = "fees"
    SCHOLARSHIP_OR_LOAN = "scholarship_or_loan"
    PLACEMENTS_AND_RETURN = "placements_and_return"
    ELIGIBILITY = "eligibility"
    TIME_COMMITMENT = "time_commitment"
    RELOCATION = "relocation"
    FAMILY_APPROVAL = "family_approval"
    COMPARING_PROGRAMMES = "comparing_programmes"
    CREDIBILITY = "credibility"
    CAREER_FIT = "career_fit"
    OTHER = "other"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Escalation(StrEnum):
    """Never auto-handled: routed to a human (design.md red lane)."""
    REFUND = "refund"
    COMPLAINT = "complaint"
    DISTRESS = "distress"


class Objection(StrictModel):
    category: Category
    explicit: bool  # False = indirect ("ghar pe puchna padega")
    severity: Severity
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=3)]
    summary: Annotated[str, Field(min_length=1, max_length=200)]
    escalation: Escalation | None = None
    confidence: Confidence


class ObjectionOutput(StrictModel):
    objections: Annotated[list[Objection], Field(max_length=15)] = []
    no_objections_found: bool

    @model_validator(mode="after")
    def _flag_matches_list(self) -> "ObjectionOutput":
        if self.no_objections_found == bool(self.objections):
            raise ValueError("no_objections_found must be true exactly when objections is empty")
        return self

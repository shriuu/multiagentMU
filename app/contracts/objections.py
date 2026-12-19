"""Agent 4: objection and concern detector. Categories follow docs/design.md."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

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
    found_by: Annotated[list[Literal["rules", "model"]], Field(min_length=1, max_length=2)] = ["rules"]
    recurring: bool = False  # same category was raised on an earlier call (from long-term memory)


class ObjectionOutput(StrictModel):
    objections: Annotated[list[Objection], Field(max_length=15)] = []
    no_objections_found: bool
    needs_human: bool = False  # true iff any objection carries an escalation: Person B routes it to the red lane
    warnings: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=30)] = []

    @model_validator(mode="after")
    def _flag_matches_list(self) -> "ObjectionOutput":
        if self.no_objections_found == bool(self.objections):
            raise ValueError("no_objections_found must be true exactly when objections is empty")
        if self.needs_human != any(o.escalation is not None for o in self.objections):
            raise ValueError("needs_human must be true exactly when an objection has an escalation")
        return self

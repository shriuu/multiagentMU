"""Counsellor quality and compliance checker. Judges the COUNSELLOR's words, never the prospect's."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .base import StrictModel
from .evidence import Evidence
from .fields import Confidence
from .objections import Severity


class ViolationKind(StrEnum):
    GUARANTEE_CLAIM = "guarantee_claim"                # job / placement / salary / admission promised
    PRESSURE_TACTIC = "pressure_tactic"                # false urgency
    UNAPPROVED_DISCOUNT = "unapproved_discount"        # fee waiver or scholarship promised on the call
    REFUND_PROMISE = "refund_promise"
    COMPETITOR_DISPARAGEMENT = "competitor_disparagement"
    DISRESPECTFUL = "disrespectful"
    OFF_CHANNEL_PAYMENT = "off_channel_payment"        # pay me / personal account / cash


class Violation(StrictModel):
    kind: ViolationKind
    severity: Severity
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=3)]
    summary: Annotated[str, Field(min_length=1, max_length=200)]
    confidence: Confidence
    found_by: Annotated[list[Literal["rules", "model"]], Field(min_length=1, max_length=2)] = ["rules"]


class QualityCheckName(StrEnum):
    GREETING = "greeting"
    NEEDS_DISCOVERY = "needs_discovery"
    ANSWERED_QUESTIONS = "answered_questions"
    NEXT_STEP_AGREED = "next_step_agreed"
    TALK_BALANCE = "talk_balance"


class QualityCheck(StrictModel):
    name: QualityCheckName
    passed: bool
    detail: Annotated[str, Field(max_length=200)] = ""


class ComplianceOutput(StrictModel):
    violations: Annotated[list[Violation], Field(max_length=20)] = []
    checks: Annotated[list[QualityCheck], Field(max_length=10)] = []
    quality_score: Annotated[int, Field(ge=0, le=100)]
    compliant: bool
    needs_human: bool = False  # true iff any violation is high severity
    warnings: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=30)] = []

    @model_validator(mode="after")
    def _flags(self) -> "ComplianceOutput":
        if self.compliant == bool(self.violations):
            raise ValueError("compliant must be true exactly when there are no violations")
        if self.needs_human != any(v.severity is Severity.HIGH for v in self.violations):
            raise ValueError("needs_human must be true exactly when a violation is high severity")
        return self

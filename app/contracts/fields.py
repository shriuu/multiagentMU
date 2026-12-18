"""Generic extracted-field wrapper: value + status + confidence + evidence."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Generic, TypeVar

from pydantic import Field, model_validator

from .base import StrictModel
from .evidence import Evidence

V = TypeVar("V")
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class FieldStatus(StrEnum):
    FOUND = "found"
    NOT_MENTIONED = "not_mentioned"  # the call never touched it: a valid, common answer
    AMBIGUOUS = "ambiguous"          # conflicting or vague statements


class Extracted(StrictModel, Generic[V]):
    """Never guess: absence is `not_mentioned` with value None, not an empty string."""

    status: FieldStatus = FieldStatus.NOT_MENTIONED
    value: V | None = None
    confidence: Confidence = 0.0
    evidence: Annotated[list[Evidence], Field(max_length=5)] = []

    @model_validator(mode="after")
    def _consistent(self) -> "Extracted[V]":
        if self.status is FieldStatus.NOT_MENTIONED:
            if self.value is not None or self.evidence:
                raise ValueError("not_mentioned must have no value and no evidence")
        elif not self.evidence:
            raise ValueError(f"{self.status.value} requires at least one evidence quote")
        if self.status is FieldStatus.FOUND and self.value is None:
            raise ValueError("found requires a value")
        return self

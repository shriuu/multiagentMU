"""Agent 2: info extractor (name, course, budget, timeline, background)."""
from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from .base import StrictModel
from .fields import Extracted


class PersonRole(StrEnum):
    STUDENT = "student"
    PARENT = "parent"


class NameValue(StrictModel):
    text: Annotated[str, Field(min_length=1, max_length=100)]  # usually a mask tag, e.g. "<PERSON_1>"
    role: PersonRole


class CourseValue(StrictModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    alternatives_considered: Annotated[list[str], Field(max_length=5)] = []


class BudgetBasis(StrEnum):
    TOTAL = "total"
    PER_YEAR = "per_year"
    PER_MONTH = "per_month"
    UNSPECIFIED = "unspecified"


class BudgetValue(StrictModel):
    min_amount: Annotated[int, Field(ge=0)] | None = None
    max_amount: Annotated[int, Field(ge=0)] | None = None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "INR"
    basis: BudgetBasis = BudgetBasis.UNSPECIFIED
    needs_loan: bool | None = None

    @model_validator(mode="after")
    def _range(self) -> "BudgetValue":
        if self.min_amount is None and self.max_amount is None and self.needs_loan is None:
            raise ValueError("budget needs an amount or a loan signal")
        if None not in (self.min_amount, self.max_amount) and self.min_amount > self.max_amount:
            raise ValueError("min_amount > max_amount")
        return self


class TimelineValue(StrictModel):
    stated: Annotated[str, Field(min_length=1, max_length=120)]  # their words, e.g. "next intake"
    earliest_start: date | None = None  # only when resolvable; never guessed


class BackgroundValue(StrictModel):
    education: Annotated[str, Field(max_length=120)] | None = None
    years_experience: Annotated[float, Field(ge=0, le=60)] | None = None
    current_role: Annotated[str, Field(max_length=120)] | None = None
    industry: Annotated[str, Field(max_length=120)] | None = None

    @model_validator(mode="after")
    def _nonempty(self) -> "BackgroundValue":
        if not any(v is not None for v in (self.education, self.years_experience, self.current_role, self.industry)):
            raise ValueError("background has no content")
        return self


class ExtractorOutput(StrictModel):
    name: Extracted[NameValue] = Extracted[NameValue]()
    course: Extracted[CourseValue] = Extracted[CourseValue]()
    budget: Extracted[BudgetValue] = Extracted[BudgetValue]()
    timeline: Extracted[TimelineValue] = Extracted[TimelineValue]()
    background: Extracted[BackgroundValue] = Extracted[BackgroundValue]()
    # Machine-readable notes from code-side verification (dropped evidence, corrected amounts, rule fills).
    warnings: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=30)] = []

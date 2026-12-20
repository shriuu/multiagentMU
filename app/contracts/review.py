"""Validator/merger output: what the dashboard and CRM receive."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field

from .base import SCHEMA_VERSION, StrictModel
from .evidence import Evidence
from .summary import NextAction


class Lane(StrEnum):
    GREEN = "green"  # verified, no doubt
    AMBER = "amber"  # usable, a person should glance at it
    RED = "red"      # a person must handle it; automatic next actions are blocked


class ReviewItem(StrictModel):
    source: str  # agent name
    label: Annotated[str, Field(max_length=200)]
    lane: Lane
    reasons: list[str] = []
    evidence: list[Evidence] = []
    confidence: float = 1.0


class MergedReport(StrictModel):
    schema_version: str = SCHEMA_VERSION
    call_id: str
    lead_id: str | None = None
    lane: Lane
    needs_human_review: bool
    actions_blocked: bool
    reasons: list[str] = []
    items: list[ReviewItem] = []
    contradictions: list[str] = []
    dropped: list[str] = []  # claims removed because their evidence does not exist
    summary: str = ""
    next_action: NextAction | None = None
    intent_score: int | None = None
    intent_band: str | None = None
    quality_score: int | None = None
    agent_status: dict[str, str] = {}

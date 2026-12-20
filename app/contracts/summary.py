"""Summary and next-action writer. Internal note for the counsellor; nothing here is sent to a prospect."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field

from .base import StrictModel
from .evidence import Evidence


class ActionType(StrEnum):
    COUNSELLOR_REVIEW = "counsellor_review"
    NO_CONTACT = "no_contact"
    SEND_APPLICATION_LINK = "send_application_link"
    SEND_FEE_DETAILS = "send_fee_details"
    FOLLOW_UP_FAMILY = "follow_up_family"
    SCHEDULE_CALLBACK = "schedule_callback"
    ANSWER_QUESTION = "answer_question"
    CLARIFY_HESITATION = "clarify_hesitation"
    SEND_PROGRAMME_INFO = "send_programme_info"


class NextAction(StrictModel):
    action: ActionType  # always chosen by code, never by the model
    reason: Annotated[str, Field(min_length=1, max_length=200)]
    due_in_days: Annotated[int, Field(ge=0, le=30)] | None = None
    evidence: Annotated[list[Evidence], Field(max_length=3)] = []


class KeyPoint(StrictModel):
    text: Annotated[str, Field(min_length=1, max_length=200)]
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=3)]


class SummaryOutput(StrictModel):
    summary: Annotated[str, Field(min_length=1, max_length=800)]
    key_points: Annotated[list[KeyPoint], Field(max_length=8)] = []
    open_questions: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=10)] = []
    next_action: NextAction
    warnings: Annotated[list[Annotated[str, Field(max_length=200)]], Field(max_length=30)] = []

"""Agent 1: transcript cleaner and speaker separator."""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from .base import StrictModel
from .transcript import Transcript


class ChangeKind(StrEnum):
    FILLER_REMOVED = "filler_removed"
    SPEAKER_RELABELLED = "speaker_relabelled"
    TURNS_MERGED = "turns_merged"
    TURN_SPLIT = "turn_split"
    NORMALISED = "normalised"
    MARKED_UNCLEAR = "marked_unclear"


class Change(StrictModel):
    kind: ChangeKind
    turn_id: Annotated[int, Field(ge=0)]  # id in the OUTPUT transcript
    detail: Annotated[str, Field(max_length=200)] = ""


class CleanerOutput(StrictModel):
    transcript: Transcript
    usable: bool
    unusable_reason: Annotated[str, Field(max_length=300)] | None = None
    turns_in: Annotated[int, Field(ge=0)]
    unknown_speaker_turns: Annotated[int, Field(ge=0)]
    changes: Annotated[list[Change], Field(max_length=500)] = []

    @model_validator(mode="after")
    def _reason_iff_unusable(self) -> "CleanerOutput":
        if self.usable == (self.unusable_reason is not None):
            raise ValueError("unusable_reason must be set exactly when usable is false")
        return self


class RawSegment(StrictModel):
    """One piece of speech-to-text or pasted transcript, before cleaning."""

    speaker_label: Annotated[str, Field(max_length=64)] | None = None  # "Counsellor", "SPEAKER_01" or None
    text: Annotated[str, Field(max_length=20000)]
    start_ms: Annotated[int, Field(ge=0)] | None = None
    end_ms: Annotated[int, Field(ge=0)] | None = None


class CleanerInput(StrictModel):
    call_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")]
    segments: Annotated[list[RawSegment], Field(min_length=1, max_length=5000)]
    masked: bool = True  # unmasked input is rejected: PII must be tagged before any agent sees it

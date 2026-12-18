"""Transcript format: the one input every agent receives.

Two interchangeable encodings:
  * JSON (the model below), used on the wire and in storage.
  * Line text, one turn per line, easy to hand-write for the golden set:
        [0] counsellor: Hello, thanks for calling.
        [1] student: Fees kitni hai? {unclear}

Turn ids are contiguous from 0 so an evidence reference is just an int and
"turns 14 to 22" in an error message is unambiguous.
"""
from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from .base import SCHEMA_VERSION, StrictModel

MAX_TURNS = 2000
MAX_TURN_CHARS = 4000


class Speaker(StrEnum):
    STUDENT = "student"
    PARENT = "parent"
    COUNSELLOR = "counsellor"
    UNKNOWN = "unknown"


# Speakers whose words count as the prospect's own (used by evidence rules).
PROSPECT_SPEAKERS = frozenset({Speaker.STUDENT, Speaker.PARENT})


class Turn(StrictModel):
    id: Annotated[int, Field(ge=0)]
    speaker: Speaker
    text: Annotated[str, Field(min_length=1, max_length=MAX_TURN_CHARS)]
    unclear: bool = False  # audio or text flagged unintelligible nearby
    start_ms: Annotated[int, Field(ge=0)] | None = None
    end_ms: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def _times_ordered(self) -> "Turn":
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms before start_ms")
        return self


class Transcript(StrictModel):
    schema_version: str = SCHEMA_VERSION
    call_id: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")]
    turns: Annotated[list[Turn], Field(min_length=1, max_length=MAX_TURNS)]
    masked: bool = True  # PII already replaced by tags; agents must never be fed unmasked text

    @model_validator(mode="after")
    def _ids_contiguous(self) -> "Transcript":
        for expected, turn in enumerate(self.turns):
            if turn.id != expected:
                raise ValueError(f"turn ids must be contiguous from 0; got {turn.id} at position {expected}")
        return self

    def turn(self, turn_id: int) -> Turn:
        return self.turns[turn_id]

    @property
    def content_hash(self) -> str:
        """Stable hash of what agents actually see (speaker, text, unclear).

        Excludes timestamps and call_id so re-ingesting the same words yields
        the same idempotency key and hits the same caches.
        """
        canon = [[t.speaker.value, t.text, t.unclear] for t in self.turns]
        blob = json.dumps(canon, ensure_ascii=False, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def to_text(self) -> str:
        lines = [
            f"[{t.id}] {t.speaker.value}: {t.text}" + (" {unclear}" if t.unclear else "")
            for t in self.turns
        ]
        return "\n".join(lines)

    @classmethod
    def from_text(cls, call_id: str, text: str, masked: bool = True) -> "Transcript":
        turns: list[Turn] = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            m = _LINE.match(line)
            if not m:
                raise ValueError(f"line {lineno}: expected '[id] speaker: text'")
            body, unclear = m["text"], False
            if body.endswith(" {unclear}"):
                body, unclear = body[: -len(" {unclear}")], True
            turns.append(Turn(id=int(m["id"]), speaker=Speaker(m["speaker"]), text=body, unclear=unclear))
        return cls(call_id=call_id, turns=turns, masked=masked)


_LINE = re.compile(r"^\[(?P<id>\d+)\]\s+(?P<speaker>student|parent|counsellor|unknown):\s?(?P<text>.+)$")

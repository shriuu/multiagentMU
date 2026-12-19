"""Evidence: every claim an agent makes points at a quote in a turn.

`check_evidence` is deterministic code, not a model. Rules (from docs/design.md):
  * normalise only case, spaces, punctuation and Unicode form;
  * exact = normalised quote is a substring of the normalised turn;
  * fuzzy = close but not exact, and at best "amber";
  * any fuzzy match whose negation words differ is rejected, because one
    dropped "nahi" reverses the meaning yet still scores as very similar.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from enum import StrEnum
from typing import Annotated

from pydantic import Field

from .base import StrictModel
from .transcript import PROSPECT_SPEAKERS, Speaker, Transcript

FUZZY_THRESHOLD = 0.88
# Roman Hindi, Devanagari and English negations. Extend as the golden set grows.
NEGATIONS = frozenset(
    {"nahi", "nahin", "nhi", "nai", "na", "mat", "no", "not", "never", "cannot", "cant", "dont", "wont", "without",
     "नहीं", "नही", "मत", "ना", "बिना"}
)

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("'", "").replace("\u2019", "")  # don't -> dont, not "don t"
    # Strip punctuation and symbols by Unicode category. NOT `[^\w\s]`: Devanagari vowel signs and the
    # virama are combining marks (not \w), so that would shred "नहीं" into "नह" and hide Hindi negations.
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return _WS.sub(" ", text).strip()


def _negations(norm: str) -> frozenset[str]:
    return frozenset(w for w in norm.split() if w in NEGATIONS)


class MatchKind(StrEnum):
    EXACT = "exact"
    FUZZY = "fuzzy"
    FAILED = "failed"


class Evidence(StrictModel):
    turn_id: Annotated[int, Field(ge=0)]
    quote: Annotated[str, Field(min_length=1, max_length=500)]  # original words, never translated
    gloss: Annotated[str, Field(max_length=500)] | None = None  # optional English gloss, kept separate


class EvidenceCheck(StrictModel):
    turn_id: int
    match: MatchKind
    speaker: Speaker | None
    speaker_ok: bool
    reason: str = ""


def check_evidence(
    transcript: Transcript, ev: Evidence, *, require_prospect: bool = False
) -> EvidenceCheck:
    if ev.turn_id >= len(transcript.turns):
        return EvidenceCheck(turn_id=ev.turn_id, match=MatchKind.FAILED, speaker=None, speaker_ok=False,
                             reason="turn_id out of range")
    turn = transcript.turns[ev.turn_id]
    q, t = normalise(ev.quote), normalise(turn.text)
    speaker_ok = (turn.speaker in PROSPECT_SPEAKERS) or not require_prospect
    if not q:
        return EvidenceCheck(turn_id=ev.turn_id, match=MatchKind.FAILED, speaker=turn.speaker,
                             speaker_ok=speaker_ok, reason="empty quote after normalisation")
    if q in t:
        return EvidenceCheck(turn_id=ev.turn_id, match=MatchKind.EXACT, speaker=turn.speaker, speaker_ok=speaker_ok)
    ratio = _best_window_ratio(q, t)
    if ratio >= FUZZY_THRESHOLD:
        if _negations(q) != _negations(_matching_window(q, t)):
            return EvidenceCheck(turn_id=ev.turn_id, match=MatchKind.FAILED, speaker=turn.speaker,
                                 speaker_ok=speaker_ok, reason="negation mismatch")
        return EvidenceCheck(turn_id=ev.turn_id, match=MatchKind.FUZZY, speaker=turn.speaker, speaker_ok=speaker_ok,
                             reason=f"ratio={ratio:.2f}")
    return EvidenceCheck(turn_id=ev.turn_id, match=MatchKind.FAILED, speaker=turn.speaker, speaker_ok=speaker_ok,
                         reason=f"ratio={ratio:.2f}")


def _windows(q: str, t: str):
    qw, tw = q.split(), t.split()
    n = len(qw)
    for size in {max(1, n - 1), n, n + 1}:
        for i in range(0, max(1, len(tw) - size + 1)):
            yield " ".join(tw[i : i + size])


def _best_window_ratio(q: str, t: str) -> float:
    return max((SequenceMatcher(None, q, w).ratio() for w in _windows(q, t)), default=0.0)


def _matching_window(q: str, t: str) -> str:
    return max(_windows(q, t), key=lambda w: SequenceMatcher(None, q, w).ratio(), default="")

"""Loader for the unified golden set (data/golden/{dev,heldout}.json) and the held-out lock.

Dev calls may be used to tune rules and prompts. Held-out calls are for reporting only: their sha256 is
committed in HELDOUT.sha256, so any edit to them shows up in review and fails `test_heldout_is_locked`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.contracts import Transcript
from app.contracts.analytics import AnalyticsEvent

ROOT = Path(__file__).parents[2] / "data" / "golden"
AS_OF = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
KINDS = ("clear_en", "hinglish", "indirect", "trap")


@dataclass(frozen=True)
class GoldCall:
    id: str
    split: str
    kind: str
    tags: tuple[str, ...]
    transcript: Transcript
    events: tuple[AnalyticsEvent, ...]
    extractor: dict
    scorer: dict
    objections: dict


def heldout_digest() -> str:
    return hashlib.sha256((ROOT / "heldout.json").read_bytes()).hexdigest()


def heldout_intact() -> bool:
    return heldout_digest() == (ROOT / "HELDOUT.sha256").read_text().split()[0]


def _event_source(kind: str) -> str:
    return {"email_open": "email", "email_click": "email", "unsubscribe": "email", "email_bounce": "email",
            "spam_complaint": "email", "session_registered": "session", "session_attended": "session"}.get(kind, "web")


def _build(c: dict) -> GoldCall:
    events = tuple(
        AnalyticsEvent(event_id=f"{c['id']}-e{i}", lead_id=c["id"], kind=k, ts=AS_OF - timedelta(days=d),
                       source=_event_source(k), **extra)
        for i, (k, d, extra) in enumerate(c["events"]))
    return GoldCall(id=c["id"], split=c["split"], kind=c["kind"], tags=tuple(c["tags"]),
                    transcript=Transcript.from_text(c["id"], c["transcript"]), events=events,
                    extractor=c["gold"]["extractor"], scorer=c["gold"]["scorer"], objections=c["gold"]["objections"])


def load(split: str = "all") -> list[GoldCall]:
    """split: dev | heldout | all"""
    if split not in ("dev", "heldout", "all"):
        raise ValueError(f"unknown split {split!r}")
    files = ["dev.json", "heldout.json"] if split == "all" else [f"{split}.json"]
    out = []
    for f in files:
        out += [_build(c) for c in json.loads((ROOT / f).read_text(encoding="utf-8"))["calls"]]
    return out

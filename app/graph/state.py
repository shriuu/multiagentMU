"""Call state machine. Only the listed transitions are legal, so a bug cannot skip validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.observability import event
from app.ports.interfaces import Clock


class State(StrEnum):
    RECEIVED = "received"
    TRANSCRIBING = "transcribing"
    ANALYSING = "analysing"      # clean -> extract -> (score || objections), compliance in parallel
    SUMMARISING = "summarising"
    VALIDATING = "validating"
    DELIVERING = "delivering"
    COMPLETED = "completed"      # green: delivered
    REVIEW = "review"            # amber or red: delivered, waiting for a person
    REJECTED = "rejected"        # input unusable; retrying will not help
    FAILED = "failed"            # something broke; the job may be retried


S = State
TRANSITIONS: dict[State, frozenset[State]] = {
    S.RECEIVED: frozenset({S.TRANSCRIBING, S.ANALYSING, S.FAILED}),
    S.TRANSCRIBING: frozenset({S.ANALYSING, S.REJECTED, S.FAILED}),
    S.ANALYSING: frozenset({S.SUMMARISING, S.REJECTED, S.FAILED}),
    S.SUMMARISING: frozenset({S.VALIDATING, S.FAILED}),
    S.VALIDATING: frozenset({S.DELIVERING, S.FAILED}),
    S.DELIVERING: frozenset({S.COMPLETED, S.REVIEW, S.FAILED}),
    S.COMPLETED: frozenset(), S.REVIEW: frozenset(), S.REJECTED: frozenset(), S.FAILED: frozenset(),
}
TERMINAL = frozenset(s for s, nxt in TRANSITIONS.items() if not nxt)


class IllegalTransition(Exception):
    pass


@dataclass
class CallState:
    call_id: str
    clock: Clock
    state: State = S.RECEIVED
    history: list[tuple[str, int]] = field(default_factory=list)  # (state, ms since start)

    def __post_init__(self):
        self._t0 = self.clock.monotonic()
        self.history.append((self.state.value, 0))

    def to(self, new: State) -> None:
        if new not in TRANSITIONS[self.state]:
            raise IllegalTransition(f"{self.state.value} -> {new.value}")
        self.state = new
        ms = int((self.clock.monotonic() - self._t0) * 1000)
        self.history.append((new.value, ms))
        event("state", call_id=self.call_id, state=new.value, ms=ms)

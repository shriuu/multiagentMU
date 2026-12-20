"""app/graph/state.py: the call state machine only takes listed transitions."""
import itertools

import pytest
from hypothesis import given, strategies as st

from app.graph.state import TERMINAL, TRANSITIONS, CallState, IllegalTransition, State
from app.ports.fakes import FakeClock

S = State
ALL = list(State)


def test_happy_path_is_legal_and_records_timing():
    clock = FakeClock(0.0)
    cs = CallState("c1", clock)
    assert cs.state is S.RECEIVED and cs.history == [("received", 0)]
    for nxt, delay in [(S.ANALYSING, 0.5), (S.SUMMARISING, 1.0), (S.VALIDATING, 0.25), (S.DELIVERING, 0.25),
                       (S.COMPLETED, 0.0)]:
        clock.now += delay
        cs.to(nxt)
    assert cs.state is S.COMPLETED
    assert cs.history == [("received", 0), ("analysing", 500), ("summarising", 1500), ("validating", 1750),
                          ("delivering", 2000), ("completed", 2000)]


def test_transcribing_path_reaches_analysis():
    cs = CallState("c1", FakeClock())
    cs.to(S.TRANSCRIBING)
    cs.to(S.ANALYSING)
    assert cs.state is S.ANALYSING


def test_illegal_transition_raises_and_leaves_state_unchanged():
    cs = CallState("c1", FakeClock())
    with pytest.raises(IllegalTransition, match="received -> completed"):
        cs.to(S.COMPLETED)  # would skip validation and delivery
    assert cs.state is S.RECEIVED
    assert cs.history == [("received", 0)]  # nothing recorded for the rejected move


def test_skipping_validation_is_illegal():
    cs = CallState("c1", FakeClock())
    cs.to(S.ANALYSING)
    cs.to(S.SUMMARISING)
    with pytest.raises(IllegalTransition):
        cs.to(S.DELIVERING)


@pytest.mark.parametrize("terminal", sorted(TERMINAL))
def test_terminal_states_have_no_exits(terminal):
    cs = CallState("c1", FakeClock())
    cs.state = terminal  # reach the terminal state directly, as a stored job would
    for target in ALL:
        with pytest.raises(IllegalTransition):
            cs.to(target)


def test_terminal_set_is_exactly_the_four_final_outcomes():
    assert TERMINAL == {S.COMPLETED, S.REVIEW, S.REJECTED, S.FAILED}


def test_every_illegal_pair_raises_and_every_legal_pair_passes():
    for src, dst in itertools.product(ALL, ALL):
        cs = CallState("c1", FakeClock())
        cs.state = src
        if dst in TRANSITIONS[src]:
            cs.to(dst)
            assert cs.state is dst
        else:
            with pytest.raises(IllegalTransition):
                cs.to(dst)
            assert cs.state is src


@given(st.lists(st.sampled_from(ALL), max_size=30))
def test_random_move_sequences_never_corrupt_state(moves):
    cs = CallState("c1", FakeClock())
    for target in moves:
        before = cs.state
        try:
            cs.to(target)
        except IllegalTransition:
            assert cs.state is before
        else:
            assert target in TRANSITIONS[before]
    # history is exactly the accepted path, starting from RECEIVED
    assert cs.history[0][0] == "received"
    assert [s for s, _ in cs.history][-1] == cs.state.value

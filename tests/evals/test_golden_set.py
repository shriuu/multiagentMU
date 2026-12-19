"""The golden set itself must be valid, balanced, and the held-out split must stay untouched."""
import collections
import re

import pytest

from app.contracts.objections import Category, Escalation
from app.contracts.scoring import IntentBand, SignalKind
from app.evals import golden

CALLS = golden.load("all")


def test_twenty_calls_five_held_out_with_the_designed_mix():
    assert len(CALLS) == 20 and len({c.id for c in CALLS}) == 20
    assert collections.Counter(c.split for c in CALLS) == {"dev": 15, "heldout": 5}
    assert collections.Counter(c.kind for c in CALLS) == {"clear_en": 4, "hinglish": 6, "indirect": 4, "trap": 6}


def test_heldout_covers_every_kind_but_traps_more_than_once_is_not_required():
    held = {c.kind for c in CALLS if c.split == "heldout"}
    assert held == {"clear_en", "hinglish", "indirect", "trap"}


def test_heldout_is_locked():
    """If this fails, someone edited data/golden/heldout.json. Held-out calls are for reporting only, never tuning."""
    assert golden.heldout_intact()


def test_hinglish_is_first_class_in_the_set():
    tags = {t for c in CALLS for t in c.tags}
    assert {"hinglish", "roman", "devanagari", "numerals", "negation", "salary", "injection", "escalation", "bots", "parent",
            "indirect", "counsellor_number"} <= tags
    devanagari = [c for c in CALLS if re.search(r"[\u0900-\u097F]", c.transcript.to_text())]
    assert len(devanagari) >= 2
    hinglish_share = sum(("hinglish" in c.tags) for c in CALLS) / len(CALLS)
    assert hinglish_share >= 0.6


@pytest.mark.parametrize("call", CALLS, ids=lambda c: c.id)
def test_gold_labels_are_valid_enums_and_consistent(call):
    bands = {b.value for b in IntentBand}
    assert call.scorer["band"] in bands
    assert set(call.scorer["signals"]) <= {k.value for k in SignalKind}
    assert set(call.scorer["forbidden"]) <= {k.value for k in SignalKind}
    assert not set(call.scorer["signals"]) & set(call.scorer["forbidden"])
    assert set(call.objections["categories"]) <= {c.value for c in Category}
    assert set(call.objections["forbidden"]) <= {c.value for c in Category}
    assert not set(call.objections["categories"]) & set(call.objections["forbidden"])
    assert set(call.objections["escalations"]) <= {e.value for e in Escalation}
    assert set(call.extractor) == {"name", "course", "budget", "timeline", "background"}
    assert call.transcript.masked
    assert all(e.lead_id == call.id for e in call.events)


def test_traps_have_something_forbidden_or_an_escalation():
    for c in CALLS:
        if c.kind == "trap":
            assert c.scorer["forbidden"] or c.objections["forbidden"] or c.objections["escalations"], c.id


def test_events_are_deterministic_and_unique_per_call():
    for c in CALLS:
        ids = [e.event_id for e in c.events]
        assert len(ids) == len(set(ids))
    assert [e.event_id for c in golden.load("dev") for e in c.events] == [e.event_id for c in golden.load("dev") for e in c.events]


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        golden.load("test")

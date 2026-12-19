import pytest
from hypothesis import given, strategies as st

from app.contracts import Evidence, MatchKind, check_evidence, normalise


def ev(turn, quote):
    return Evidence(turn_id=turn, quote=quote)


def test_exact_match_ignores_case_punct_spacing(transcript):
    r = check_evidence(transcript, ev(2, "MERA  budget 15 lakh hai"))
    assert r.match is MatchKind.EXACT


def test_devanagari_and_unicode_forms():
    from app.contracts import Transcript
    t = Transcript.from_text("c", "[0] parent: फीस बहुत ज्यादा है\n")
    assert check_evidence(t, ev(0, "फीस बहुत ज्यादा है")).match is MatchKind.EXACT


def test_fabricated_quote_fails(transcript):
    assert check_evidence(transcript, ev(2, "I will pay full fees today")).match is MatchKind.FAILED


def test_quote_from_wrong_turn_fails(transcript):
    assert check_evidence(transcript, ev(4, "Mera budget 15 lakh hai")).match is MatchKind.FAILED


def test_turn_out_of_range(transcript):
    r = check_evidence(transcript, ev(99, "x"))
    assert r.match is MatchKind.FAILED and "range" in r.reason


def test_fuzzy_is_not_exact(transcript):
    r = check_evidence(transcript, ev(2, "mera budjet 15 lakh hai"))
    assert r.match is MatchKind.FUZZY


def test_dropped_negation_rejected(transcript):
    """One dropped 'nahi' reverses meaning but is textually near-identical."""
    r = check_evidence(transcript, ev(2, "fees zyada honi chahiye"))
    assert r.match is MatchKind.FAILED
    r = check_evidence(transcript, ev(2, "fees zyada nahi honi chahie"))  # typo, negation kept
    assert r.match is MatchKind.FUZZY


def test_added_negation_rejected(transcript):
    assert check_evidence(transcript, ev(4, "I do not want to start next intake")).match is MatchKind.FAILED


def test_speaker_rule(transcript):
    assert check_evidence(transcript, ev(0, "thanks for calling"), require_prospect=True).speaker_ok is False
    assert check_evidence(transcript, ev(1, "Fees kitni hai"), require_prospect=True).speaker_ok is True
    assert check_evidence(transcript, ev(0, "thanks for calling")).speaker_ok is True


@given(st.text(max_size=100))
def test_normalise_idempotent(s):
    assert normalise(normalise(s)) == normalise(s)


@pytest.mark.parametrize("turn_id", range(5))
def test_every_turn_matches_itself(transcript, turn_id):
    text = transcript.turns[turn_id].text.replace("{unclear}", "")
    if normalise(text):
        assert check_evidence(transcript, ev(turn_id, text[:500])).match is MatchKind.EXACT


def test_devanagari_combining_marks_survive_normalisation():
    # regression: a \w-based strip removed matras/virama, shredding Hindi words and hiding negation
    assert normalise("फीस बहुत ज्यादा है।") == "फीस बहुत ज्यादा है"
    assert normalise("नहीं!") == "नहीं"


def test_devanagari_negation_flip_rejected():
    from app.contracts import Transcript
    t = Transcript.from_text("c", "[0] parent: हम यह फीस नहीं दे सकते\n")
    assert check_evidence(t, ev(0, "हम यह फीस नहीं दे सकते")).match is MatchKind.EXACT
    assert check_evidence(t, ev(0, "हम यह फीस दे सकते")).match is MatchKind.FAILED
    assert check_evidence(t, ev(0, "हम यह फिस नहीं दे सकते")).match is MatchKind.FUZZY  # one vowel sign off

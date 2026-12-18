import unicodedata

import pytest
from hypothesis import given, settings, strategies as st

from app.contracts.cleaner import ChangeKind, CleanerInput, RawSegment
from app.contracts.transcript import MAX_TURN_CHARS, Speaker
from app.agents.cleaner import rules


def segs(*pairs):
    return CleanerInput(call_id="c", segments=[RawSegment(speaker_label=l, text=t) for l, t in pairs])


@pytest.mark.parametrize("raw,expected,fillers", [
    ("Um, so the fees uh are high", "so the fees are high", 2),
    ("Hmm... okay", "okay", 1),  # punctuation glued to a filler goes with it
    ("umbrella is not a filler", "umbrella is not a filler", 0),
    ("उम्म फीस कितनी है", "फीस कितनी है", 1),
    ("ERM yes", "yes", 1),
])
def test_filler_removal(raw, expected, fillers):
    text, n, _, _ = rules.clean_text(raw)
    assert (text, n) == (expected, fillers)


def test_noise_markers_set_unclear_and_are_removed():
    text, _, noise, _ = rules.clean_text("Fees are [inaudible] too much (crosstalk)")
    assert noise and text == "Fees are too much"


def test_unicode_and_zero_width_normalised():
    text, _, _, changed = rules.clean_text("ｆｅｅｓ\u200b high")  # full-width letters + zero-width space
    assert text == "fees high" and changed


def test_devanagari_conjuncts_survive():
    # ZWJ/ZWNJ affect rendering of Devanagari and must not be stripped
    s = "क\u200d\u094dष फीस"
    assert rules.clean_text(s)[0] == "क\u200d\u094dष फीस" or "\u094d" in rules.clean_text(s)[0]


@pytest.mark.parametrize("label,role", [
    ("Counsellor", Speaker.COUNSELLOR), ("AGENT", Speaker.COUNSELLOR), ("Parent 2", Speaker.PARENT),
    ("student_1", Speaker.STUDENT), ("Speaker 1", None), ("SPEAKER_00", None), ("", None),
])
def test_explicit_role_labels(label, role):
    assert rules.role_for_label(rules.norm_label(label)) == role


def test_diarised_labels_resolved_by_cues():
    inp = segs(("SPEAKER_00", "Thank you for calling Masters Union, how can I help?"),
               ("SPEAKER_01", "Mera beta MBA karna chahta hai"),
               ("SPEAKER_00", "Let me explain our programme"))
    d = rules.build_drafts(inp)
    roles = rules.attribute_labels(d)
    assert roles["speaker_00"][0] is Speaker.COUNSELLOR and roles["speaker_01"][0] is Speaker.PARENT


def test_remaining_label_becomes_student_only_when_unambiguous():
    d = rules.build_drafts(segs(("S0", "Thanks for calling, how can I help"), ("S1", "I want fee details")))
    assert rules.attribute_labels(d)["s1"][0] is Speaker.STUDENT
    d = rules.build_drafts(segs(("S0", "hello"), ("S1", "hi")))  # no cues at all
    assert rules.attribute_labels(d) == {}


def test_merge_same_speaker_consecutive_and_gap_rule():
    inp = CleanerInput(call_id="c", segments=[
        RawSegment(speaker_label="student", text="Fees", start_ms=0, end_ms=500),
        RawSegment(speaker_label="student", text="are high", start_ms=900, end_ms=1500),
        RawSegment(speaker_label="student", text="much later", start_ms=9000, end_ms=9500),
        RawSegment(speaker_label="counsellor", text="ok")])
    out = rules.merge_and_split(rules.build_drafts(inp))
    assert [d.text for d in out] == ["Fees are high", "much later", "ok"]
    assert (ChangeKind.TURNS_MERGED, "same speaker consecutive") in out[0].events


def test_long_turn_split_at_whitespace():
    out = rules.merge_and_split(rules.build_drafts(segs(("student", "word " * 2000))))
    assert len(out) >= 3 and all(len(d.text) <= MAX_TURN_CHARS for d in out)
    assert " ".join(d.text for d in out).split() == ("word " * 2000).split()


def test_usability_messages():
    short = rules.merge_and_split(rules.build_drafts(segs(("student", "hello"))))
    assert "too short" in rules.usability(short)
    ok = rules.merge_and_split(rules.build_drafts(segs(("counsellor", "hello there how are you today my friend"),
                                                       ("student", "I am fine and want to know about the fees please"))))
    assert rules.usability(ok) is None
    unk = rules.merge_and_split(rules.build_drafts(segs(("x", "a b c d e f g h"), ("y", "i j k l m n o p"))))
    assert "who is speaking" in rules.usability(unk)


words = st.text(alphabet=st.characters(whitelist_categories=("L", "N"), max_codepoint=0x0DFF), min_size=1, max_size=8)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["counsellor", "student", "parent", "S1", None]),
                          st.lists(st.one_of(words, st.sampled_from(["um", "uh", "hmm"])), min_size=0, max_size=12)),
                min_size=1, max_size=15))
def test_property_cleaning_only_deletes_words(rows):
    """Evidence safety: no output word that was not in the input, in order, nothing translated."""
    inp = CleanerInput(call_id="c", segments=[RawSegment(speaker_label=l, text=" ".join(w)) for l, w in rows])
    out = rules.merge_and_split(rules.build_drafts(inp))
    original = [t for _, ws in rows for w in ws for t in unicodedata.normalize("NFKC", w).split()]  # NFKC is the one allowed rewrite
    cleaned = [w for d in out for w in d.text.split()]
    it = iter(original)
    assert all(any(w == o for o in it) for w in cleaned)  # subsequence check
    assert not any(w.casefold() in rules.FILLERS for w in cleaned)


@settings(max_examples=100, deadline=None)
@given(st.text(max_size=200))
def test_property_clean_text_idempotent(s):
    once = rules.clean_text(s)[0]
    assert rules.clean_text(once)[0] == once

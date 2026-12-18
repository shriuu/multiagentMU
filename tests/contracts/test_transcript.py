import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from app.contracts import Speaker, Transcript, Turn

safe_text = st.text(alphabet=st.characters(blacklist_categories=("Cs", "Cc", "Zl", "Zp")), min_size=1, max_size=80).filter(
    lambda s: s.strip() and not s.strip().endswith("{unclear}") and s == s.strip() and "\u0085" not in s
)


def test_text_roundtrip(transcript):
    again = Transcript.from_text("call_001", transcript.to_text())
    assert again == transcript
    assert transcript.turns[3].unclear and not transcript.turns[2].unclear


@given(st.lists(st.tuples(st.sampled_from(list(Speaker)), safe_text, st.booleans()), min_size=1, max_size=30))
def test_roundtrip_property(rows):
    t = Transcript(call_id="c", turns=[Turn(id=i, speaker=s, text=x, unclear=u) for i, (s, x, u) in enumerate(rows)])
    assert Transcript.from_text("c", t.to_text()) == t
    assert Transcript.model_validate_json(t.model_dump_json()) == t


@given(st.lists(st.tuples(st.sampled_from(list(Speaker)), safe_text), min_size=1, max_size=20), st.text(max_size=20))
def test_hash_ignores_call_id_and_times_but_not_text(rows, other_id):
    a = Transcript(call_id="a", turns=[Turn(id=i, speaker=s, text=x) for i, (s, x) in enumerate(rows)])
    b = Transcript(call_id="b", turns=[Turn(id=i, speaker=s, text=x, start_ms=5, end_ms=9) for i, (s, x) in enumerate(rows)])
    assert a.content_hash == b.content_hash
    s0, x0 = rows[0]
    c = Transcript(call_id="a", turns=[Turn(id=0, speaker=s0, text=x0 + "x")] + list(a.turns[1:]))
    assert c.content_hash != a.content_hash


@pytest.mark.parametrize("ids", [[1, 2], [0, 2], [0, 0], [1, 0]])
def test_non_contiguous_ids_rejected(ids):
    with pytest.raises(ValidationError):
        Transcript(call_id="c", turns=[Turn(id=i, speaker="student", text="hi") for i in ids])


@pytest.mark.parametrize("bad", [
    dict(id=-1, speaker="student", text="x"),
    dict(id=0, speaker="robot", text="x"),
    dict(id=0, speaker="student", text=""),
    dict(id=0, speaker="student", text="   "),
    dict(id=0, speaker="student", text="x", start_ms=10, end_ms=5),
    dict(id=0, speaker="student", text="x", extra=1),
    dict(id=0, speaker="student", text="x" * 4001),
])
def test_bad_turns_rejected(bad):
    with pytest.raises(ValidationError):
        Turn(**bad)


def test_empty_and_bad_call_id_rejected():
    with pytest.raises(ValidationError):
        Transcript(call_id="c", turns=[])
    with pytest.raises(ValidationError):
        Transcript(call_id="has space", turns=[Turn(id=0, speaker="student", text="x")])


def test_immutable(transcript):
    with pytest.raises(ValidationError):
        transcript.turns[0].text = "changed"


def test_malformed_text_line():
    with pytest.raises(ValueError, match="line 2"):
        Transcript.from_text("c", "[0] student: hi\nnot a turn")


def test_content_hash_ignores_call_id(transcript):
    assert transcript.content_hash == Transcript.from_text("other", transcript.to_text()).content_hash

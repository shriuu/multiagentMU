import time

import pytest

from app.contracts import Speaker, Transcript, Turn

pytestmark = pytest.mark.latency


def test_validating_max_size_transcript_is_fast():
    """Contract validation sits on the hot path of every agent; keep it negligible."""
    data = Transcript(call_id="big", turns=[
        Turn(id=i, speaker=Speaker.STUDENT if i % 2 else Speaker.COUNSELLOR, text="fees kitni hai " * 20)
        for i in range(2000)
    ]).model_dump_json()
    t0 = time.perf_counter()
    Transcript.model_validate_json(data)
    assert time.perf_counter() - t0 < 0.25


def test_evidence_check_is_fast(transcript):
    from app.contracts import Evidence, check_evidence
    t0 = time.perf_counter()
    for _ in range(200):
        check_evidence(transcript, Evidence(turn_id=2, quote="mera budjet 15 lakh hai"))
    assert (time.perf_counter() - t0) / 200 < 0.002

"""Streaming transcription: partials, masking of finals, [unclear] marking, batch fallback, stall timeout."""
import asyncio
import time

import pytest

from app.ports.fakes import FakeClock, FakeSTT
from app.ports.interfaces import PortError, PortTimeout
from app.transcription.stream import TranscriptionError, transcribe_stream

STALL = object()  # script marker: the speech service stops responding


class FakeStreamingSTT:
    """Consumes all audio, then yields scripted segments. Can fail after N chunks, or stall forever."""

    def __init__(self, script=(), *, fail_after_chunks=None, error=None):
        self.script = list(script)
        self.fail_after_chunks = fail_after_chunks
        self.error = error or PortError("stream reset", retryable=True)
        self.seen: list[bytes] = []

    async def stream(self, chunks, *, language_hint=None):
        async for chunk in chunks:
            self.seen.append(chunk)
            if self.fail_after_chunks is not None and len(self.seen) >= self.fail_after_chunks:
                raise self.error
        for item in self.script:
            if item is STALL:
                await asyncio.Event().wait()
            yield item


class RecordingBatchSTT(FakeSTT):
    def __init__(self, segments):
        super().__init__(segments)
        self.audio: list[bytes] = []

    async def transcribe(self, audio, *, language_hint, timeout_s):
        self.audio.append(audio)
        return await super().transcribe(audio, language_hint=language_hint, timeout_s=timeout_s)


async def audio(*chunks):
    for c in chunks:
        yield c


def stream(stt, *chunks, batch=None, partials=None, idle=1.0):
    return asyncio.run(transcribe_stream(
        "call-1", audio(*chunks), stt=stt, clock=FakeClock(), batch_stt=batch,
        idle_timeout_s=idle, on_partial=(partials.append if partials is not None else None)))


def final(text, **kw):
    return {"text": text, "is_final": True, **kw}


def partial(text):
    return {"text": text, "is_final": False}


def test_partials_go_to_on_partial_and_are_not_segments():
    partials = []
    out = stream(FakeStreamingSTT([partial("hello th"), partial("hello there"), final("hello there")]),
                 b"a", partials=partials)
    assert partials == ["hello th", "hello there"]
    assert [s.text for s in out.segments] == ["hello there"]


def test_partials_are_masked_before_reaching_the_live_view():
    partials = []
    stream(FakeStreamingSTT([partial("my number is 9876543210"), final("ok")]), b"a", partials=partials)
    assert partials == ["my number is <NUMBER_1>"]


def test_final_segments_are_masked_and_tags_shared_with_partials():
    partials = []
    out = stream(FakeStreamingSTT([partial("9876543210"), final("my email is ravi@x.io"), final("call 9876543210")]),
                 b"a", partials=partials)
    assert partials == ["<NUMBER_1>"]
    assert out.masked is True
    assert [s.text for s in out.segments] == ["my email is <EMAIL_1>", "call <NUMBER_1>"]


def test_low_confidence_segment_gets_unclear_marker():
    out = stream(FakeStreamingSTT([final("fees kitni hai", confidence=0.4),
                                   final("ok sure", confidence=0.95),
                                   final("no score given")]), b"a")
    assert [s.text for s in out.segments] == ["fees kitni hai [unclear]", "ok sure", "no score given"]


def test_speaker_labels_and_times_are_kept():
    out = stream(FakeStreamingSTT([final("hi", speaker_label="Counsellor", start_ms=0, end_ms=500)]), b"a")
    (seg,) = out.segments
    assert (seg.speaker_label, seg.start_ms, seg.end_ms) == ("Counsellor", 0, 500)


def test_stream_error_falls_back_to_batch_with_all_audio():
    stt = FakeStreamingSTT([final("never used")], fail_after_chunks=1)
    batch = RecordingBatchSTT([final("from batch one"), final("from batch two")])
    out = stream(stt, b"aa", b"bb", b"cc", batch=batch)
    assert batch.audio == [b"aabbcc"]
    assert [s.text for s in out.segments] == ["from batch one", "from batch two"]


def test_stall_hits_idle_timeout_then_falls_back_to_batch_with_all_audio():
    stt = FakeStreamingSTT([partial("hel"), STALL])
    batch = RecordingBatchSTT([final("batch text")])
    started = time.monotonic()
    out = stream(stt, b"11", b"22", batch=batch, idle=0.05)
    elapsed = time.monotonic() - started
    assert batch.audio == [b"1122"]
    assert [s.text for s in out.segments] == ["batch text"]
    assert 0.04 <= elapsed < 5.0


def test_stall_without_batch_raises_transcription_error_caused_by_timeout():
    stt = FakeStreamingSTT([STALL])
    started = time.monotonic()
    with pytest.raises(TranscriptionError) as exc:
        stream(stt, b"x", idle=0.05)
    assert time.monotonic() - started < 5.0
    assert isinstance(exc.value.__cause__, PortTimeout)
    assert exc.value.retryable is True


def test_stream_error_without_batch_raises_transcription_error():
    stt = FakeStreamingSTT([final("unused")], fail_after_chunks=1,
                           error=PortError("bad frame", retryable=False))
    with pytest.raises(TranscriptionError) as exc:
        stream(stt, b"x", b"y")
    assert exc.value.retryable is False
    assert isinstance(exc.value.__cause__, PortError)


def test_no_speech_raises_transcription_error():
    with pytest.raises(TranscriptionError, match="No speech"):
        stream(FakeStreamingSTT([final("   ")]), b"x")

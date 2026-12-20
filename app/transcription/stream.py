"""Streaming transcription: audio chunks in, masked CleanerInput out.

Partials go to `on_partial` for a live view. If the stream stalls or errors, the rest of the audio is
drained and the whole recording is re-sent to a batch transcriber, so no audio is lost.
"""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Callable

from app.agents.runtime import RetryPolicy, call_with_retry
from app.checks.masking import Masker
from app.contracts.cleaner import CleanerInput, RawSegment
from app.observability import event
from app.ports.interfaces import Clock, PortError, PortTimeout, SpeechToText, StreamingSpeechToText

MIN_CONFIDENCE = 0.6
MAX_AUDIO_BYTES = 200_000_000


class TranscriptionError(PortError):
    pass


async def transcribe_stream(
    call_id: str, chunks: AsyncIterator[bytes], *, stt: StreamingSpeechToText, clock: Clock,
    batch_stt: SpeechToText | None = None, language_hint: str | None = None, idle_timeout_s: float = 10.0,
    batch_timeout_s: float = 120.0, on_partial: Callable[[str], None] | None = None,
) -> CleanerInput:
    # A queue between the caller's audio and the speech service: a stalled or cancelled speech
    # stream then never closes or half-reads the caller's iterator.
    audio = bytearray()
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for chunk in chunks:
                audio.extend(chunk)
                if len(audio) > MAX_AUDIO_BYTES:
                    raise TranscriptionError("Recording is too large.")
                queue.put_nowait(chunk)
        finally:
            queue.put_nowait(None)

    async def feed() -> AsyncIterator[bytes]:
        while (chunk := await queue.get()) is not None:
            yield chunk

    segments: list[dict[str, Any]] = []
    masker = Masker()
    pumping = asyncio.create_task(pump())
    try:
        try:
            stream = stt.stream(feed(), language_hint=language_hint).__aiter__()
            while True:
                try:
                    seg = await asyncio.wait_for(stream.__anext__(), idle_timeout_s)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    raise PortTimeout("speech stream stalled") from None
                if seg.get("is_final", True):
                    segments.append(seg)
                elif on_partial:
                    on_partial(masker.mask(seg.get("text", "")))
        except PortError as e:
            if batch_stt is None:
                raise TranscriptionError("Transcription failed. Please paste a transcript instead.",
                                         retryable=e.retryable) from e
            event("stt_fallback", call_id=call_id, error=type(e).__name__)
            await pumping  # the whole recording
            segments, _ = await call_with_retry(
                lambda: batch_stt.transcribe(bytes(audio), language_hint=language_hint, timeout_s=batch_timeout_s),
                policy=RetryPolicy(), clock=clock)
        if pumping.done():
            pumping.result()  # surface "too large" or a failing audio source
    finally:
        if not pumping.done():
            pumping.cancel()

    raw = []
    for s in segments:
        text = masker.mask(s.get("text", "")).strip()
        if not text:
            continue
        confidence = s.get("confidence")
        if confidence is not None and confidence < MIN_CONFIDENCE:
            text += " [unclear]"  # the cleaner turns this marker into Turn.unclear
        raw.append(RawSegment(speaker_label=s.get("speaker_label"), text=text,
                              start_ms=s.get("start_ms"), end_ms=s.get("end_ms")))
    if not raw:
        raise TranscriptionError("No speech found in the recording.")
    return CleanerInput(call_id=call_id, segments=raw, masked=True)

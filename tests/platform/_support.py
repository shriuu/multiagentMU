"""Shared fixtures for the platform tests: canned transcripts, a scripted LLM client, and a fake clock queue."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import AsyncIterator

from app.contracts import Transcript
from app.contracts.cleaner import CleanerInput
from app.ports.fakes import FakeClock
from app.ports.interfaces import LLMRequest, LLMResponse, PortError

T0 = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)

GREEN_CALL = (
    "[0] counsellor: Hello, thanks for calling about the MBA programme. How can I help you today?\n"
    "[1] student: I want to know the course duration and the placement process for the MBA batch.\n"
    "[2] counsellor: The programme runs two years with a summer internship in the second term.\n"
    "[3] student: Okay, thank you. Please send me the brochure on my email."
)
UNUSABLE_CALL = "[0] counsellor: Hi\n[1] student: Ok"


def transcript(call_id: str = "c1", text: str = GREEN_CALL) -> Transcript:
    return Transcript.from_text(call_id, text)


def cleaner_input(call_id: str = "c1", text: str = GREEN_CALL) -> CleanerInput:
    from app.run import to_input

    return to_input(transcript(call_id, text))


def clock() -> FakeClock:
    return FakeClock(1000.0)


class ScriptedLLM:
    """Returns a fixed LLMResponse with the given usage. Records every request it sees."""

    def __init__(self, *, text: str = "{}", input_tokens: int = 0, output_tokens: int = 0,
                 cached_input_tokens: int = 0, cost_usd: float = 0.0):
        self.text, self.kw = text, dict(input_tokens=input_tokens, output_tokens=output_tokens,
                                        cached_input_tokens=cached_input_tokens, cost_usd=cost_usd)
        self.requests: list[LLMRequest] = []

    async def complete(self, req: LLMRequest, *, timeout_s: float) -> LLMResponse:
        self.requests.append(req)
        return LLMResponse(text=self.text, model=req.model, **self.kw)

    async def stream(self, req: LLMRequest, *, timeout_s: float) -> AsyncIterator[str]:
        self.requests.append(req)
        yield self.text


class HangingLLM:
    """Never answers in time: used to prove the caller's timeout is enforced."""

    def __init__(self, hang_s: float = 30.0):
        self.hang_s, self.requests = hang_s, []

    async def complete(self, req: LLMRequest, *, timeout_s: float) -> LLMResponse:
        self.requests.append(req)
        await asyncio.sleep(self.hang_s)
        raise AssertionError("unreachable")

    async def stream(self, req: LLMRequest, *, timeout_s: float) -> AsyncIterator[str]:
        self.requests.append(req)
        await asyncio.sleep(self.hang_s)
        yield "never"




__all__ = ["T0", "GREEN_CALL", "UNUSABLE_CALL", "transcript", "cleaner_input", "clock", "ScriptedLLM",
           "HangingLLM"]

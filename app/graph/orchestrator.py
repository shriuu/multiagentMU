"""Orchestrator: ordinary code, no model decides the order of steps.

    (audio -> transcribe) -> A pipeline: clean -> extract -> (score || objections)
                             compliance starts as soon as the transcript is clean
                          -> summary -> validate/merge -> deliver
Every stage has a timeout. One agent failing never discards the others: the validator marks the gap red.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import AsyncIterator

from app.agents.compliance import ComplianceAgent
from app.agents.pipeline import CallAnalysis, PersonAPipeline
from app.agents.summary import SummaryAgent
from app.checks.validator import validate_and_merge
from app.contracts import AgentResult, Transcript
from app.contracts.cleaner import CleanerInput
from app.contracts.review import Lane, MergedReport
from app.observability import AgentRun, event, totals
from app.output.sinks import OutputSink
from app.ports.interfaces import Clock, PortError, SpeechToText, StreamingSpeechToText
from app.transcription import TranscriptionError, transcribe_stream

from .state import CallState, State


@dataclass(frozen=True)
class Timeouts:
    analyse_s: float = 30.0
    compliance_s: float = 12.0
    summary_s: float = 12.0
    deliver_s: float = 10.0


@dataclass
class Outcome:
    call_id: str
    state: State
    report: MergedReport | None = None
    reason: str | None = None
    retryable: bool = False  # worth running the job again
    history: list[tuple[str, int]] = field(default_factory=list)
    runs: list[AgentRun] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return totals(self.runs)["cost_usd"]


class Orchestrator:
    def __init__(self, *, clock: Clock, pipeline: PersonAPipeline, compliance: ComplianceAgent, summary: SummaryAgent,
                 sinks: list[OutputSink], timeouts: Timeouts = Timeouts(), stt: StreamingSpeechToText | None = None,
                 batch_stt: SpeechToText | None = None):
        self.clock, self.pipeline, self.compliance, self.summary = clock, pipeline, compliance, summary
        self.sinks, self.timeouts, self.stt, self.batch_stt = sinks, timeouts, stt, batch_stt

    async def process_audio(self, call_id: str, chunks: AsyncIterator[bytes], *, lead_id: str | None,
                            as_of: datetime, language_hint: str | None = None, on_partial=None) -> Outcome:
        if not self.stt:
            raise RuntimeError("no speech-to-text configured")
        state = CallState(call_id, self.clock)
        state.to(State.TRANSCRIBING)
        try:
            raw = await transcribe_stream(call_id, chunks, stt=self.stt, batch_stt=self.batch_stt, clock=self.clock,
                                          language_hint=language_hint, on_partial=on_partial)
        except TranscriptionError as e:
            return self._end(state, State.FAILED if e.retryable else State.REJECTED, str(e), retryable=e.retryable)
        except PortError as e:
            return self._end(state, State.FAILED, "Transcription failed.", retryable=e.retryable)
        return await self._process(state, raw, lead_id=lead_id, as_of=as_of)

    async def process(self, raw: CleanerInput, *, lead_id: str | None, as_of: datetime) -> Outcome:
        return await self._process(CallState(raw.call_id, self.clock), raw, lead_id=lead_id, as_of=as_of)

    async def _process(self, state: CallState, raw: CleanerInput, *, lead_id: str | None, as_of: datetime) -> Outcome:
        state.to(State.ANALYSING)
        side: dict[str, asyncio.Task] = {}
        transcript: list[Transcript] = []

        def fan_out(tr: Transcript) -> None:
            transcript.append(tr)
            side["compliance"] = asyncio.create_task(
                self._bounded("compliance", self.compliance.run(tr), self.timeouts.compliance_s))

        try:
            a: CallAnalysis = await asyncio.wait_for(
                self.pipeline.analyse(raw, lead_id=lead_id, as_of=as_of, on_transcript=fan_out), self.timeouts.analyse_s)
        except asyncio.TimeoutError:
            await self._cancel(side)
            return self._end(state, State.FAILED, "Analysis timed out.", retryable=True)
        except BaseException:
            await self._cancel(side)
            raise

        results: dict[str, AgentResult | None] = {
            "cleaner": a.cleaner, "extractor": a.extractor, "scorer": a.scorer, "objections": a.objections}
        if not transcript:
            unusable = a.cleaner is not None and (a.cleaner.output is not None or
                                                  a.cleaner.error.code.value == "input_rejected")
            return self._end(state, State.REJECTED if unusable else State.FAILED, a.stop_reason,
                             retryable=not unusable, runs=self._runs(results))
        tr = transcript[0]
        results["compliance"] = await side["compliance"]

        state.to(State.SUMMARISING)

        def out(name: str):
            r = results.get(name)
            return r.output if r else None

        results["summary"] = await self._bounded(
            "summary", self.summary.run(tr, extracted=out("extractor"), scoring=out("scorer"),
                                        objections=out("objections"), compliance=out("compliance")),
            self.timeouts.summary_s)

        state.to(State.VALIDATING)
        report = validate_and_merge(tr, results, lead_id=lead_id)
        runs = self._runs(results)

        state.to(State.DELIVERING)
        for sink in self.sinks:  # sinks are idempotent, so a retried job is safe
            try:
                await asyncio.wait_for(sink.deliver(report, tr, runs), self.timeouts.deliver_s)
            except (PortError, asyncio.TimeoutError, OSError) as e:
                retryable = getattr(e, "retryable", True)
                return self._end(state, State.FAILED, f"Delivery to {sink.name} failed.", retryable=retryable,
                                 report=report, runs=runs)
        final = State.COMPLETED if report.lane is Lane.GREEN else State.REVIEW
        return self._end(state, final, None, report=report, runs=runs)

    async def _bounded(self, name: str, coro, timeout_s: float) -> AgentResult | None:
        """A crashed or slow agent becomes a missing result (red in the validator), never a lost call."""
        try:
            return await asyncio.wait_for(coro, timeout_s)
        except Exception as e:
            event("agent_failed", agent=name, error=type(e).__name__)
            return None

    @staticmethod
    async def _cancel(tasks: dict[str, asyncio.Task]) -> None:
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)

    @staticmethod
    def _runs(results: dict[str, AgentResult | None]) -> list[AgentRun]:
        return [AgentRun.of(r) for r in results.values() if r is not None]

    def _end(self, state: CallState, final: State, reason: str | None, *, retryable: bool = False,
             report: MergedReport | None = None, runs: list[AgentRun] | None = None) -> Outcome:
        state.to(final)
        runs = runs or []
        event("call_done", call_id=state.call_id, state=final.value, lane=report.lane.value if report else None,
              **totals(runs))
        return Outcome(state.call_id, final, report, reason, retryable, state.history, runs)

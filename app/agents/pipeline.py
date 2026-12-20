"""Person A's slice of the pipeline: clean -> extract -> (score || objections) -> remember.

Person B owns the real orchestrator (queue, compliance, summary, merge). This composite exists so the A-side
agents can be run, evaluated and load-tested together, and shows the intended concurrency and failure rules:
  * memory read runs concurrently with cleaning and never blocks the call (best effort);
  * extractor needs the cleaned transcript; scorer and objections both need only the transcript and the
    extractor's facts, so they run in parallel;
  * an unusable or failed cleaning stops the line with a reason a counsellor can act on;
  * one agent failing never discards the others' results; unexpected exceptions are contained;
  * memory is written last, only from verified results, and its failure is reported, not raised.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from app.agents.cleaner import CleanerAgent
from app.agents.extractor import ExtractorAgent
from app.agents.objections import ObjectionAgent
from app.agents.scorer import ScorerAgent
from app.contracts import AgentResult, Status
from app.contracts.cleaner import CleanerInput
from app.contracts.transcript import Transcript
from app.memory.models import LeadContext
from app.memory.service import MemoryService, RememberReport
from app.memory.working import WorkingMemory

MEMORY_WRITE_TIMEOUT_S = 3.0


@dataclass
class CallAnalysis:
    call_id: str
    lead_id: str | None
    status: str = "ok"  # ok | degraded | failed
    stop_reason: str | None = None
    cleaner: AgentResult | None = None
    extractor: AgentResult | None = None
    scorer: AgentResult | None = None
    objections: AgentResult | None = None
    context: LeadContext | None = None
    memory: RememberReport | None = None
    working: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def needs_human(self) -> bool:
        return bool(self.objections and self.objections.output and self.objections.output.needs_human)


class PersonAPipeline:
    def __init__(self, *, cleaner: CleanerAgent, extractor: ExtractorAgent, scorer: ScorerAgent, objections: ObjectionAgent,
                 memory: MemoryService | None = None):
        self.cleaner, self.extractor, self.scorer, self.objections, self.memory = cleaner, extractor, scorer, objections, memory

    async def analyse(self, raw: CleanerInput, *, lead_id: str | None, as_of: datetime,
                      on_transcript: Callable[[Transcript], None] | None = None) -> CallAnalysis:
        """`on_transcript` fires once a usable transcript exists, so callers can fan out their own agents."""
        out = CallAnalysis(call_id=raw.call_id, lead_id=lead_id)
        wm = WorkingMemory(raw.call_id)
        ctx_task = None
        if self.memory and lead_id:
            ctx_task = asyncio.create_task(self.memory.load_context(lead_id, as_of=as_of, current_call_id=raw.call_id))

        out.cleaner = await self._safe("cleaner", self.cleaner.run(raw, wm), out)
        if out.cleaner is None or out.cleaner.status is Status.FAILED or out.cleaner.output is None:
            return await self._stop(out, ctx_task, wm, out.cleaner.error.message if out.cleaner and out.cleaner.error else "Cleaning failed.")
        if not out.cleaner.output.usable:
            return await self._stop(out, ctx_task, wm, out.cleaner.output.unusable_reason or "Transcript not usable.", failed=False)
        tr = out.cleaner.output.transcript
        if on_transcript:
            on_transcript(tr)

        out.extractor = await self._safe("extractor", self.extractor.run(tr, wm), out)
        facts = out.extractor.output if out.extractor and out.extractor.output else None
        out.context = await ctx_task if ctx_task else None
        prior = out.context.prior_categories if out.context else []

        out.scorer, out.objections = await asyncio.gather(
            self._safe("scorer", self.scorer.run(tr, as_of=as_of, lead_id=lead_id, extracted=facts, memory=wm), out),
            self._safe("objections", self.objections.run(tr, extracted=facts, prior_categories=prior, memory=wm), out))

        if self.memory and lead_id:
            try:
                out.memory = await asyncio.wait_for(
                    self.memory.remember_call(lead_id, tr, at=as_of, extracted=out.extractor, scoring=out.scorer, objections=out.objections),
                    MEMORY_WRITE_TIMEOUT_S)
            except Exception as e:  # memory is best effort: report, never raise
                out.errors.append(f"memory write failed: {type(e).__name__}")
        out.working = wm.snapshot()
        results = [out.cleaner, out.extractor, out.scorer, out.objections]
        if any(r is None or r.status is Status.FAILED for r in results[1:]):
            out.status = "degraded"
        elif any(r.status is Status.DEGRADED for r in results) or (out.context and out.context.degraded) or (out.memory and not out.memory.stored):
            out.status = "degraded"
        return out

    async def _safe(self, name: str, coro, out: CallAnalysis):
        try:
            return await coro
        except Exception as e:  # an agent bug must not discard the other agents' work
            out.errors.append(f"{name} crashed: {type(e).__name__}: {e}")
            return None

    async def _stop(self, out: CallAnalysis, ctx_task, wm: WorkingMemory, reason: str, failed: bool = True) -> CallAnalysis:
        if ctx_task:
            ctx_task.cancel()
        out.status, out.stop_reason, out.working = "failed", reason, wm.snapshot()
        return out

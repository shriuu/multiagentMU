"""Run the whole system on transcript files, offline (rules only) by default.

    python -m app.run CALL.txt [CALL2.txt ...] [--db out.db] [--html dashboard.html]
    python -m app.run --golden dev          # run the golden calls end to end

Transcript files use the line format `[0] counsellor: ...` and must already be PII-masked.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.agents.cleaner import CleanerAgent
from app.agents.compliance import ComplianceAgent
from app.agents.extractor import ExtractorAgent
from app.agents.objections import ObjectionAgent
from app.agents.pipeline import PersonAPipeline
from app.agents.scorer import ScorerAgent
from app.agents.summary import SummaryAgent
from app.contracts import Transcript
from app.contracts.cleaner import CleanerInput, RawSegment
from app.graph.orchestrator import Orchestrator, Outcome
from app.graph.queue import SqliteQueue
from app.graph.worker import Worker, submit
from app.output.dashboard import render
from app.output.sinks import DashboardStore, OutputSink
from app.ports.fakes import FakeAnalytics, SystemClock


def to_input(tr: Transcript) -> CleanerInput:
    return CleanerInput(call_id=tr.call_id, masked=tr.masked, segments=[
        RawSegment(speaker_label=t.speaker.value, text=t.text + (" [unclear]" if t.unclear else "")) for t in tr.turns])


def build(sinks: list[OutputSink], *, llm=None, analytics=None, clock=None) -> Orchestrator:
    """The one place the system is wired. Pass a `FallbackLLM` as `llm` to use real models."""
    clock = clock or SystemClock()
    pipeline = PersonAPipeline(
        cleaner=CleanerAgent(clock=clock, llm=llm), extractor=ExtractorAgent(clock=clock, llm=llm),
        scorer=ScorerAgent(clock=clock, llm=llm, analytics=analytics), objections=ObjectionAgent(clock=clock, llm=llm))
    return Orchestrator(clock=clock, pipeline=pipeline, compliance=ComplianceAgent(clock=clock, llm=llm),
                        summary=SummaryAgent(clock=clock, llm=llm), sinks=sinks)


async def run_calls(calls: list[tuple[CleanerInput, str | None]], *, store: DashboardStore, as_of: datetime,
                    analytics=None) -> tuple[list[Outcome], SqliteQueue]:
    queue = SqliteQueue()
    for raw, lead_id in calls:
        await submit(queue, raw, lead_id=lead_id, as_of=as_of)
    worker = Worker(queue, build([store], analytics=analytics))
    return await worker.drain(), queue


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.run")
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--golden", choices=["dev", "heldout", "all"])
    ap.add_argument("--db", default=":memory:")
    ap.add_argument("--html", type=Path)
    ap.add_argument("--verbose", action="store_true", help="print structured logs")
    a = ap.parse_args(argv)
    if not a.files and not a.golden:
        ap.error("give transcript files or --golden")
    if a.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    calls, events, as_of = [], [], datetime.now(timezone.utc)
    if a.golden:
        from app.evals.golden import AS_OF, load

        as_of = AS_OF
        for g in load(a.golden):
            calls.append((to_input(g.transcript), g.id))
            events += g.events
    for f in a.files:
        calls.append((to_input(Transcript.from_text(f.stem, f.read_text(encoding="utf-8"))), None))

    store = DashboardStore(a.db)
    outcomes, queue = asyncio.run(run_calls(calls, store=store, as_of=as_of, analytics=FakeAnalytics(events)))
    for o in sorted(outcomes, key=lambda o: o.call_id):
        action = o.report.next_action.action.value if o.report and o.report.next_action else "-"
        print(f"{o.call_id:40} {o.state.value:9} {o.report.lane.value if o.report else '-':6} {action}"
              + (f"  ({o.reason})" if o.reason else ""))
    print("states:", dict(Counter(o.state.value for o in outcomes)), "queue:", queue.counts())
    if a.html:
        a.html.write_text(render(store), encoding="utf-8")
        print("dashboard:", a.html)
    return 1 if queue.dead() else 0


if __name__ == "__main__":
    sys.exit(main())

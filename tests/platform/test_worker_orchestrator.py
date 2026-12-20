"""app/graph/worker.py and orchestrator.py: end-to-end call flow, retry/ack decisions, and failure isolation."""
import asyncio

import pytest

from app.contracts.review import Lane
from app.graph.orchestrator import Orchestrator, Timeouts
from app.graph.queue import SqliteQueue
from app.graph.state import State
from app.graph.worker import TOPIC, Worker, submit
from app.ports.fakes import FakeAnalytics, FakeClock
from app.ports.interfaces import PortError
from app.run import build
from tests.platform._support import GREEN_CALL, T0, UNUSABLE_CALL, cleaner_input
from tests.platform._support import clock as make_clock


class RecordingSink:
    name = "record"

    def __init__(self):
        self.delivered: list[str] = []

    async def deliver(self, report, transcript, runs):
        self.delivered.append(report.call_id)


class FailingSink:
    """Raises `error` for the first `fail_times` deliveries, then accepts."""

    name = "flaky"

    def __init__(self, error: BaseException, fail_times: int = 10**9):
        self.error, self.fail_times, self.calls, self.accepted = error, fail_times, 0, []

    async def deliver(self, report, transcript, runs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        self.accepted.append(report.call_id)


class CrashingCompliance:
    async def run(self, tr, *, memory=None):
        raise RuntimeError("rule table corrupted")


class SlowPipeline:
    def __init__(self, real, delay_s: float):
        self.real, self.delay_s = real, delay_s

    async def analyse(self, raw, **kw):
        await asyncio.sleep(self.delay_s)
        return await self.real.analyse(raw, **kw)


def orchestrator(sinks, clock) -> Orchestrator:
    return build(sinks, clock=clock, analytics=FakeAnalytics())


def custom(sinks, clock, *, compliance=None, pipeline=None, timeouts=None) -> Orchestrator:
    """The real wiring from app.run.build, with one piece swapped out."""
    base = build([], clock=clock, analytics=FakeAnalytics())
    return Orchestrator(clock=clock, pipeline=pipeline or base.pipeline, compliance=compliance or base.compliance,
                        summary=base.summary, sinks=sinks, timeouts=timeouts or Timeouts())


def run(coro):
    return asyncio.run(coro)


def worker_for(orch: Orchestrator, clock: FakeClock, *, job_timeout_s: float = 5.0,
               lease_s: float = 10.0) -> tuple[Worker, SqliteQueue]:
    queue = SqliteQueue(":memory:", now=clock.monotonic, backoff_s=5.0, max_attempts=3)
    return Worker(queue, orch, job_timeout_s=job_timeout_s, lease_s=lease_s), queue


def enqueue(queue: SqliteQueue, raw) -> bool:
    return run(submit(queue, raw, lead_id=None, as_of=T0))


# --- green call ----------------------------------------------------------------------------------

def test_green_call_completes_delivers_and_acks():
    clock = make_clock()
    sink = RecordingSink()
    worker, queue = worker_for(orchestrator([sink], clock), clock)
    assert enqueue(queue, cleaner_input("green-1", GREEN_CALL)) is True

    outcomes = run(worker.drain())

    assert len(outcomes) == 1
    out = outcomes[0]
    assert out.state is State.COMPLETED
    assert out.report.lane is Lane.GREEN and out.report.actions_blocked is False
    assert sink.delivered == ["green-1"]
    assert queue.counts() == {"done": 1}
    assert out.history[-1][0] == "completed"


def test_resubmitting_the_same_call_is_not_queued_twice():
    clock = make_clock()
    worker, queue = worker_for(orchestrator([RecordingSink()], clock), clock)
    assert enqueue(queue, cleaner_input("dup", GREEN_CALL)) is True
    assert enqueue(queue, cleaner_input("dup", GREEN_CALL)) is False
    assert len(run(worker.drain())) == 1


def test_green_call_through_process_has_no_model_cost_without_an_llm():
    clock = make_clock()
    out = run(orchestrator([RecordingSink()], clock).process(cleaner_input("g2"), lead_id=None, as_of=T0))
    assert out.state is State.COMPLETED and out.retryable is False
    assert out.cost_usd == 0.0


# --- unusable input ------------------------------------------------------------------------------

def test_unusable_transcript_is_rejected_and_acked_not_retried():
    clock = make_clock()
    sink = RecordingSink()
    worker, queue = worker_for(orchestrator([sink], clock), clock)
    enqueue(queue, cleaner_input("short-1", UNUSABLE_CALL))

    (out,) = run(worker.drain())

    assert out.state is State.REJECTED and out.retryable is False
    assert "too short" in out.reason
    assert out.report is None
    assert sink.delivered == []
    assert queue.counts() == {"done": 1}  # acked: retrying the same words will not help


# --- delivery failures ---------------------------------------------------------------------------

def test_failing_sink_marks_call_failed_and_retries_with_backoff():
    clock = make_clock()
    sink = FailingSink(PortError("dashboard down", retryable=True), fail_times=1)
    worker, queue = worker_for(orchestrator([sink], clock), clock)
    enqueue(queue, cleaner_input("d1", GREEN_CALL))

    (first,) = run(worker.drain())
    assert first.state is State.FAILED and first.retryable is True
    assert first.reason == "Delivery to flaky failed."
    assert queue.counts() == {"queued": 1}
    assert run(worker.drain()) == []              # still inside backoff

    clock.now += 5.0                              # the dependency has recovered by now
    (second,) = run(worker.drain())
    assert second.state is State.COMPLETED
    assert sink.accepted == ["d1"]                # delivered exactly once, on the retry
    assert queue.counts() == {"done": 1}


def test_non_retryable_sink_error_dead_letters_after_one_attempt():
    clock = make_clock()
    sink = FailingSink(PortError("CRM rejected payload", retryable=False))
    worker, queue = worker_for(orchestrator([sink], clock), clock)
    enqueue(queue, cleaner_input("d2", GREEN_CALL))

    (out,) = run(worker.drain())
    assert out.state is State.FAILED and out.retryable is False
    assert queue.counts() == {"dead": 1}
    assert sink.calls == 1


def test_unexpected_sink_exception_is_retried_not_allowed_to_kill_the_worker():
    clock = make_clock()
    sink = FailingSink(ValueError("sink bug"))
    worker, queue = worker_for(orchestrator([sink], clock), clock)
    enqueue(queue, cleaner_input("d3", GREEN_CALL))
    # The orchestrator only catches PortError/timeout/OSError at delivery; a ValueError escapes to the worker.
    assert run(worker.drain()) == []
    assert queue.counts() == {"queued": 1}
    assert "crashed: ValueError" in queue.db.execute("SELECT last_error FROM jobs").fetchone()[0]


# --- one agent failing -----------------------------------------------------------------------------

def test_crashing_compliance_agent_turns_the_call_red_but_still_delivers():
    clock = make_clock()
    sink = RecordingSink()
    orch = custom([sink], clock, compliance=CrashingCompliance())

    out = run(orch.process(cleaner_input("c-red"), lead_id=None, as_of=T0))

    assert out.state is State.REVIEW          # delivered, waiting for a person
    assert out.report.lane is Lane.RED
    assert out.report.actions_blocked is True
    assert out.report.agent_status["compliance"] == "failed"
    assert any("compliance produced no output" in r for r in out.report.reasons)
    assert out.report.next_action.action.value == "counsellor_review"
    assert sink.delivered == ["c-red"]


def test_crashing_compliance_through_the_worker_is_acked_as_a_final_answer():
    clock = make_clock()
    worker, queue = worker_for(custom([RecordingSink()], clock, compliance=CrashingCompliance()), clock)
    enqueue(queue, cleaner_input("c-red-2", GREEN_CALL))
    (out,) = run(worker.drain())
    assert out.state is State.REVIEW
    assert queue.counts() == {"done": 1}


# --- timeouts --------------------------------------------------------------------------------------

def test_analysis_timeout_is_a_retryable_failure():
    clock = make_clock()
    base = build([], clock=clock, analytics=FakeAnalytics())
    orch = custom([RecordingSink()], clock, pipeline=SlowPipeline(base.pipeline, delay_s=5.0),
                  timeouts=Timeouts(analyse_s=0.05))

    out = run(orch.process(cleaner_input("slow-1"), lead_id=None, as_of=T0))

    assert out.state is State.FAILED
    assert out.reason == "Analysis timed out."
    assert out.retryable is True
    assert out.runs == []


def test_analysis_timeout_is_retried_by_the_worker():
    clock = make_clock()
    base = build([], clock=clock, analytics=FakeAnalytics())
    orch = custom([RecordingSink()], clock, pipeline=SlowPipeline(base.pipeline, 5.0),
                  timeouts=Timeouts(analyse_s=0.05))
    worker, queue = worker_for(orch, clock)
    enqueue(queue, cleaner_input("slow-2"))
    run(worker.drain())
    assert queue.counts() == {"queued": 1}


def test_worker_job_timeout_fails_the_job_as_retryable():
    clock = make_clock()
    base = build([], clock=clock, analytics=FakeAnalytics())
    orch = custom([RecordingSink()], clock, pipeline=SlowPipeline(base.pipeline, 5.0))
    worker, queue = worker_for(orch, clock, job_timeout_s=0.05)
    enqueue(queue, cleaner_input("slow-3"))
    assert run(worker.drain()) == []
    assert queue.counts() == {"queued": 1}
    assert queue.db.execute("SELECT last_error FROM jobs").fetchone()[0] == "job timed out"


def test_worker_refuses_a_lease_shorter_than_its_job_timeout():
    clock = make_clock()
    queue = SqliteQueue(":memory:", now=clock.monotonic)
    with pytest.raises(ValueError, match="lease"):
        Worker(queue, orchestrator([RecordingSink()], clock), job_timeout_s=90.0, lease_s=60.0)


# --- malformed jobs ----------------------------------------------------------------------------------

def test_malformed_payload_is_dead_lettered_without_running_the_pipeline():
    clock = make_clock()
    sink = RecordingSink()
    worker, queue = worker_for(orchestrator([sink], clock), clock)
    run(queue.publish(TOPIC, {"input": {"call_id": "x"}}, dedupe_key="bad"))

    assert run(worker.drain()) == []
    assert queue.counts() == {"dead": 1}
    assert sink.delivered == []

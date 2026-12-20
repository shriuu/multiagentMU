"""Queue worker: claims call jobs, runs the orchestrator, and acks, retries or dead-letters them."""
from __future__ import annotations

import asyncio
from datetime import datetime

from app.contracts.cleaner import CleanerInput
from app.observability import event

from .orchestrator import Orchestrator, Outcome
from .queue import Job, SqliteQueue
from .state import State

TOPIC = "calls"


async def submit(queue: SqliteQueue, raw: CleanerInput, *, lead_id: str | None, as_of: datetime) -> bool:
    """False when this exact call (same id and words) is already queued."""
    from app.agents.cleaner.agent import input_hash

    payload = {"input": raw.model_dump(mode="json"), "lead_id": lead_id, "as_of": as_of.isoformat()}
    return await queue.publish(TOPIC, payload, dedupe_key=f"{raw.call_id}:{input_hash(raw)}")


class Worker:
    def __init__(self, queue: SqliteQueue, orchestrator: Orchestrator, *, concurrency: int = 4,
                 job_timeout_s: float = 90.0, lease_s: float = 120.0):
        if job_timeout_s >= lease_s:
            raise ValueError("lease must outlive the job timeout, or two workers could run one job")
        self.queue, self.orchestrator = queue, orchestrator
        self.concurrency, self.job_timeout_s, self.lease_s = concurrency, job_timeout_s, lease_s

    async def run_job(self, job: Job) -> Outcome | None:
        try:
            raw = CleanerInput.model_validate(job.payload["input"])
            as_of = datetime.fromisoformat(job.payload["as_of"])
            lead_id = job.payload.get("lead_id")
        except (KeyError, ValueError, TypeError) as e:
            self.queue.fail(job, f"bad payload: {type(e).__name__}", retryable=False)
            return None
        try:
            out = await asyncio.wait_for(self.orchestrator.process(raw, lead_id=lead_id, as_of=as_of), self.job_timeout_s)
        except asyncio.TimeoutError:
            self.queue.fail(job, "job timed out", retryable=True)
            return None
        except Exception as e:  # a bug must not kill the worker; the job is retried then dead-lettered
            event("job_crashed", job=job.id, error=type(e).__name__)
            self.queue.fail(job, f"crashed: {type(e).__name__}", retryable=True)
            return None
        if out.state is State.FAILED:
            self.queue.fail(job, out.reason or "failed", retryable=out.retryable)
        else:  # completed, review and rejected are all final answers
            self.queue.ack(job)
        return out

    async def drain(self) -> list[Outcome]:
        """Process everything currently claimable (jobs waiting on backoff are left for later)."""
        done: list[Outcome] = []

        async def loop() -> None:
            while job := self.queue.claim(TOPIC, lease_s=self.lease_s):
                out = await self.run_job(job)
                if out:
                    done.append(out)

        await asyncio.gather(*(loop() for _ in range(self.concurrency)))
        return done

    async def run_forever(self, *, poll_s: float = 1.0, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        while not stop.is_set():
            await self.drain()
            try:
                await asyncio.wait_for(stop.wait(), poll_s)
            except asyncio.TimeoutError:
                pass

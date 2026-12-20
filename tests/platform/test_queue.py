"""app/graph/queue.py: dedupe, leases, stale tokens, backoff, dead-lettering and requeue, with an injected clock."""
import asyncio

from app.graph.queue import Job, SqliteQueue
from app.ports.fakes import FakeClock

TOPIC = "calls"


def make(clock: FakeClock, **kw) -> SqliteQueue:
    return SqliteQueue(":memory:", now=clock.monotonic, **kw)


def publish(q: SqliteQueue, key: str = "k1", topic: str = TOPIC, payload=None) -> bool:
    return asyncio.run(q.publish(topic, payload or {"n": key}, dedupe_key=key))


def test_publish_is_idempotent_on_dedupe_key():
    q = make(FakeClock())
    assert publish(q, "same") is True
    assert publish(q, "same") is False
    assert publish(q, "other") is True
    assert q.counts() == {"queued": 2}


def test_claim_returns_payload_and_hides_the_job_while_leased():
    clock = FakeClock(100.0)
    q = make(clock)
    publish(q, "a", payload={"call": "A"})
    job = q.claim(TOPIC, lease_s=60)
    assert isinstance(job, Job)
    assert job.payload == {"call": "A"} and job.attempts == 1 and job.topic == TOPIC
    assert q.claim(TOPIC) is None  # leased to someone else


def test_claim_only_returns_jobs_of_the_requested_topic():
    q = make(FakeClock())
    publish(q, "a", topic="other")
    assert q.claim(TOPIC) is None
    assert q.claim("other") is not None


def test_ack_completes_the_job():
    q = make(FakeClock())
    publish(q, "a")
    job = q.claim(TOPIC)
    assert q.ack(job) is True
    assert q.counts() == {"done": 1}
    assert q.claim(TOPIC) is None


def test_ack_with_a_wrong_token_is_rejected():
    q = make(FakeClock())
    publish(q, "a")
    job = q.claim(TOPIC)
    forged = Job(job.id, job.topic, job.payload, job.attempts, token="not-the-token")
    assert q.ack(forged) is False
    assert q.counts() == {"running": 1}


def test_stale_worker_cannot_ack_after_its_lease_expired_and_was_reclaimed():
    clock = FakeClock(100.0)
    q = make(clock)
    publish(q, "a")
    old = q.claim(TOPIC, lease_s=60)
    clock.now += 61                                  # old worker crashed or hung
    new = q.claim(TOPIC, lease_s=60)
    assert new is not None and new.attempts == 2 and new.token != old.token
    assert q.ack(old) is False                       # stale token rejected
    assert q.fail(old, "late", retryable=True) is None
    assert q.ack(new) is True
    assert q.counts() == {"done": 1}


def test_heartbeat_extends_the_lease():
    clock = FakeClock(100.0)
    q = make(clock)
    publish(q, "a")
    job = q.claim(TOPIC, lease_s=60)
    clock.now += 50
    assert q.heartbeat(job, lease_s=60) is True      # lease now runs to 210
    clock.now += 50                                  # t=200: original lease would have expired at 160
    assert q.claim(TOPIC) is None


def test_retryable_failure_backs_off_exponentially():
    clock = FakeClock(100.0)
    q = make(clock, max_attempts=5, backoff_s=5.0)
    publish(q, "a")

    job = q.claim(TOPIC)
    assert q.fail(job, "boom", retryable=True) == "queued"   # attempt 1: wait 5s
    clock.now += 4.9
    assert q.claim(TOPIC) is None
    clock.now += 0.1
    job = q.claim(TOPIC)                                     # attempt 2
    assert job.attempts == 2
    assert q.fail(job, "boom", retryable=True) == "queued"   # attempt 2: wait 10s
    clock.now += 9.9
    assert q.claim(TOPIC) is None
    clock.now += 0.1
    job = q.claim(TOPIC)
    assert job.attempts == 3


def test_dead_after_max_attempts():
    clock = FakeClock(100.0)
    q = make(clock, max_attempts=3, backoff_s=1.0)
    publish(q, "a")
    statuses = []
    for _ in range(3):
        job = q.claim(TOPIC)
        statuses.append(q.fail(job, f"try {job.attempts}", retryable=True))
        clock.now += 100                              # always past any backoff
    assert statuses == ["queued", "queued", "dead"]
    assert q.claim(TOPIC) is None
    assert q.counts() == {"dead": 1}
    assert q.dead() == [(1, "try 3")]


def test_non_retryable_failure_is_dead_immediately():
    q = make(FakeClock(), max_attempts=5)
    publish(q, "a")
    job = q.claim(TOPIC)
    assert q.fail(job, "bad payload", retryable=False) == "dead"
    assert q.counts() == {"dead": 1}


def test_error_text_is_truncated_to_500_chars():
    q = make(FakeClock())
    publish(q, "a")
    job = q.claim(TOPIC)
    q.fail(job, "x" * 2000, retryable=False)
    ((_, err),) = q.dead()
    assert len(err) == 500


def test_requeue_dead_gives_the_job_a_fresh_budget():
    clock = FakeClock(100.0)
    q = make(clock, max_attempts=1)
    publish(q, "a")
    job = q.claim(TOPIC)
    q.fail(job, "boom", retryable=True)              # max_attempts=1: straight to dead
    (job_id, _), = q.dead()
    assert q.requeue_dead(job_id) is True
    again = q.claim(TOPIC)
    assert again is not None and again.attempts == 1


def test_requeue_dead_ignores_jobs_that_are_not_dead():
    q = make(FakeClock())
    publish(q, "a")
    assert q.requeue_dead(1) is False                # still queued
    job = q.claim(TOPIC)
    q.ack(job)
    assert q.requeue_dead(1) is False                # done, not dead


def test_lease_expiry_on_last_attempt_dead_letters_instead_of_looping():
    clock = FakeClock(100.0)
    q = make(clock, max_attempts=2)
    publish(q, "a")
    q.claim(TOPIC, lease_s=60)                       # attempt 1: worker hangs forever
    clock.now += 61
    q.claim(TOPIC, lease_s=60)                       # attempt 2: also hangs
    clock.now += 61
    assert q.claim(TOPIC) is None                    # not claimable a third time
    assert q.counts() == {"dead": 1}
    assert q.dead()[0][1] == "lease expired"

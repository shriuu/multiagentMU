"""Durable job queue on SQLite (stdlib). Same semantics a Postgres SKIP LOCKED adapter would have:

  * publish is idempotent on dedupe_key;
  * claim takes a lease; a crashed worker's job becomes claimable again when the lease expires;
  * ack/fail require the lease token, so a stale worker cannot overwrite a newer attempt;
  * retryable failures back off exponentially; after max_attempts the job is 'dead' for a person.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY, topic TEXT NOT NULL, dedupe_key TEXT NOT NULL UNIQUE, payload TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, available_at REAL NOT NULL,
  lease_token TEXT, lease_until REAL, last_error TEXT)
"""


@dataclass(frozen=True)
class Job:
    id: int
    topic: str
    payload: dict[str, Any]
    attempts: int
    token: str


class SqliteQueue:
    def __init__(self, path: str = ":memory:", *, max_attempts: int = 3, backoff_s: float = 5.0,
                 now: Callable[[], float] = time.time):
        self.max_attempts, self.backoff_s, self.now = max_attempts, backoff_s, now
        self.db = sqlite3.connect(path, isolation_level=None, timeout=10.0)
        self.db.execute(_SCHEMA)

    async def publish(self, topic: str, payload: dict[str, Any], *, dedupe_key: str) -> bool:
        cur = self.db.execute("INSERT OR IGNORE INTO jobs(topic, dedupe_key, payload, available_at) VALUES (?,?,?,?)",
                              (topic, dedupe_key, json.dumps(payload, ensure_ascii=False), self.now()))
        return cur.rowcount == 1

    def claim(self, topic: str, *, lease_s: float = 60.0) -> Job | None:
        now, token = self.now(), uuid.uuid4().hex
        self.db.execute("BEGIN IMMEDIATE")  # one claimer at a time, across processes
        try:
            # A job whose lease ran out on its last attempt (worker crashed or hung) is dead, not looped.
            self.db.execute("UPDATE jobs SET status='dead', last_error='lease expired' WHERE status='running' "
                            "AND lease_until<=? AND attempts>=?", (now, self.max_attempts))
            row = self.db.execute(
                "SELECT id, payload, attempts FROM jobs WHERE topic=? AND ((status='queued' AND available_at<=?) "
                "OR (status='running' AND lease_until<=?)) ORDER BY available_at, id LIMIT 1", (topic, now, now)).fetchone()
            if row:
                self.db.execute("UPDATE jobs SET status='running', attempts=attempts+1, lease_token=?, lease_until=? "
                                "WHERE id=?", (token, now + lease_s, row[0]))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return Job(row[0], topic, json.loads(row[1]), row[2] + 1, token) if row else None

    def heartbeat(self, job: Job, *, lease_s: float = 60.0) -> bool:
        return self._update(job, "lease_until=?", (self.now() + lease_s,))

    def ack(self, job: Job) -> bool:
        return self._update(job, "status='done', lease_token=NULL", ())

    def fail(self, job: Job, error: str, *, retryable: bool) -> str | None:
        """Returns the new status ('queued' or 'dead'), or None if the lease was lost."""
        status = "queued" if retryable and job.attempts < self.max_attempts else "dead"
        delay = self.backoff_s * 2 ** (job.attempts - 1)
        ok = self._update(job, "status=?, available_at=?, last_error=?, lease_token=NULL",
                          (status, self.now() + delay, error[:500]))
        return status if ok else None

    def requeue_dead(self, job_id: int) -> bool:
        cur = self.db.execute("UPDATE jobs SET status='queued', attempts=0, available_at=? WHERE id=? AND status='dead'",
                              (self.now(), job_id))
        return cur.rowcount == 1

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())

    def dead(self) -> list[tuple[int, str]]:
        return self.db.execute("SELECT id, last_error FROM jobs WHERE status='dead' ORDER BY id").fetchall()

    def _update(self, job: Job, sets: str, args: tuple) -> bool:
        cur = self.db.execute(f"UPDATE jobs SET {sets} WHERE id=? AND lease_token=? AND status='running'",
                              (*args, job.id, job.token))
        return cur.rowcount == 1

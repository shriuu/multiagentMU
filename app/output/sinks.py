"""Where results go. Every sink is idempotent on call_id, so a retried job never duplicates a record."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import urllib.error
import urllib.request
from typing import Protocol

from app.contracts import Transcript
from app.contracts.review import Lane, MergedReport
from app.observability import AgentRun, totals
from app.ports.interfaces import PortError


class OutputSink(Protocol):
    name: str

    async def deliver(self, report: MergedReport, transcript: Transcript, runs: list[AgentRun]) -> None: ...


class DashboardStore:
    """SQLite store the dashboard reads: one row per call, plus one per agent run for cost and latency."""

    name = "dashboard"

    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, timeout=10.0)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS reports (call_id TEXT PRIMARY KEY, lane TEXT, report TEXT, cost_usd REAL,"
            " created TEXT DEFAULT CURRENT_TIMESTAMP);"
            "CREATE TABLE IF NOT EXISTS runs (call_id TEXT, agent TEXT, run TEXT, PRIMARY KEY (call_id, agent));")

    async def deliver(self, report: MergedReport, transcript: Transcript, runs: list[AgentRun]) -> None:
        try:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO reports(call_id, lane, report, cost_usd) VALUES (?,?,?,?)",
                                (report.call_id, report.lane.value, report.model_dump_json(), totals(runs)["cost_usd"]))
                self.db.executemany("INSERT OR REPLACE INTO runs VALUES (?,?,?)",
                                    [(report.call_id, r.agent, json.dumps(r.asdict())) for r in runs])
        except sqlite3.OperationalError as e:
            raise PortError(f"dashboard store: {e}", retryable=True) from None

    def reports(self) -> list[tuple[MergedReport, float]]:
        rows = self.db.execute("SELECT report, cost_usd FROM reports ORDER BY "
                               "CASE lane WHEN 'red' THEN 0 WHEN 'amber' THEN 1 ELSE 2 END, call_id").fetchall()
        return [(MergedReport.model_validate_json(r), c) for r, c in rows]

    def agent_stats(self) -> dict[str, dict]:
        stats: dict[str, dict] = {}
        for agent, blob in self.db.execute("SELECT agent, run FROM runs"):
            r = json.loads(blob)
            s = stats.setdefault(agent, {"runs": 0, "degraded": 0, "failed": 0, "latency_ms": 0, "cost_usd": 0.0})
            s["runs"] += 1
            s["degraded"] += r["status"] == "degraded"
            s["failed"] += r["status"] == "failed"
            s["latency_ms"] += r["latency_ms"]
            s["cost_usd"] += r["cost_usd"]
        return stats


def crm_payload(report: MergedReport) -> dict:
    """What a CRM gets: decisions and a short note. No transcript and no quotes.

    A red call carries no score or suggested follow-up, only the request for a person.
    """
    blocked = report.lane is Lane.RED
    action = report.next_action
    return {
        "external_id": report.call_id, "lead_id": report.lead_id, "lane": report.lane.value,
        "needs_human_review": report.needs_human_review,
        "summary": "" if blocked else report.summary,
        "intent_score": None if blocked else report.intent_score,
        "intent_band": None if blocked else report.intent_band,
        "next_action": action.action.value if action else None,
        "due_in_days": action.due_in_days if action else None,
        "review_reasons": report.reasons[:10],
    }


class CrmWebhookSink:
    """POSTs the CRM payload to a webhook. Only active when a URL is configured by the operator."""

    name = "crm"

    def __init__(self, url: str, *, token: str | None = None, timeout_s: float = 5.0, opener=urllib.request.urlopen):
        if not url.startswith("https://"):
            raise ValueError("CRM webhook must use https")
        self.url, self.token, self.timeout_s, self.opener = url, token, timeout_s, opener

    async def deliver(self, report: MergedReport, transcript: Transcript, runs: list[AgentRun]) -> None:
        headers = {"Content-Type": "application/json", "Idempotency-Key": report.call_id}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url, data=json.dumps(crm_payload(report)).encode(), headers=headers,
                                     method="POST")
        await asyncio.to_thread(self._send, req)

    def _send(self, req) -> None:
        try:
            with self.opener(req, timeout=self.timeout_s):
                pass
        except urllib.error.HTTPError as e:
            raise PortError(f"CRM returned {e.code}", retryable=e.code == 429 or e.code >= 500) from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise PortError(f"CRM unreachable: {type(e).__name__}", retryable=True) from None

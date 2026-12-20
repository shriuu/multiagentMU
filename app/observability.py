"""Structured logs and per-agent cost/latency records. Logs never contain transcript text or quotes."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass

from app.contracts import AgentResult

log = logging.getLogger("callanalyser")


def event(name: str, **fields) -> None:
    log.info(json.dumps({"event": name, **fields}, ensure_ascii=False, default=str, sort_keys=True))


@dataclass(frozen=True)
class AgentRun:
    agent: str
    status: str
    model: str | None
    prompt_version: str | None
    latency_ms: int
    attempts: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cached: bool
    fallback: str | None

    @classmethod
    def of(cls, r: AgentResult) -> "AgentRun":
        m = r.meta
        return cls(m.agent, r.status.value, m.model, m.prompt_version, m.latency_ms, m.attempts, m.input_tokens,
                   m.output_tokens, m.cost_usd, m.served_from_cache, m.fallback_used)

    def asdict(self) -> dict:
        return asdict(self)


def totals(runs: list[AgentRun]) -> dict:
    live = [r for r in runs if not r.cached]  # a cache hit costs nothing again
    return {"agents": len(runs), "cost_usd": round(sum(r.cost_usd for r in live), 6),
            "input_tokens": sum(r.input_tokens for r in live), "output_tokens": sum(r.output_tokens for r in live)}

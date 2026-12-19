"""Agent 3: intent and lead-quality scorer (call evidence + engagement analytics).

Deterministic core: signals (rules + verified model proposals) -> call score; analytics events ->
engagement score; combine() applies the blend and hard rules. The model never produces a number.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

from pydantic import Field, ValidationError

from app.agents.runtime import CircuitBreaker, CircuitOpen, RetryPolicy, call_with_retry
from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode, Status, idempotency_key, validate_result
from app.contracts.analytics import AnalyticsEvent
from app.contracts.base import StrictModel
from app.contracts.extractor import ExtractorOutput
from app.contracts.scoring import ScoringOutput, Signal, band_for
from app.contracts.transcript import Transcript
from app.memory.working import WorkingMemory
from app.ports.interfaces import AnalyticsSource, Clock, LLMClient, LLMRequest, PortError, ResultCache

from . import combine as cmb
from . import engagement as eng
from . import signals as sig

AGENT = "scorer"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "scorer_v1"
DEFAULT_MODEL = "claude-haiku-5-5"
_PROMPT = (Path(__file__).parents[2] / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
CACHE_TTL_S = 6 * 3600
LLM_TIMEOUT_S, LLM_DEADLINE_S = 4.0, 8.0
ANALYTICS_TIMEOUT_S, ANALYTICS_DEADLINE_S, ANALYTICS_LIMIT = 2.0, 4.0, 500


class _Proposals(StrictModel):
    signals: Annotated[list[Signal], Field(max_length=20)] = []


class ScorerAgent:
    def __init__(self, *, clock: Clock, llm: LLMClient | None = None, analytics: AnalyticsSource | None = None,
                 cache: ResultCache | None = None, llm_breaker: CircuitBreaker | None = None,
                 analytics_breaker: CircuitBreaker | None = None, model: str = DEFAULT_MODEL,
                 retry: RetryPolicy = RetryPolicy(max_attempts=2, base_delay_s=0.1), window_days: int = eng.WINDOW_DAYS,
                 allow_unsupported_model_findings: bool = False):
        self.clock, self.llm, self.analytics, self.cache, self.model, self.retry = clock, llm, analytics, cache, model, retry
        self.llm_breaker = llm_breaker or CircuitBreaker(clock)
        self.analytics_breaker = analytics_breaker or CircuitBreaker(clock)
        self.window_days = window_days
        self.allow_unsupported = allow_unsupported_model_findings

    async def run(self, tr: Transcript, *, as_of: datetime, lead_id: str | None = None,
                  extracted: ExtractorOutput | None = None, memory: WorkingMemory | None = None) -> AgentResult[ScoringOutput]:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        t0 = self.clock.monotonic()

        def latency() -> int:
            return int((self.clock.monotonic() - t0) * 1000)

        def meta(**kw) -> AgentMeta:
            return AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, latency_ms=latency(), **kw)

        if not tr.masked:
            return AgentResult[ScoringOutput](
                call_id=tr.call_id, idempotency_key="0" * 32, status=Status.FAILED,
                error=AgentError(code=ErrorCode.INPUT_REJECTED, message="Transcript is not masked."), meta=meta())

        # 1. analytics first (fast, bounded): its fingerprint is part of the cache key so new activity re-scores
        events, analytics_ok, fallbacks, warnings = [], False, [], []
        if self.analytics and lead_id:
            try:
                events = await self._fetch(lead_id, as_of, warnings)
                analytics_ok = True
            except (PortError, CircuitOpen):
                fallbacks.append("call_only")
        key = idempotency_key(call_id=tr.call_id, transcript_hash=f"{tr.content_hash}:{lead_id}:{eng.events_digest(events)}:{as_of.date()}",
                              agent=AGENT, agent_version=AGENT_VERSION, prompt_version=(PROMPT_VERSION + ("+unsupported" if self.allow_unsupported else "")) if self.llm else None,
                              model=self.model if self.llm else None)
        if self.cache:
            hit = await self.cache.get(key)
            if hit:
                c = validate_result(AGENT, hit)
                return c.model_copy(update={"meta": c.meta.model_copy(update={"served_from_cache": True, "latency_ms": latency()})})

        # 2. call signals
        signals = sig.rule_signals(tr, extracted)
        attempts, in_tok, out_tok, cost, used_model = 1, 0, 0, 0.0, None
        if self.llm:
            used_model = self.model
            try:
                proposed, attempts, in_tok, out_tok, cost = await self._ask_model(tr)
                signals = sig.merge(signals, sig.verify_model_signals(proposed, tr, warnings, allow_unsupported=self.allow_unsupported))
            except (PortError, CircuitOpen):
                fallbacks.append("rules_only")
        csc = sig.call_score(signals)

        # 3. engagement and combination
        esc, summary = None, None
        if analytics_ok:
            res = eng.score_engagement(events, as_of, window_days=self.window_days)
            esc, summary = res.score, res.summary
        score, alignment, reasons = cmb.combine(csc, esc, summary, signals, analytics_available=analytics_ok)
        reasons += [w for w in warnings if w.startswith("analytics")][:2]
        band = band_for(score)
        out = ScoringOutput(
            score=score, band=band, call_score=csc, engagement_score=esc, alignment=alignment,
            signals=sorted(signals, key=lambda s: s.kind.value), engagement=summary, reasons=reasons[:10],
            next_best_action=cmb.next_best_action(band, signals, alignment), confidence=_confidence(signals, summary, analytics_ok))
        if memory:
            memory.write(AGENT, "intent", {"score": score, "band": band.value, "alignment": alignment.value,
                                           "signals": [s.kind.value for s in out.signals]})
        fallback = ",".join(fallbacks) or None
        result = AgentResult[ScoringOutput](
            call_id=tr.call_id, idempotency_key=key, status=Status.DEGRADED if fallback else Status.OK, output=out,
            meta=meta(prompt_version=PROMPT_VERSION if used_model else None, model=used_model, attempts=max(attempts, 1),
                      input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost, fallback_used=fallback))
        if self.cache and not fallback:
            await self.cache.set(key, result.model_dump_json(), ttl_s=CACHE_TTL_S)
        return result

    async def _fetch(self, lead_id: str, as_of: datetime, warnings: list[str]) -> list[AnalyticsEvent]:
        async def once():
            return await self.analytics.events(lead_id, since=as_of - timedelta(days=self.window_days), until=as_of,
                                               limit=ANALYTICS_LIMIT, timeout_s=ANALYTICS_TIMEOUT_S)
        raw, _ = await call_with_retry(once, policy=self.retry, clock=self.clock, breaker=self.analytics_breaker,
                                       deadline_s=ANALYTICS_DEADLINE_S)
        mine = [e for e in raw if getattr(e, "lead_id", None) == lead_id]  # never score another lead's activity
        if len(mine) != len(raw):
            warnings.append(f"analytics: {len(raw) - len(mine)} events for other leads ignored")
        if len(raw) >= ANALYTICS_LIMIT:
            warnings.append("analytics: event limit reached, engagement may be understated")
        return mine

    async def _ask_model(self, tr: Transcript):
        req = LLMRequest(system=_PROMPT, user="<transcript>\n" + tr.to_text() + "\n</transcript>", model=self.model,
                         max_tokens=700, cache_system=True, json_schema=_Proposals.model_json_schema())
        totals = [0, 0, 0.0]

        async def once() -> list[Signal]:
            resp = await self.llm.complete(req, timeout_s=LLM_TIMEOUT_S)
            totals[0] += resp.input_tokens; totals[1] += resp.output_tokens; totals[2] += resp.cost_usd
            try:
                return _Proposals.model_validate_json(resp.text).signals
            except ValidationError as e:
                raise PortError(f"model output failed schema ({e.error_count()} errors)", retryable=True) from None

        proposed, attempts = await call_with_retry(once, policy=self.retry, clock=self.clock, breaker=self.llm_breaker,
                                                   deadline_s=LLM_DEADLINE_S)
        return proposed, attempts, totals[0], totals[1], totals[2]


def _confidence(signals: list[Signal], summary, analytics_ok: bool) -> float:
    """How much evidence backs the score (not a model self-report): signals and tracked activity."""
    c = 0.3 + 0.1 * min(len(signals), 4)
    if analytics_ok and summary and summary.events_considered >= 3:
        c += 0.2
    return round(min(c, 0.9), 2)

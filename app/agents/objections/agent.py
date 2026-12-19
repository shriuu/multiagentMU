"""Agent 4: objection and concern detector.

Rules (Hinglish lexicon) find candidates; an optional small model adds nuance; code verifies every
quote and merges. Escalations (refund, complaint, distress) are decided by rules, never by the model,
and set `needs_human` so the orchestrator routes them to a person.
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Iterable

from pydantic import Field, ValidationError

from app.agents.runtime import CircuitBreaker, CircuitOpen, RetryPolicy, call_with_retry
from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode, Status, idempotency_key, validate_result
from app.contracts.base import StrictModel
from app.contracts.extractor import ExtractorOutput
from app.contracts.objections import Category, Objection, ObjectionOutput
from app.contracts.transcript import Transcript
from app.memory.working import WorkingMemory
from app.ports.interfaces import Clock, LLMClient, LLMRequest, PortError, ResultCache

from . import lexicon, verify

AGENT = "objections"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "objections_v1"
DEFAULT_MODEL = "claude-haiku-5-5"
_PROMPT = (Path(__file__).parents[2] / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
CACHE_TTL_S = 24 * 3600
LLM_TIMEOUT_S, LLM_DEADLINE_S = 4.0, 8.0


class _Proposals(StrictModel):
    objections: Annotated[list[Objection], Field(max_length=15)] = []


class ObjectionAgent:
    def __init__(self, *, clock: Clock, llm: LLMClient | None = None, cache: ResultCache | None = None,
                 breaker: CircuitBreaker | None = None, model: str = DEFAULT_MODEL, allow_unsupported_model_findings: bool = False,
                 retry: RetryPolicy = RetryPolicy(max_attempts=2, base_delay_s=0.1)):
        self.clock, self.llm, self.cache, self.model, self.retry = clock, llm, cache, model, retry
        self.allow_unsupported = allow_unsupported_model_findings
        self.breaker = breaker or CircuitBreaker(clock)

    def _key_prompt(self) -> str:
        return PROMPT_VERSION + ("+unsupported" if self.allow_unsupported else "")

    async def run(self, tr: Transcript, *, extracted: ExtractorOutput | None = None,
                  prior_categories: Iterable[Category] = (), memory: WorkingMemory | None = None) -> AgentResult[ObjectionOutput]:
        t0 = self.clock.monotonic()
        prior = set(prior_categories)
        key = idempotency_key(call_id=tr.call_id, transcript_hash=f"{tr.content_hash}:{','.join(sorted(c.value for c in prior))}",
                              agent=AGENT, agent_version=AGENT_VERSION, prompt_version=self._key_prompt() if self.llm else None,
                              model=self.model if self.llm else None)

        def latency() -> int:
            return int((self.clock.monotonic() - t0) * 1000)

        if not tr.masked:
            return AgentResult[ObjectionOutput](
                call_id=tr.call_id, idempotency_key=key, status=Status.FAILED,
                error=AgentError(code=ErrorCode.INPUT_REJECTED, message="Transcript is not masked."),
                meta=AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, latency_ms=latency()))
        if self.cache:
            hit = await self.cache.get(key)
            if hit:
                c = validate_result(AGENT, hit)
                return c.model_copy(update={"meta": c.meta.model_copy(update={"served_from_cache": True, "latency_ms": latency()})})

        warnings: list[str] = []
        objs = lexicon.detect(tr)
        attempts, in_tok, out_tok, cost, used_model, fallback = 1, 0, 0, 0.0, None, None
        if self.llm:
            used_model = self.model
            try:
                proposed, attempts, in_tok, out_tok, cost = await self._ask_model(tr)
                objs = verify.merge(objs, verify.verify_model(proposed, tr, warnings, allow_unsupported=self.allow_unsupported))
            except (PortError, CircuitOpen):
                fallback = "rules_only"
        objs = verify.add_from_extracted(objs, extracted, warnings)
        objs = verify.order(verify.apply_history(objs, prior))
        out = ObjectionOutput(objections=objs, no_objections_found=not objs, needs_human=any(o.escalation for o in objs),
                              warnings=warnings[:30])
        if memory:
            memory.write(AGENT, "objections", {"categories": [o.category.value for o in objs], "needs_human": out.needs_human})
        result = AgentResult[ObjectionOutput](
            call_id=tr.call_id, idempotency_key=key, status=Status.DEGRADED if fallback else Status.OK, output=out,
            meta=AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, prompt_version=PROMPT_VERSION if used_model else None,
                           model=used_model, latency_ms=latency(), attempts=max(attempts, 1), input_tokens=in_tok,
                           output_tokens=out_tok, cost_usd=cost, fallback_used=fallback))
        if self.cache and not fallback:
            await self.cache.set(key, result.model_dump_json(), ttl_s=CACHE_TTL_S)
        return result

    async def _ask_model(self, tr: Transcript):
        req = LLMRequest(system=_PROMPT, user="<transcript>\n" + tr.to_text() + "\n</transcript>", model=self.model,
                         max_tokens=900, cache_system=True, json_schema=_Proposals.model_json_schema())
        totals = [0, 0, 0.0]

        async def once() -> list[Objection]:
            resp = await self.llm.complete(req, timeout_s=LLM_TIMEOUT_S)
            totals[0] += resp.input_tokens; totals[1] += resp.output_tokens; totals[2] += resp.cost_usd
            try:
                return _Proposals.model_validate_json(resp.text).objections
            except ValidationError as e:
                raise PortError(f"model output failed schema ({e.error_count()} errors)", retryable=True) from None

        proposed, attempts = await call_with_retry(once, policy=self.retry, clock=self.clock, breaker=self.breaker, deadline_s=LLM_DEADLINE_S)
        return proposed, attempts, totals[0], totals[1], totals[2]

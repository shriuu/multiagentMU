"""Agent 2: info extractor (name, course, budget, timeline, background).

Model proposes (small fast model, cached prompt prefix, JSON schema); code verifies every
quote and value; rules are the fallback and a recall cross-check. Stateless and idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from app.agents.runtime import CircuitBreaker, CircuitOpen, RetryPolicy, call_with_retry
from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode, Status, idempotency_key, validate_result
from app.contracts.extractor import ExtractorOutput
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.transcript import Transcript
from app.memory.working import WorkingMemory
from app.ports.interfaces import Clock, LLMClient, LLMRequest, PortError, ResultCache

from . import rules
from .verify import verify

AGENT = "extractor"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "extractor_v1"
DEFAULT_MODEL = "claude-haiku-5-5"
_PROMPT = (Path(__file__).parents[2] / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
CACHE_TTL_S = 24 * 3600
LLM_TIMEOUT_S = 4.0
LLM_DEADLINE_S = 8.0
FIELDS = ("name", "course", "budget", "timeline", "background")
RULE_FILL_CAP = 0.6


class ExtractorAgent:
    def __init__(self, *, clock: Clock, llm: LLMClient | None = None, cache: ResultCache | None = None,
                 breaker: CircuitBreaker | None = None, model: str = DEFAULT_MODEL,
                 retry: RetryPolicy = RetryPolicy(max_attempts=2, base_delay_s=0.1)):
        self.clock, self.llm, self.cache, self.model, self.retry = clock, llm, cache, model, retry
        self.breaker = breaker or CircuitBreaker(clock)

    async def run(self, tr: Transcript, memory: WorkingMemory | None = None) -> AgentResult[ExtractorOutput]:
        t0 = self.clock.monotonic()
        key = idempotency_key(call_id=tr.call_id, transcript_hash=tr.content_hash, agent=AGENT, agent_version=AGENT_VERSION,
                              prompt_version=PROMPT_VERSION if self.llm else None, model=self.model if self.llm else None)

        def latency() -> int:
            return int((self.clock.monotonic() - t0) * 1000)

        if not tr.masked:
            return AgentResult[ExtractorOutput](
                call_id=tr.call_id, idempotency_key=key, status=Status.FAILED,
                error=AgentError(code=ErrorCode.INPUT_REJECTED, message="Transcript is not masked."),
                meta=AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, latency_ms=latency()))
        if self.cache:
            hit = await self.cache.get(key)
            if hit:
                c = validate_result(AGENT, hit)
                return c.model_copy(update={"meta": c.meta.model_copy(update={"served_from_cache": True, "latency_ms": latency()})})

        rule_out = verify(rules.extract(tr), tr)  # rules go through the same verifier: one trust standard
        attempts = in_tok = out_tok = 0
        cost, fallback, used_model, out = 0.0, None, None, None
        if self.llm:
            used_model = self.model
            try:
                raw, attempts, in_tok, out_tok, cost = await self._ask_model(tr)
                out = _merge_rules(verify(raw, tr), rule_out)
            except (PortError, CircuitOpen):
                fallback = "rules_only"
        else:
            attempts = 1
        if out is None:
            out = rule_out  # no llm configured is a deliberate rules-only deployment, not a degradation

        if memory:
            memory.write(AGENT, "lead_facts", {f: json.loads(getattr(out, f).value.model_dump_json())
                                               for f in FIELDS if getattr(out, f).value is not None})
        result = AgentResult[ExtractorOutput](
            call_id=tr.call_id, idempotency_key=key, status=Status.DEGRADED if fallback else Status.OK, output=out,
            meta=AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, prompt_version=PROMPT_VERSION if used_model else None,
                           model=used_model, latency_ms=latency(), attempts=max(attempts, 1), input_tokens=in_tok,
                           output_tokens=out_tok, cost_usd=cost, fallback_used=fallback))
        if self.cache and not fallback:
            await self.cache.set(key, result.model_dump_json(), ttl_s=CACHE_TTL_S)
        return result

    async def _ask_model(self, tr: Transcript):
        req = LLMRequest(system=_PROMPT, user="<transcript>\n" + tr.to_text() + "\n</transcript>", model=self.model,
                         max_tokens=900, cache_system=True, json_schema=ExtractorOutput.model_json_schema())
        totals = [0, 0, 0.0]

        async def once() -> ExtractorOutput:
            resp = await self.llm.complete(req, timeout_s=LLM_TIMEOUT_S)
            totals[0] += resp.input_tokens; totals[1] += resp.output_tokens; totals[2] += resp.cost_usd
            try:
                raw = ExtractorOutput.model_validate_json(resp.text)
            except ValidationError as e:
                raise PortError(f"model output failed schema ({e.error_count()} errors)", retryable=True) from None
            return raw.model_copy(update={"warnings": []})  # warnings are ours, never the model's

        raw, attempts = await call_with_retry(once, policy=self.retry, clock=self.clock, breaker=self.breaker,
                                              deadline_s=LLM_DEADLINE_S)
        return raw, attempts, totals[0], totals[1], totals[2]


def _merge_rules(model_out: ExtractorOutput, rule_out: ExtractorOutput) -> ExtractorOutput:
    """Fill fields the model left empty when rules found verified evidence (capped confidence)."""
    merged, warnings = {}, list(model_out.warnings)
    for f in FIELDS:
        m, r = getattr(model_out, f), getattr(rule_out, f)
        if m.status is not FieldStatus.FOUND and r.status is FieldStatus.FOUND:
            # The model abstained or the verifier downgraded its claim; verified rule evidence stands. (Eval: a hostile model
            # attaching a negated quote to a bogus budget used to suppress the correct rule-found budget.)
            merged[f] = Extracted(status=r.status, value=r.value, confidence=min(r.confidence, RULE_FILL_CAP), evidence=r.evidence)
            why = "model found nothing" if m.status is FieldStatus.NOT_MENTIONED else f"model claim was {m.status.value}"
            warnings.append(f"{f}: filled by rules ({why})")
        else:
            merged[f] = m
    return ExtractorOutput(**merged, warnings=warnings[:30])

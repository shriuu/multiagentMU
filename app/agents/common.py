"""Small helpers shared by the judgment agents (compliance, summary)."""
from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.agents.runtime import CircuitBreaker, RetryPolicy, call_with_retry
from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode, Status, Transcript, idempotency_key
from app.ports.interfaces import Clock, LLMClient, LLMRequest, PortError

M = TypeVar("M", bound=BaseModel)
LLM_TIMEOUT_S, LLM_DEADLINE_S = 4.0, 8.0
_RETRY = RetryPolicy(max_attempts=2, base_delay_s=0.1)


def make_key(tr: Transcript, agent: str, version: str, prompt: str, model: str | None, extra: str = "") -> str:
    return idempotency_key(call_id=tr.call_id, transcript_hash=tr.content_hash + extra, agent=agent,
                           agent_version=version, prompt_version=prompt if model else None, model=model)


def base_meta(agent: str, version: str, clock: Clock, t0: float, **kw) -> AgentMeta:
    return AgentMeta(agent=agent, agent_version=version, latency_ms=int((clock.monotonic() - t0) * 1000), **kw)


def failed(output_type, tr: Transcript, key: str, code: ErrorCode, message: str, meta: AgentMeta) -> AgentResult:
    return AgentResult[output_type](call_id=tr.call_id, idempotency_key=key, status=Status.FAILED,
                                    error=AgentError(code=code, message=message), meta=meta)


async def ask_json(llm: LLMClient, schema: type[M], *, system: str, tr: Transcript, model: str, clock: Clock,
                   breaker: CircuitBreaker, max_tokens: int = 900) -> tuple[M, dict]:
    """One structured model call with retry. Returns (parsed, usage kwargs for AgentMeta)."""
    req = LLMRequest(system=system, user=f"<transcript>\n{tr.to_text()}\n</transcript>", model=model,
                     max_tokens=max_tokens, json_schema=schema.model_json_schema())
    usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    async def once() -> M:
        resp = await llm.complete(req, timeout_s=LLM_TIMEOUT_S)
        usage["input_tokens"] += resp.input_tokens
        usage["output_tokens"] += resp.output_tokens
        usage["cost_usd"] += resp.cost_usd
        try:
            return schema.model_validate_json(resp.text)
        except ValidationError as e:
            raise PortError(f"model output failed schema ({e.error_count()} errors)", retryable=True) from None

    parsed, attempts = await call_with_retry(once, policy=_RETRY, clock=clock, breaker=breaker, deadline_s=LLM_DEADLINE_S)
    return parsed, {**usage, "attempts": attempts}

"""Envelope wrapped around every agent output.

Person B's orchestrator only ever handles `AgentResult[...]`. It never has to
guess whether an agent succeeded: `status` says so, `error` explains, and
`meta` carries the numbers needed for latency/cost dashboards and idempotency.

status:
  ok        full output, passed validation
  degraded  output is valid but produced by a fallback (rules instead of model,
            smaller context, partial fields); consumers should lower trust
  failed    no output; `error` says why (timeout, schema_invalid, ...)
"""
from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Annotated, Generic, TypeVar

from pydantic import Field, model_validator

from .base import SCHEMA_VERSION, StrictModel

T = TypeVar("T", bound=StrictModel)


class Status(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"


class ErrorCode(StrEnum):
    TIMEOUT = "timeout"
    SCHEMA_INVALID = "schema_invalid"      # model output failed validation after retries
    EVIDENCE_INVALID = "evidence_invalid"  # quotes do not exist in transcript
    UPSTREAM = "upstream"                  # provider/API error after retries
    INPUT_REJECTED = "input_rejected"      # transcript unusable (empty, not an admissions call)
    CIRCUIT_OPEN = "circuit_open"          # breaker skipped the call to protect latency
    INTERNAL = "internal"


class AgentError(StrictModel):
    code: ErrorCode
    message: Annotated[str, Field(max_length=500)]  # counsellor-readable, no stack traces
    retryable: bool = False


class AgentMeta(StrictModel):
    agent: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
    agent_version: str
    prompt_version: str | None = None  # None for rule-only agents
    model: str | None = None           # None when no model was called
    latency_ms: Annotated[int, Field(ge=0)]
    attempts: Annotated[int, Field(ge=1, le=10)] = 1
    input_tokens: Annotated[int, Field(ge=0)] = 0
    output_tokens: Annotated[int, Field(ge=0)] = 0
    cached_input_tokens: Annotated[int, Field(ge=0)] = 0  # prompt-cache hits
    cost_usd: Annotated[float, Field(ge=0)] = 0.0
    served_from_cache: bool = False  # whole result reused via idempotency key
    fallback_used: str | None = None  # e.g. "rules_v1"


def idempotency_key(*, call_id: str, transcript_hash: str, agent: str, agent_version: str,
                    prompt_version: str | None, model: str | None = None) -> str:
    """Same inputs + same agent build => same key => safe to retry or dedupe.

    The model name is part of the key so a model swap never serves stale output.
    """
    raw = "|".join([call_id, transcript_hash, agent, agent_version, prompt_version or "-", model or "-"])
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class AgentResult(StrictModel, Generic[T]):
    schema_version: str = SCHEMA_VERSION
    call_id: str
    idempotency_key: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    status: Status
    output: T | None = None
    error: AgentError | None = None
    meta: AgentMeta

    @model_validator(mode="after")
    def _status_consistent(self) -> "AgentResult[T]":
        has_out, has_err = self.output is not None, self.error is not None
        if self.status is Status.FAILED:
            if has_out or not has_err:
                raise ValueError("failed result needs error and no output")
        elif not has_out:
            raise ValueError(f"{self.status.value} result needs output")
        if self.status is Status.OK and has_err:
            raise ValueError("ok result must not carry an error")
        if self.status is Status.DEGRADED and not self.meta.fallback_used:
            raise ValueError("degraded result must name meta.fallback_used")
        return self

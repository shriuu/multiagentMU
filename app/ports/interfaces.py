"""Ports: every external dependency behind a small interface.

Agents import only these Protocols, never a vendor SDK. Real tools are adapters
written later; tests use the fakes in `fakes.py`. All I/O is async so agents
run in parallel on one call, and every call takes an explicit timeout.

Candidate real tools (not wired yet):
  LLMClient     Anthropic API (small fast model for extraction; prompt caching, streaming)
  SpeechToText  Whisper / Deepgram / AssemblyAI (with diarisation)
  Embedder      Voyage / OpenAI embeddings / local sentence-transformers
  VectorStore   pgvector (Postgres is already in the stack), Qdrant
  LeadStore     Postgres tables; later a CRM (HubSpot, Salesforce, Zoho)
  ResultCache   Redis, or a Postgres table keyed by idempotency key
  JobQueue      Postgres SKIP LOCKED, Redis streams, SQS (Person B owns the choice)
  AnalyticsSource  marketing automation (HubSpot, Mailchimp, Brevo), web analytics (GA4, PostHog, Segment), webinar tool (Zoom, ON24)
  Clock         system clock (fake for deterministic tests and latency checks)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Protocol, runtime_checkable


class PortError(Exception):
    """Adapters raise this; `retryable` drives retry-then-fallback in agents."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class PortTimeout(PortError):
    def __init__(self, message: str = "timed out"):
        super().__init__(message, retryable=True)


@dataclass(frozen=True)
class LLMRequest:
    system: str                      # stable prefix first: enables prompt caching
    user: str
    model: str
    json_schema: dict[str, Any] | None = None  # constrained/structured output when supported
    max_tokens: int = 1024
    temperature: float = 0.0
    cache_system: bool = True


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, req: LLMRequest, *, timeout_s: float) -> LLMResponse: ...
    def stream(self, req: LLMRequest, *, timeout_s: float) -> AsyncIterator[str]: ...


@runtime_checkable
class SpeechToText(Protocol):
    async def transcribe(self, audio: bytes, *, language_hint: str | None, timeout_s: float) -> list[dict[str, Any]]:
        """Returns raw segments: {speaker_label|None, text, start_ms, end_ms, confidence}."""
        ...


@runtime_checkable
class StreamingSpeechToText(Protocol):
    def stream(self, chunks: AsyncIterator[bytes], *, language_hint: str | None) -> AsyncIterator[dict[str, Any]]:
        """Yields segments as for SpeechToText plus `is_final`; non-final segments are live partials."""
        ...


@runtime_checkable
class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str], *, timeout_s: float) -> list[list[float]]: ...


@dataclass(frozen=True)
class VectorHit:
    id: str
    score: float  # cosine similarity, higher is closer
    payload: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class VectorStore(Protocol):
    async def upsert(self, namespace: str, id: str, vector: list[float], payload: dict[str, Any]) -> None: ...
    async def query(self, namespace: str, vector: list[float], *, k: int, flt: dict[str, Any] | None = None) -> list[VectorHit]: ...
    async def delete(self, namespace: str, id: str) -> None: ...
    async def delete_where(self, namespace: str, flt: dict[str, Any]) -> int:
        """Delete every entry whose payload matches `flt` (right to erasure). Returns how many were removed."""
        ...


@runtime_checkable
class LeadStore(Protocol):
    """Per-lead long-term memory records, keyed by lead_id."""

    async def get(self, lead_id: str) -> dict[str, Any] | None: ...
    async def put(self, lead_id: str, record: dict[str, Any], *, expected_version: int | None) -> int:
        """Optimistic concurrency: returns the new version; raises retryable PortError on conflict.
        expected_version=None means "create only if absent"; an int means "update only if still at that version"."""
        ...

    async def delete(self, lead_id: str) -> bool: ...


@runtime_checkable
class ResultCache(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, *, ttl_s: int) -> None: ...


@runtime_checkable
class JobQueue(Protocol):
    async def publish(self, topic: str, payload: dict[str, Any], *, dedupe_key: str) -> bool:
        """False when dedupe_key was already published (idempotent publish)."""
        ...


@runtime_checkable
class AnalyticsSource(Protocol):
    async def events(self, lead_id: str, *, since: datetime, until: datetime, limit: int, timeout_s: float) -> list[Any]:
        """Normalised `AnalyticsEvent`s for one lead in [since, until]. Raise PortError on failure."""
        ...


@runtime_checkable
class Clock(Protocol):
    def monotonic(self) -> float: ...
    async def sleep(self, seconds: float) -> None: ...

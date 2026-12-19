"""In-memory fakes with failure injection, for tests and local runs."""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any, AsyncIterator

from .interfaces import LLMRequest, LLMResponse, PortError, PortTimeout, VectorHit


class FaultPlan:
    """Scripted faults: pop one per call. 'ok' passes, 'timeout'/'error'/'fatal' raise."""

    def __init__(self, *script: str):
        self._script = list(script)
        self.calls = 0

    def hit(self) -> None:
        self.calls += 1
        fault = self._script.pop(0) if self._script else "ok"
        if fault == "timeout":
            raise PortTimeout()
        if fault == "error":
            raise PortError("injected transient error", retryable=True)
        if fault == "fatal":
            raise PortError("injected permanent error", retryable=False)


class FakeLLM:
    def __init__(self, responses: list[str] | None = None, *, faults: FaultPlan | None = None, delay_s: float = 0.0,
                 default: str = "{}"):
        self.responses, self.default, self.faults, self.delay_s = list(responses or []), default, faults or FaultPlan(), delay_s
        self.requests: list[LLMRequest] = []

    async def complete(self, req: LLMRequest, *, timeout_s: float) -> LLMResponse:
        self.requests.append(req)
        self.faults.hit()
        if self.delay_s:
            try:
                await asyncio.wait_for(asyncio.sleep(self.delay_s), timeout_s)
            except asyncio.TimeoutError:
                raise PortTimeout() from None
        text = self.responses.pop(0) if self.responses else self.default
        return LLMResponse(text=text, model=req.model, input_tokens=len(req.system + req.user) // 4, output_tokens=len(text) // 4)

    async def stream(self, req: LLMRequest, *, timeout_s: float) -> AsyncIterator[str]:
        resp = await self.complete(req, timeout_s=timeout_s)
        for i in range(0, len(resp.text), 16):
            yield resp.text[i : i + 16]


class FakeSTT:
    def __init__(self, segments: list[dict[str, Any]], faults: FaultPlan | None = None):
        self.segments, self.faults = segments, faults or FaultPlan()

    async def transcribe(self, audio: bytes, *, language_hint: str | None, timeout_s: float) -> list[dict[str, Any]]:
        self.faults.hit()
        return list(self.segments)


class FakeEmbedder:
    """Deterministic hashing bag-of-words embedder: similar words => similar vectors."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    async def embed(self, texts: list[str], *, timeout_s: float) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in t.casefold().split():
                v[hash_stable(w) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def hash_stable(s: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


class FakeVectorStore:
    def __init__(self):
        self._data: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}

    async def upsert(self, namespace, id, vector, payload):
        self._data.setdefault(namespace, {})[id] = (vector, payload)

    async def query(self, namespace, vector, *, k, flt=None):
        hits = []
        for id, (v, p) in self._data.get(namespace, {}).items():
            if flt and any(p.get(key) != val for key, val in flt.items()):
                continue
            hits.append(VectorHit(id=id, score=sum(a * b for a, b in zip(vector, v)), payload=p))
        return sorted(hits, key=lambda h: (-h.score, h.id))[:k]

    async def delete(self, namespace, id):
        self._data.get(namespace, {}).pop(id, None)

    async def delete_where(self, namespace, flt):
        ns = self._data.get(namespace, {})
        doomed = [i for i, (_, p) in ns.items() if all(p.get(k) == v for k, v in flt.items())]
        for i in doomed:
            del ns[i]
        return len(doomed)


class FakeLeadStore:
    def __init__(self):
        self._rows: dict[str, tuple[int, dict[str, Any]]] = {}

    async def get(self, lead_id):
        row = self._rows.get(lead_id)
        return None if row is None else {"version": row[0], **row[1]}

    async def put(self, lead_id, record, *, expected_version):
        current = self._rows.get(lead_id, (0, {}))[0]
        if expected_version != (current or None):
            raise PortError(f"version conflict: expected {expected_version}, have {current or None}", retryable=True)
        self._rows[lead_id] = (current + 1, dict(record))
        return current + 1

    async def delete(self, lead_id):
        return self._rows.pop(lead_id, None) is not None


class FakeCache:
    def __init__(self, clock: "FakeClock | None" = None):
        self._d: dict[str, tuple[str, float]] = {}
        self._clock = clock or FakeClock()

    async def get(self, key):
        item = self._d.get(key)
        if item is None or item[1] <= self._clock.monotonic():
            return None
        return item[0]

    async def set(self, key, value, *, ttl_s):
        self._d[key] = (value, self._clock.monotonic() + ttl_s)


class FakeQueue:
    def __init__(self):
        self.messages: list[tuple[str, dict[str, Any]]] = []
        self._seen: set[str] = set()

    async def publish(self, topic, payload, *, dedupe_key):
        if dedupe_key in self._seen:
            return False
        self._seen.add(dedupe_key)
        self.messages.append((topic, payload))
        return True


class FakeAnalytics:
    """In-memory event store keyed by lead; filters by window like a real source and can inject faults."""

    def __init__(self, events=None, faults: FaultPlan | None = None):
        self.store: list = list(events or [])
        self.faults = faults or FaultPlan()

    async def events(self, lead_id, *, since, until, limit, timeout_s):
        self.faults.hit()
        hits = [e for e in self.store if e.lead_id == lead_id and since <= e.ts <= until]
        return sorted(hits, key=lambda e: (e.ts, e.event_id))[:limit]


class FakeClock:
    """Manual time: sleep() advances instantly, so retry/backoff tests take no wall time."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

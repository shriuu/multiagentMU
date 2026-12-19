"""Memory service: per-lead long-term memory plus semantic retrieval of past calls.

Layers: working memory (per call, in `working.py`) -> long-term profile (LeadStore, source of truth)
-> episodic index (VectorStore, derived and rebuildable). Memory is BEST EFFORT: if it is down, agents run
without it and the pipeline flags `degraded`; a memory failure must never fail or delay a call analysis.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from app.agents.runtime import CircuitBreaker, CircuitOpen, RetryPolicy, call_with_retry
from app.contracts import AgentResult
from app.contracts.extractor import ExtractorOutput
from app.contracts.objections import ObjectionOutput
from app.contracts.scoring import IntentBand, ScoringOutput
from app.contracts.transcript import Transcript
from app.ports.interfaces import Clock, Embedder, LeadStore, PortError, VectorStore

from . import rules, text
from .models import EpisodeHit, LeadContext, LeadProfile, PendingEpisode

NAMESPACE = "episodes"
EMBED_TIMEOUT_S = 2.0
CAS_ATTEMPTS = 8  # a loser retries once per competing writer; per-lead contention is low in practice
MIN_SIMILARITY = 0.2
RECENCY_HALF_LIFE_DAYS = 90.0
_RETRY = RetryPolicy(max_attempts=2, base_delay_s=0.1)


@dataclass
class RememberReport:
    stored: bool = False
    already_recorded: bool = False
    facts_written: list[str] = field(default_factory=list)
    facts_skipped: list[str] = field(default_factory=list)
    episode_indexed: bool = False
    episode_pending: bool = False
    error: str | None = None


@dataclass
class ForgetReport:
    profile_deleted: bool
    episodes_deleted: int


def _ok(res: AgentResult | None):
    """Only verified outputs are memorable: status ok or degraded with an output; never failed."""
    return res.output if res is not None and res.output is not None else None


def _anon(call_id: str) -> str:
    return hashlib.sha256(call_id.encode()).hexdigest()[:12]


class MemoryService:
    def __init__(self, *, clock: Clock, leads: LeadStore, vectors: VectorStore, embedder: Embedder,
                 retry: RetryPolicy = _RETRY, store_breaker: CircuitBreaker | None = None,
                 vector_breaker: CircuitBreaker | None = None, retention_days: int = rules.RETENTION_DAYS):
        self.clock, self.leads, self.vectors, self.embedder, self.retry = clock, leads, vectors, embedder, retry
        self.store_breaker = store_breaker or CircuitBreaker(clock)
        self.vector_breaker = vector_breaker or CircuitBreaker(clock)
        self.retention_days = retention_days

    # ---------- reads ----------
    async def _load_profile(self, lead_id: str, as_of: datetime) -> tuple[LeadProfile | None, int | None]:
        raw, _ = await call_with_retry(lambda: self.leads.get(lead_id), policy=self.retry, clock=self.clock, breaker=self.store_breaker)
        if not raw:
            return None, None
        data = dict(raw)
        version = data.pop("version", None)
        prof = LeadProfile.model_validate(data)
        if prof.expires_at is not None and as_of >= prof.expires_at:
            return None, version  # expired: behave as unknown (retention); the next write replaces it
        return prof, version

    async def load_context(self, lead_id: str, *, as_of: datetime, current_call_id: str | None = None,
                           query_text: str | None = None, k: int = 3) -> LeadContext:
        try:
            prof, _ = await self._load_profile(lead_id, as_of)
        except (PortError, CircuitOpen):
            return LeadContext(lead_id=lead_id, known=False, degraded=True, notes=["long-term memory unavailable, continuing without it"])
        if prof is None:
            return LeadContext(lead_id=lead_id, known=False)
        ctx = LeadContext(
            lead_id=lead_id, known=True, facts=prof.facts, prior_categories=rules.prior_categories(prof, current_call_id or ""),
            last_intent=max(prof.intents, key=lambda p: p.at) if prof.intents else None, trend=prof.trend,
            had_escalation=any(e.escalation for e in prof.objections))
        if query_text:
            try:
                ctx = ctx.model_copy(update={"similar": await self.recall(lead_id, query_text, as_of=as_of, k=k)})
            except (PortError, CircuitOpen):
                ctx = ctx.model_copy(update={"degraded": True, "notes": ["episode search unavailable"]})
        return ctx

    async def recall(self, lead_id: str, query_text: str, *, as_of: datetime, scope: Literal["lead", "global"] = "lead",
                     k: int = 3) -> list[EpisodeHit]:
        """Similar past calls. scope=lead: this lead's own calls, with summaries. scope=global: OTHER leads' calls,
        anonymised (hashed call id, categories and band only, never text): for 'how did similar calls go'."""
        vec = (await self.embedder.embed([text.canon(query_text)], timeout_s=EMBED_TIMEOUT_S))[0]
        flt = {"lead_id": lead_id} if scope == "lead" else None
        hits, _ = await call_with_retry(lambda: self.vectors.query(NAMESPACE, vec, k=k * 3, flt=flt), policy=self.retry,
                                        clock=self.clock, breaker=self.vector_breaker)
        out: list[EpisodeHit] = []
        for h in hits:
            p = h.payload
            if scope == "global" and p.get("lead_id") == lead_id:
                continue
            if h.score < MIN_SIMILARITY:
                continue
            at = datetime.fromisoformat(p["at"])
            age_days = max(0.0, (as_of - at).total_seconds() / 86400)
            score = h.score * (0.5 + 0.5 * 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS))
            same = scope == "lead"
            out.append(EpisodeHit(call_id=p["call_id"] if same else _anon(p["call_id"]), score=round(score, 4), at=at,
                                  band=IntentBand(p["band"]), categories=p.get("categories", []), needs_human=p.get("needs_human", False),
                                  summary=p.get("summary") if same else None, same_lead=same))
        return sorted(out, key=lambda e: (-e.score, e.call_id))[:k]

    # ---------- writes ----------
    async def remember_call(self, lead_id: str, tr: Transcript, *, at: datetime, extracted: AgentResult[ExtractorOutput] | None = None,
                            scoring: AgentResult[ScoringOutput] | None = None,
                            objections: AgentResult[ObjectionOutput] | None = None) -> RememberReport:
        report = RememberReport()
        if not tr.masked:  # PII guard: only masked text ever enters memory
            report.error = "transcript not masked, nothing stored"
            return report
        ex, sc, ob = _ok(extracted), _ok(scoring), _ok(objections)
        categories = [o.category for o in ob.objections] if ob else []
        ep = PendingEpisode(call_id=tr.call_id, at=at, text=text.episode_text(tr, [c.value for c in categories]),
                            summary=text.episode_summary(tr), band=sc.band if sc else None, categories=categories,
                            needs_human=bool(ob and ob.needs_human))
        # 1. derived index first (idempotent upsert); failure only means "pending", never a failed write
        indexed = await self._index(lead_id, ep)
        report.episode_indexed, report.episode_pending = indexed, not indexed
        # 2. source of truth with optimistic concurrency: re-read, re-apply the pure merge, retry on conflict
        for attempt in range(CAS_ATTEMPTS):
            try:
                prof, version = await self._load_profile(lead_id, at)
                if prof is None:
                    prof = rules.new_profile(lead_id, at, self.retention_days)
                new, rep = rules.update_profile(prof, call_id=tr.call_id, at=at, extracted=ex, scoring=sc, objections=ob)
                report.facts_written, report.facts_skipped, report.already_recorded = rep.written, rep.skipped, rep.already_recorded
                if rep.already_recorded:
                    report.stored = True
                    return report
                if not indexed:
                    new = new.model_copy(update={"pending_episodes": [*new.pending_episodes, ep][-20:]})
                await self.leads.put(lead_id, new.model_dump(mode="json"), expected_version=version)
                report.stored = True
                return report
            except PortError as e:
                if isinstance(e, CircuitOpen) or not e.retryable:
                    report.error = f"memory store unavailable: {e}"
                    return report
                report.error = f"version conflict not resolved: {e}"  # retryable conflict: loop again with fresh state
                await self.clock.sleep(0.01 * (attempt + 1))
        return report

    async def _index(self, lead_id: str, ep: PendingEpisode) -> bool:
        try:
            vec = (await self.embedder.embed([ep.text], timeout_s=EMBED_TIMEOUT_S))[0]
            payload = {"lead_id": lead_id, "call_id": ep.call_id, "at": ep.at.isoformat(), "band": (ep.band or IntentBand.COLD).value,
                       "categories": [c.value for c in ep.categories], "needs_human": ep.needs_human, "summary": ep.summary}
            await call_with_retry(lambda: self.vectors.upsert(NAMESPACE, f"{lead_id}:{ep.call_id}", vec, payload), policy=self.retry,
                                  clock=self.clock, breaker=self.vector_breaker)
            return True
        except (PortError, CircuitOpen):
            return False

    async def reindex_pending(self, lead_id: str, *, as_of: datetime) -> int:
        """Retry vector writes that failed earlier. Safe to run repeatedly (upserts are idempotent)."""
        try:
            prof, version = await self._load_profile(lead_id, as_of)
        except (PortError, CircuitOpen):
            return 0
        if prof is None or not prof.pending_episodes:
            return 0
        done = [ep for ep in prof.pending_episodes if await self._index(lead_id, ep)]
        if not done:
            return 0
        left = [e for e in prof.pending_episodes if e not in done]
        try:
            await self.leads.put(lead_id, prof.model_copy(update={"pending_episodes": left}).model_dump(mode="json"), expected_version=version)
        except PortError:
            return 0  # conflict: next run retries; the upserts already done are idempotent
        return len(done)

    async def forget(self, lead_id: str) -> ForgetReport:
        """Right to erasure: remove the profile and every episode of this lead. Raises on failure (the caller must know)."""
        deleted = await self.leads.delete(lead_id)
        n = await self.vectors.delete_where(NAMESPACE, {"lead_id": lead_id})
        return ForgetReport(profile_deleted=deleted, episodes_deleted=n)

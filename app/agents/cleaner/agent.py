"""Agent 1: transcript cleaner and speaker separator.

Rules do the work; a small model is called only for turns the rules could not
attribute. Stateless: all state is in the input, cache and (optional) working memory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from app.agents.runtime import CircuitBreaker, CircuitOpen, RetryPolicy, call_with_retry
from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode, Status, idempotency_key, validate_result
from app.contracts.base import StrictModel
from app.contracts.cleaner import Change, CleanerInput, CleanerOutput
from app.contracts.transcript import Speaker, Transcript, Turn, MAX_TURNS
from app.memory.working import WorkingMemory
from app.ports.interfaces import Clock, LLMClient, LLMRequest, PortError, ResultCache

from . import rules

AGENT = "cleaner"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "cleaner_speaker_v1"
DEFAULT_MODEL = "claude-haiku-5-5"
_PROMPT = (Path(__file__).parents[2] / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
CACHE_TTL_S = 24 * 3600
LLM_TIMEOUT_S = 3.0
LLM_DEADLINE_S = 6.0
MAX_PROMPT_TURN_CHARS = 300


class _Assignment(StrictModel):
    turn_id: int
    speaker: Literal["counsellor", "student", "parent"]


class _Assignments(StrictModel):
    assignments: Annotated[list[_Assignment], Field(max_length=5000)]


def input_hash(inp: CleanerInput) -> str:
    canon = [[s.speaker_label, s.text] for s in inp.segments]
    return hashlib.sha256(json.dumps(canon, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


class CleanerAgent:
    def __init__(self, *, clock: Clock, llm: LLMClient | None = None, cache: ResultCache | None = None,
                 breaker: CircuitBreaker | None = None, model: str = DEFAULT_MODEL,
                 retry: RetryPolicy = RetryPolicy(max_attempts=2, base_delay_s=0.1)):
        self.clock, self.llm, self.cache, self.model, self.retry = clock, llm, cache, model, retry
        self.breaker = breaker or CircuitBreaker(clock)

    async def run(self, inp: CleanerInput, memory: WorkingMemory | None = None) -> AgentResult[CleanerOutput]:
        t0 = self.clock.monotonic()
        key = idempotency_key(call_id=inp.call_id, transcript_hash=input_hash(inp), agent=AGENT,
                              agent_version=AGENT_VERSION, prompt_version=PROMPT_VERSION if self.llm else None,
                              model=self.model if self.llm else None)

        def latency() -> int:
            return int((self.clock.monotonic() - t0) * 1000)

        def fail(code: ErrorCode, msg: str) -> AgentResult[CleanerOutput]:
            return AgentResult[CleanerOutput](
                call_id=inp.call_id, idempotency_key=key, status=Status.FAILED,
                error=AgentError(code=code, message=msg),
                meta=AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, latency_ms=latency()))

        if not inp.masked:
            return fail(ErrorCode.INPUT_REJECTED, "Transcript is not masked. Mask names, phones and emails first.")

        if self.cache:
            hit = await self.cache.get(key)
            if hit:
                cached = validate_result(AGENT, hit)
                return cached.model_copy(update={"meta": cached.meta.model_copy(
                    update={"served_from_cache": True, "latency_ms": latency()})})

        drafts = rules.build_drafts(inp)
        if not drafts:
            return fail(ErrorCode.INPUT_REJECTED, "Transcript is empty after cleaning. Please check the source.")

        roles = rules.attribute_labels(drafts)
        rules.apply_label_roles(drafts, roles)

        attempts, in_tok, out_tok, cost, fallback = 1, 0, 0, 0.0, None
        unknown_ids = [i for i, d in enumerate(drafts) if d.speaker is Speaker.UNKNOWN]
        used_model = None
        if unknown_ids and self.llm:
            used_model = self.model
            try:
                assigns, attempts, in_tok, out_tok, cost = await self._ask_model(drafts, unknown_ids)
                for a in assigns:
                    if a.turn_id in unknown_ids:  # ignore ids we never asked about
                        d = drafts[a.turn_id]
                        d.speaker = Speaker(a.speaker)
                        d.events.append((rules.ChangeKind.SPEAKER_RELABELLED, "model"))
            except (PortError, CircuitOpen, ValueError):
                fallback = "rules_only"  # unknown turns stay unknown; still a valid, usable answer

        final = rules.merge_and_split(drafts)
        if len(final) > MAX_TURNS:
            return fail(ErrorCode.INPUT_REJECTED, f"Transcript has {len(final)} turns; the limit is {MAX_TURNS}.")
        reason = rules.usability(final)
        turns = [Turn(id=i, speaker=d.speaker, text=d.text, unclear=d.unclear, start_ms=d.start_ms, end_ms=d.end_ms)
                 for i, d in enumerate(final)]
        changes = [Change(kind=k, turn_id=i, detail=det[:200]) for i, d in enumerate(final) for k, det in d.events][:500]
        out = CleanerOutput(
            transcript=Transcript(call_id=inp.call_id, turns=turns, masked=True),
            usable=reason is None, unusable_reason=reason, turns_in=len(inp.segments),
            unknown_speaker_turns=sum(t.speaker is Speaker.UNKNOWN for t in turns), changes=changes)

        if memory:
            memory.write(AGENT, "speaker_roles", {l: s.value for l, (s, _) in roles.items()})
            memory.write(AGENT, "cleaned_transcript_hash", out.transcript.content_hash)

        result = AgentResult[CleanerOutput](
            call_id=inp.call_id, idempotency_key=key, status=Status.DEGRADED if fallback else Status.OK, output=out,
            meta=AgentMeta(agent=AGENT, agent_version=AGENT_VERSION, prompt_version=PROMPT_VERSION if used_model else None,
                           model=used_model, latency_ms=latency(), attempts=attempts, input_tokens=in_tok,
                           output_tokens=out_tok, cost_usd=cost, fallback_used=fallback))
        if self.cache and not fallback:
            await self.cache.set(key, result.model_dump_json(), ttl_s=CACHE_TTL_S)
        return result

    async def _ask_model(self, drafts, unknown_ids):
        lines = [f"[{i}] ({d.speaker.value}) {d.text[:MAX_PROMPT_TURN_CHARS]}" for i, d in enumerate(drafts)]
        user = ("UNKNOWN_IDS: " + json.dumps(unknown_ids) + "\n<transcript>\n" + "\n".join(lines) + "\n</transcript>")
        req = LLMRequest(system=_PROMPT, user=user, model=self.model, max_tokens=400, cache_system=True,
                         json_schema=_Assignments.model_json_schema())
        totals = [0, 0, 0.0]
        parse_failures = 0

        async def once():
            nonlocal parse_failures
            resp = await self.llm.complete(req, timeout_s=LLM_TIMEOUT_S)
            totals[0] += resp.input_tokens; totals[1] += resp.output_tokens; totals[2] += resp.cost_usd
            try:
                return _Assignments.model_validate_json(resp.text).assignments
            except ValidationError as e:
                parse_failures += 1
                raise PortError(f"model output failed schema: {e.error_count()} errors", retryable=True) from None

        assigns, attempts = await call_with_retry(once, policy=self.retry, clock=self.clock, breaker=self.breaker,
                                                  deadline_s=LLM_DEADLINE_S)
        return assigns, attempts, totals[0], totals[1], totals[2]

"""Counsellor quality and compliance checker.

Rules find violations; an optional model adds nuance. Code accepts a model finding only if its quote
exists in a COUNSELLOR turn, and the model can never remove a rule finding.
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from app.agents.common import ask_json, base_meta, failed, make_key
from app.agents.runtime import CircuitBreaker, CircuitOpen
from app.contracts import AgentResult, ErrorCode, MatchKind, Speaker, Status, Transcript, check_evidence
from app.contracts.base import StrictModel
from app.contracts.compliance import ComplianceOutput, Violation
from app.contracts.objections import Severity
from app.memory.working import WorkingMemory
from app.ports.interfaces import Clock, LLMClient, PortError

from . import rules

AGENT, AGENT_VERSION, PROMPT_VERSION = "compliance", "1.0.0", "compliance_v1"
DEFAULT_MODEL = "claude-haiku-5-5"
_PROMPT = (Path(__file__).parents[2] / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")


class _Proposals(StrictModel):
    violations: Annotated[list[Violation], Field(max_length=20)] = []


class ComplianceAgent:
    def __init__(self, *, clock: Clock, llm: LLMClient | None = None, model: str = DEFAULT_MODEL,
                 breaker: CircuitBreaker | None = None):
        self.clock, self.llm, self.model = clock, llm, model
        self.breaker = breaker or CircuitBreaker(clock)

    async def run(self, tr: Transcript, *, memory: WorkingMemory | None = None) -> AgentResult[ComplianceOutput]:
        t0 = self.clock.monotonic()
        model = self.model if self.llm else None
        key = make_key(tr, AGENT, AGENT_VERSION, PROMPT_VERSION, model)
        if not tr.masked:
            return failed(ComplianceOutput, tr, key, ErrorCode.INPUT_REJECTED, "Transcript is not masked.",
                          base_meta(AGENT, AGENT_VERSION, self.clock, t0))
        violations = rules.detect(tr)
        warnings: list[str] = []
        usage, fallback = {}, None
        if self.llm:
            try:
                proposed, usage = await ask_json(self.llm, _Proposals, system=_PROMPT, tr=tr, model=self.model,
                                                 clock=self.clock, breaker=self.breaker)
                self._merge(violations, proposed.violations, tr, warnings)
            except (PortError, CircuitOpen):
                fallback = "rules_only"
        violations = violations[:20]
        checks = rules.quality(tr)
        out = ComplianceOutput(
            violations=violations, checks=checks, quality_score=rules.score(checks, violations),
            compliant=not violations, needs_human=any(v.severity is Severity.HIGH for v in violations),
            warnings=warnings[:30])
        if memory:
            memory.write(AGENT, "compliance", {"violations": [v.kind.value for v in violations]})
        return AgentResult[ComplianceOutput](
            call_id=tr.call_id, idempotency_key=key, status=Status.DEGRADED if fallback else Status.OK, output=out,
            meta=base_meta(AGENT, AGENT_VERSION, self.clock, t0, prompt_version=PROMPT_VERSION if model else None,
                           model=model, fallback_used=fallback, **usage))

    @staticmethod
    def _merge(violations: list[Violation], proposed: list[Violation], tr: Transcript, warnings: list[str]) -> None:
        have = {v.kind for v in violations}
        for v in proposed:
            good = []
            for ev in v.evidence:
                c = check_evidence(tr, ev)
                if c.match is not MatchKind.FAILED and c.speaker is Speaker.COUNSELLOR:
                    good.append(ev)
            if not good:
                warnings.append(f"dropped model finding {v.kind.value}: quote not in a counsellor turn")
            elif v.kind not in have:
                have.add(v.kind)
                violations.append(v.model_copy(update={"evidence": good, "found_by": ["model"],
                                                       "confidence": min(v.confidence, 0.7)}))

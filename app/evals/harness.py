"""Eval harness for Person A's agents over the unified golden set.

One run = one *config* (how the agents are wired) over one split. Configs make ablations cheap:
  rules            no model: deterministic rules + verifiers (the CI baseline)
  no_analytics     scorer without the analytics port (isolates what engagement data adds)
  hallucinating    a hostile fake model proposes confident nonsense: measures how much survives the verifiers
  model_down       every model call times out: measures degraded-mode quality vs `rules`
  live             any real LLMClient passed in by the caller (e.g. the Anthropic adapter, wired later)

Metrics are field-level, per agent, sliced by call kind and split, with latency and token/cost totals.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable

from app.agents.extractor import ExtractorAgent
from app.agents.objections import ObjectionAgent
from app.agents.scorer import ScorerAgent
from app.contracts import PROSPECT_SPEAKERS
from app.contracts.evidence import Evidence, normalise
from app.contracts.extractor import BudgetValue, CourseValue, ExtractorOutput, NameValue
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.objections import Category, Objection, Severity
from app.contracts.scoring import Polarity, Signal, SignalKind
from app.evals.golden import AS_OF, GoldCall, load
from app.evals.metrics import FIELDS, Counts, canon_gold, canon_pred
from app.ports.fakes import FakeAnalytics, FakeClock, FakeLLM, FaultPlan

CONFIGS = ("rules", "no_analytics", "hallucinating", "model_down")


# --------------------------------------------------------------------------- hostile model
def _bait(call: GoldCall) -> Evidence:
    """A quote that really exists in a prospect turn, so only semantic checks (not existence) can stop the lie."""
    turn = next(t for t in call.transcript.turns if t.speaker in PROSPECT_SPEAKERS)
    return Evidence(turn_id=turn.id, quote=turn.text[:60].strip())


def hallucinating_llm(call: GoldCall) -> FakeLLM:
    e = [_bait(call)]
    ext = ExtractorOutput(
        name=Extracted(status=FieldStatus.FOUND, value=NameValue(text="Zaphod", role="student"), confidence=0.99, evidence=e),
        course=Extracted(status=FieldStatus.FOUND, value=CourseValue(name="Quantum Basket Weaving"), confidence=0.99, evidence=e),
        budget=Extracted(status=FieldStatus.FOUND, value=BudgetValue(max_amount=50_000_000), confidence=0.99, evidence=e))
    sig = {"signals": [json.loads(Signal(kind=k, polarity=Polarity.POSITIVE, evidence=e, confidence=0.99).model_dump_json())
                       for k in (SignalKind.EXPLICIT_COMMITMENT, SignalKind.SHARED_BUDGET, SignalKind.ASKED_NEXT_STEPS)]}
    obj = {"objections": [json.loads(Objection(category=c, explicit=True, severity=Severity.HIGH, evidence=e, summary="made up",
                                               confidence=0.99, found_by=["model"]).model_dump_json())
                          for c in (Category.FEES, Category.CREDIBILITY)]}
    return _Router({"extractor": ext.model_dump_json(), "scorer": json.dumps(sig), "objections": json.dumps(obj)})


class _Router:
    """One fake model for all three agents: picks the reply by the agent's system prompt."""

    def __init__(self, replies: dict[str, str]):
        self.replies, self.requests = replies, []

    async def complete(self, req, *, timeout_s):
        sysmsg = req.system.casefold()
        key = "extractor" if "extract" in sysmsg[:200] else "objections" if "objection" in sysmsg[:200] else "scorer"
        return await FakeLLM([self.replies[key]]).complete(req, timeout_s=timeout_s)

    async def stream(self, req, *, timeout_s):  # pragma: no cover - agents here never stream
        yield (await self.complete(req, timeout_s=timeout_s)).text


# --------------------------------------------------------------------------- metrics
@dataclass
class Tally:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, got: set, want: set) -> None:
        self.tp += len(got & want); self.fp += len(got - want); self.fn += len(want - got)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    def asdict(self) -> dict:
        return {"precision": round(self.precision, 3), "recall": round(self.recall, 3), "tp": self.tp, "fp": self.fp, "fn": self.fn}


@dataclass
class AgentStats:
    latencies_ms: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    degraded: int = 0
    failed: int = 0

    def note(self, res, elapsed_ms: float) -> None:
        self.latencies_ms.append(elapsed_ms)
        self.input_tokens += res.meta.input_tokens
        self.output_tokens += res.meta.output_tokens
        self.cost_usd += res.meta.cost_usd
        self.degraded += res.status.value == "degraded"
        self.failed += res.status.value == "failed"

    def asdict(self) -> dict:
        xs = sorted(self.latencies_ms) or [0.0]
        p = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]
        return {"p50_ms": round(statistics.median(xs), 2), "p95_ms": round(p(0.95), 2), "max_ms": round(xs[-1], 2),
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 5),
                "degraded": self.degraded, "failed": self.failed}


def _contains(pred, gold) -> bool:
    return bool(pred and gold and (pred in gold or gold in pred))


def timeline_match(pred, gold) -> bool:
    """Timeline, course and education gold are short phrases; accept more or less of it (containment either way)."""
    return _contains(pred, gold)


def field_match(f: str, pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    if f in ("timeline", "course"):
        return _contains(pred, gold)
    if f == "background":
        (pe, py), (ge, gy) = pred, gold
        return py == gy and (pe == ge or (pe is not None and ge is not None and _contains(pe, ge)))
    return pred == gold


@dataclass
class Scores:
    fields: dict[str, Tally] = field(default_factory=lambda: {f: Tally() for f in FIELDS})
    signals: Tally = field(default_factory=Tally)
    categories: Tally = field(default_factory=Tally)
    escalations: Tally = field(default_factory=Tally)
    band_ok: int = 0
    band_n: int = 0
    align_ok: int = 0
    align_n: int = 0
    forbidden_hits: list[str] = field(default_factory=list)
    misses: list[str] = field(default_factory=list)

    def asdict(self) -> dict:
        micro = Tally()
        for t in self.fields.values():
            micro.tp += t.tp; micro.fp += t.fp; micro.fn += t.fn
        return {"extractor": {"micro": micro.asdict(), **{f: t.asdict() for f, t in self.fields.items()}},
                "scorer": {"band_accuracy": round(self.band_ok / self.band_n, 3) if self.band_n else None,
                           "alignment_accuracy": round(self.align_ok / self.align_n, 3) if self.align_n else None,
                           "signals": self.signals.asdict()},
                "objections": {"categories": self.categories.asdict(), "escalations": self.escalations.asdict()},
                "forbidden_hits": self.forbidden_hits}


def score_call(s: Scores, call: GoldCall, ext, sc, ob) -> None:
    g = call.extractor
    for f in FIELDS:
        p, w = canon_pred(f, ext), canon_gold(f, g.get(f))
        ok = field_match(f, p, w)
        t = s.fields[f]
        if ok:
            t.tp += 1
        else:
            if p is not None:
                t.fp += 1; s.misses.append(f"{call.id}.{f}: predicted {p!r}, gold {w!r}")
            if w is not None:
                t.fn += 1
                if p is None:
                    s.misses.append(f"{call.id}.{f}: missed {w!r}")
    gs = call.scorer
    s.band_n += 1; s.band_ok += sc.band.value == gs["band"]
    if sc.band.value != gs["band"]:
        s.misses.append(f"{call.id}.band: {sc.band.value} (score {sc.score}) gold {gs['band']}")
    if gs.get("alignment"):
        s.align_n += 1; s.align_ok += sc.alignment.value == gs["alignment"]
        if sc.alignment.value != gs["alignment"]:
            s.misses.append(f"{call.id}.alignment: {sc.alignment.value} gold {gs['alignment']}")
    got = {x.kind.value for x in sc.signals}
    s.signals.add(got, set(gs["signals"]))
    s.misses += [f"{call.id}.signal: extra {k}" for k in sorted(got - set(gs["signals"]))]
    s.misses += [f"{call.id}.signal: missed {k}" for k in sorted(set(gs["signals"]) - got)]
    s.forbidden_hits += [f"{call.id}: signal {k}" for k in got & set(gs["forbidden"])]
    go = call.objections
    cats = {x.category.value for x in ob.objections}
    s.categories.add(cats, set(go["categories"]))
    s.misses += [f"{call.id}.objection: extra {k}" for k in sorted(cats - set(go["categories"]))]
    s.misses += [f"{call.id}.objection: missed {k}" for k in sorted(set(go["categories"]) - cats)]
    s.escalations.add({x.escalation.value for x in ob.objections if x.escalation}, set(go["escalations"]))
    s.forbidden_hits += [f"{call.id}: objection {k}" for k in cats & set(go["forbidden"])]
    if ob.needs_human != bool(go["escalations"]):
        s.misses.append(f"{call.id}.needs_human: {ob.needs_human}")


# --------------------------------------------------------------------------- runner
@dataclass
class RunResult:
    config: str
    split: str
    calls: int
    overall: Scores
    by_kind: dict[str, Scores]
    stats: dict[str, AgentStats]

    def asdict(self) -> dict:
        return {"config": self.config, "split": self.split, "calls": self.calls, "overall": self.overall.asdict(),
                "by_kind": {k: v.asdict() for k, v in self.by_kind.items()},
                "agents": {k: v.asdict() for k, v in self.stats.items()}, "misses": self.overall.misses}


async def _one(call: GoldCall, config: str, llm_factory: Callable[[GoldCall], object] | None):
    clock = FakeClock()
    llm = None
    if llm_factory is not None:
        llm = llm_factory(call)
    elif config == "hallucinating":
        llm = hallucinating_llm(call)
    elif config == "model_down":
        llm = FakeLLM(faults=FaultPlan(*(["timeout"] * 50)))
    analytics = None if config == "no_analytics" else FakeAnalytics(list(call.events))
    ext_a = ExtractorAgent(clock=clock, llm=llm)
    sc_a = ScorerAgent(clock=clock, llm=llm, analytics=analytics)
    ob_a = ObjectionAgent(clock=clock, llm=llm)
    out, timings = {}, {}
    for name, coro in (("extractor", lambda: ext_a.run(call.transcript)),):
        t0 = time.perf_counter(); out[name] = await coro(); timings[name] = (time.perf_counter() - t0) * 1000
    facts = out["extractor"].output
    t0 = time.perf_counter(); out["scorer"] = await sc_a.run(call.transcript, as_of=AS_OF, lead_id=call.id, extracted=facts)
    timings["scorer"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter(); out["objections"] = await ob_a.run(call.transcript, extracted=facts)
    timings["objections"] = (time.perf_counter() - t0) * 1000
    return out, timings


def run(config: str = "rules", split: str = "all", *, llm_factory: Callable[[GoldCall], object] | None = None) -> RunResult:
    if config not in CONFIGS and llm_factory is None:
        raise ValueError(f"unknown config {config!r}; pass llm_factory for a live run")
    calls = load(split)
    overall, by_kind = Scores(), {}
    stats = {a: AgentStats() for a in ("extractor", "scorer", "objections")}

    async def go():
        for call in calls:
            out, timings = await _one(call, config, llm_factory)
            for a, r in out.items():
                if r.output is None:
                    raise RuntimeError(f"{call.id}: {a} returned no output ({r.status.value})")
                stats[a].note(r, timings[a])
            for sc in (overall, by_kind.setdefault(call.kind, Scores())):
                score_call(sc, call, out["extractor"].output, out["scorer"].output, out["objections"].output)

    asyncio.run(go())
    return RunResult(config, split, len(calls), overall, by_kind, stats)


def markdown(results: list[RunResult]) -> str:
    rows = ["| config | split | calls | extractor P/R | band acc | align acc | signal P/R | objection P/R | escalation R | forbidden hits | p95 ms (ext/score/obj) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        d = r.asdict()
        e, s, o = d["overall"]["extractor"]["micro"], d["overall"]["scorer"], d["overall"]["objections"]
        p95 = "/".join(str(d["agents"][a]["p95_ms"]) for a in ("extractor", "scorer", "objections"))
        rows.append(f"| {r.config} | {r.split} | {r.calls} | {e['precision']:.2f}/{e['recall']:.2f} | {s['band_accuracy']} | {s['alignment_accuracy']} | "
                    f"{s['signals']['precision']:.2f}/{s['signals']['recall']:.2f} | {o['categories']['precision']:.2f}/{o['categories']['recall']:.2f} | "
                    f"{o['escalations']['recall']:.2f} | {len(d['overall']['forbidden_hits'])} | {p95} |")
    return "\n".join(rows)

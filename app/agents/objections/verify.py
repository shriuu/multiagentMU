"""Verify and merge model-proposed objections with rule detections. Code decides what survives."""
from __future__ import annotations

from app.agents.extractor.hinglish import looks_like_injection
from app.contracts.evidence import Evidence, MatchKind, check_evidence
from app.contracts.extractor import ExtractorOutput
from app.contracts.fields import FieldStatus
from app.contracts.objections import Category as C, Objection, Severity as S
from app.contracts.transcript import Transcript
from app.agents.scorer.signals import PATTERNS as SCORER_PATTERNS

from .lexicon import ESCALATIONS, REUSED, RULES, _SEV_ORDER

MODEL_ONLY_MAX_SEVERITY = S.MEDIUM
MODEL_ONLY_CONF_CAP = 0.7
FUZZY_CONF_CAP = 0.6
_BY_SEV = {v: k for k, v in _SEV_ORDER.items()}


def quote_supports(cat: C, quote: str) -> bool:
    """Lexical support: does this quote plausibly raise this category? (rules lexicon + the reused scorer lexicon)"""
    if any(r.category is cat and r.pattern.search(quote) for r in RULES):
        return True
    if any(c is cat and pat.search(quote) for _, c, pat in ESCALATIONS):
        return True
    return any(c is cat and any(p.search(quote) for p in SCORER_PATTERNS.get(kind, ())) for c, _, _, kind in REUSED)


def verify_model(proposed: list[Objection], tr: Transcript, warnings: list[str], *, allow_unsupported: bool = False) -> list[Objection]:
    """Model objections need a real prospect quote that lexically supports the category (see scorer.signals)."""
    out: list[Objection] = []
    for o in proposed:
        ev, fuzzy = [], False
        for e in o.evidence:
            r = check_evidence(tr, e, require_prospect=True)
            if r.match is MatchKind.FAILED or not r.speaker_ok:
                warnings.append(f"{o.category.value}: dropped evidence turn {e.turn_id} ({r.reason or 'not prospect speech'})")
            elif looks_like_injection(e.quote):
                warnings.append(f"{o.category.value}: quote looks like an instruction, dropped")
            else:
                ev.append(e)
                fuzzy |= r.match is MatchKind.FUZZY
        if not ev:
            continue
        if not allow_unsupported:
            ev = [e for e in ev if quote_supports(o.category, e.quote)]
            if not ev:
                warnings.append(f"{o.category.value}: model claim not supported by its quote, dropped")
                continue
        esc = o.escalation
        if esc is not None:
            pat = next(p for kind, _, p in ESCALATIONS if kind is esc)
            if not any(pat.search(e.quote) for e in ev):
                warnings.append(f"{o.category.value}: escalation '{esc.value}' not supported by quote, cleared")
                esc = None
        sev = o.severity if _SEV_ORDER[o.severity] <= _SEV_ORDER[MODEL_ONLY_MAX_SEVERITY] else MODEL_ONLY_MAX_SEVERITY
        if esc is not None:
            sev = o.severity
        out.append(Objection(category=o.category, explicit=o.explicit, severity=sev, evidence=_one_per_turn(ev), summary=o.summary,
                             escalation=esc, confidence=min(o.confidence, FUZZY_CONF_CAP if fuzzy else MODEL_ONLY_CONF_CAP),
                             found_by=["model"]))
    return out


def _one_per_turn(ev: list[Evidence]) -> list[Evidence]:
    seen, out = set(), []
    for e in ev:
        if e.turn_id not in seen:
            seen.add(e.turn_id)
            out.append(e)
    return out[:3]


def merge(rule: list[Objection], model: list[Objection]) -> list[Objection]:
    by_key: dict[tuple, Objection] = {}
    for o in rule:
        by_key[(o.category, o.escalation)] = o
    for m in model:
        key = (m.category, m.escalation)
        cur = by_key.get(key)
        if cur is None:
            by_key[key] = m
            continue
        sev = max(cur.severity, m.severity, key=lambda s: _SEV_ORDER[s])
        by_key[key] = cur.model_copy(update={
            "evidence": _one_per_turn(cur.evidence + m.evidence), "explicit": cur.explicit or m.explicit, "severity": sev,
            "found_by": ["rules", "model"], "confidence": round(min(0.95, max(cur.confidence, m.confidence) + 0.1), 2)})
    return list(by_key.values())


def add_from_extracted(objs: list[Objection], extracted: ExtractorOutput | None, warnings: list[str]) -> list[Objection]:
    """A prospect who needs a loan (extractor, verified) has a financing concern even if they never called it one."""
    if extracted is None or any(o.category is C.SCHOLARSHIP_OR_LOAN for o in objs):
        return objs
    b = extracted.budget
    if b.status is FieldStatus.FOUND and b.value is not None and b.value.needs_loan and b.evidence:
        warnings.append("scholarship_or_loan: added from extractor facts (needs_loan)")
        return objs + [Objection(category=C.SCHOLARSHIP_OR_LOAN, explicit=False, severity=S.LOW, evidence=b.evidence[:1],
                                 summary="Prospect needs financing to join", confidence=min(0.6, b.confidence), found_by=["rules"])]
    return objs


def apply_history(objs: list[Objection], prior: set[C]) -> list[Objection]:
    """Same category raised on an earlier call: recurring, and one severity level up (never for escalations)."""
    out = []
    for o in objs:
        if o.category in prior and o.escalation is None:
            o = o.model_copy(update={"recurring": True, "severity": _BY_SEV[min(2, _SEV_ORDER[o.severity] + 1)]})
        out.append(o)
    return out


def order(objs: list[Objection]) -> list[Objection]:
    return sorted(objs, key=lambda o: (o.escalation is None, -_SEV_ORDER[o.severity], not o.explicit, o.category.value))[:15]

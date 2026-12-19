"""Deterministic verification of model output. The model proposes; code disposes.

Every field is re-checked against the transcript:
  1. each evidence quote must exist in its turn (exact, or fuzzy with negations intact);
  2. budget/timeline/background evidence must come from the student or parent, never the counsellor;
  3. the VALUE must be derivable from the QUOTE (amounts recomputed with the Hinglish parser,
     names/courses/phrases must appear in the quote, experience years must match a number in it);
  4. anything that fails is dropped to `not_mentioned` (or corrected from the quote) and a warning says why.
Confidence is capped by evidence quality, so the number reflects checkable facts.
"""
from __future__ import annotations

import re
from decimal import Decimal

from app.contracts.evidence import Evidence, MatchKind, check_evidence, normalise
from app.contracts.extractor import (BackgroundValue, BudgetBasis, BudgetValue, CourseValue, ExtractorOutput, NameValue,
                                     TimelineValue)
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.transcript import Transcript

from . import hinglish as hi

FUZZY_CONF_CAP = 0.6
PROSPECT_ONLY = {"budget", "timeline", "background"}
_YEAR = re.compile(r"\b(20\d\d)\b")


def _empty() -> Extracted:
    return Extracted()


def _contains(quote: str, needle: str) -> bool:
    return normalise(needle) in normalise(quote) if normalise(needle) else False


def _token_overlap(value: str, quote: str) -> float:
    vt = [w for w in hi.tokens(value) if len(w) > 1]
    qt = set(hi.tokens(quote))
    return sum(w in qt for w in vt) / len(vt) if vt else 0.0


def _filter_evidence(field: str, ev: list[Evidence], tr: Transcript, warnings: list[str]) -> tuple[list[Evidence], bool]:
    kept, any_fuzzy = [], False
    for e in ev:
        r = check_evidence(tr, e, require_prospect=field in PROSPECT_ONLY)
        if r.match is MatchKind.FAILED:
            warnings.append(f"{field}: dropped evidence turn {e.turn_id} ({r.reason or 'quote not found'})")
        elif not r.speaker_ok:
            warnings.append(f"{field}: dropped evidence turn {e.turn_id} (counsellor speech is not the prospect's)")
        else:
            kept.append(e)
            any_fuzzy |= r.match is MatchKind.FUZZY
    return kept, any_fuzzy


def verify(raw: ExtractorOutput, tr: Transcript) -> ExtractorOutput:
    warnings = list(raw.warnings)
    out: dict[str, Extracted] = {}
    for field in ("name", "course", "budget", "timeline", "background"):
        f: Extracted = getattr(raw, field)
        if f.status is FieldStatus.NOT_MENTIONED:
            out[field] = f
            continue
        kept, fuzzy = _filter_evidence(field, f.evidence, tr, warnings)
        if not kept:
            warnings.append(f"{field}: no valid evidence, set to not_mentioned")
            out[field] = _empty()
            continue
        quotes = " ".join(e.quote for e in kept)
        if hi.looks_like_injection(quotes):
            warnings.append(f"{field}: quote looks like an instruction, dropped (possible prompt injection)")
            out[field] = _empty()
            continue
        conf = min(f.confidence, FUZZY_CONF_CAP if fuzzy else 1.0)
        value, status = f.value, f.status
        if value is not None:
            value, status, conf = _VALIDATE[field](value, quotes, status, conf, warnings)
        if value is None and status is FieldStatus.FOUND:
            out[field] = _empty()
            continue
        out[field] = Extracted(status=status, value=value, confidence=conf, evidence=kept)
    return ExtractorOutput(**out, warnings=warnings[:30])


def _name(v: NameValue, q, status, conf, w):
    if not _contains(q, v.text):
        w.append(f"name: {v.text!r} not in its quote, dropped")
        return None, status, conf
    return v, status, conf


def _course(v: CourseValue, q, status, conf, w):
    if _token_overlap(v.name, q) < 0.5:
        w.append(f"course: {v.name!r} not supported by quote, dropped")
        return None, status, conf
    return v, status, conf


def _budget(v: BudgetValue, q, status, conf, w):
    if hi.is_salary_not_budget(q):
        w.append("budget: quote is about salary/income, not budget, dropped")
        return None, status, conf
    lo, hi_ = hi.budget_bounds(q)
    parsed = {a.value for a in hi.parse_amounts(q)}
    claimed = {x for x in (v.min_amount, v.max_amount) if x is not None}
    update: dict = {}
    if claimed and not claimed <= parsed:
        if parsed:
            w.append(f"budget: model amounts {sorted(claimed)} corrected to {sorted(parsed)} recomputed from quote")
            update.update(min_amount=lo, max_amount=hi_ if (lo is not None or hi_ is not None) else max(parsed))
            conf = min(conf, 0.6)
        else:
            w.append("budget: no amount in quote, dropped")
            return None, status, conf
    elif not claimed and v.needs_loan is None:
        return None, status, conf
    if v.needs_loan and not (set(hi.tokens(q)) & hi.LOAN_CUES):
        update["needs_loan"] = None
        w.append("budget: needs_loan not supported by quote, cleared")
    if set(hi.tokens(q)) & hi.NEGATIONS_HI and claimed:
        w.append("budget: negation near amount, marked ambiguous")
        status, conf = FieldStatus.AMBIGUOUS, min(conf, 0.4)
    if update:
        merged = {**v.model_dump(), **update}
        try:
            v = BudgetValue(**merged)
        except ValueError:
            w.append("budget: corrected value invalid, dropped")
            return None, status, conf
    return v, status, conf


def _timeline(v: TimelineValue, q, status, conf, w):
    if not _contains(q, v.stated):
        w.append(f"timeline: {v.stated!r} not in its quote, dropped")
        return None, status, conf
    if v.earliest_start is not None:
        norm = normalise(q)
        months = {n for m, n in hi.MONTHS.items() if re.search(rf"(?<!\w){re.escape(m)}(?!\w)", norm)}
        years = {int(y) for y in _YEAR.findall(q)}
        ok = bool(months or years) and (not months or v.earliest_start.month in months) and (not years or v.earliest_start.year in years)
        if not ok:
            w.append("timeline: earliest_start not derivable from quote, cleared")
            v = v.model_copy(update={"earliest_start": None})
    return v, status, conf


def _background(v: BackgroundValue, q, status, conf, w):
    upd = {}
    if v.years_experience is not None and Decimal(str(v.years_experience)) not in hi.small_numbers(q):
        upd["years_experience"] = None
        w.append("background: years_experience not in quote, cleared")
    for sub in ("education", "current_role", "industry"):
        val = getattr(v, sub)
        if val is not None and _token_overlap(val, q) < 0.5:
            upd[sub] = None
            w.append(f"background: {sub} not supported by quote, cleared")
    if upd:
        data = {**v.model_dump(), **upd}
        if all(data[k] is None for k in ("education", "years_experience", "current_role", "industry")):
            return None, status, conf
        v = BackgroundValue(**data)
    return v, status, conf


_VALIDATE = {"name": _name, "course": _course, "budget": _budget, "timeline": _timeline, "background": _background}

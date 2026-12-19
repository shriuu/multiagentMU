"""Rule-based candidate extraction: the fallback path and a cross-check for the model.

Cheap, deterministic, Hinglish-aware. Works on prospect (student/parent) turns only for
budget, timeline and background, because counsellor numbers are programme fees, not the
prospect's budget.
"""
from __future__ import annotations

import re

from app.contracts.evidence import Evidence
from app.contracts.extractor import (BackgroundValue, BudgetBasis, BudgetValue, CourseValue, ExtractorOutput, NameValue,
                                     PersonRole, TimelineValue)
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.transcript import PROSPECT_SPEAKERS, Speaker, Transcript
from app.contracts.evidence import normalise

from . import hinglish as hi

_TAG = r"<[A-Z][A-Z_]*_?\d*>"
_NAME_PATTERNS = [
    re.compile(rf"\b(?i:my name is)\s+(?P<n>{_TAG}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)"),
    re.compile(rf"\b(?i:this is)\s+(?P<n>{_TAG}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\s+(?i:here|speaking|calling)"),
    re.compile(rf"\b(?i:mera naam)\s+(?P<n>{_TAG}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\s+(?i:hai|h\b)"),
    re.compile(rf"\b(?i:main)\s+(?P<n>{_TAG}|[A-Z][a-z]+)\s+(?i:bol raha|bol rahi|baat kar)"),
    re.compile(rf"\b(?:I'm|I am|Myself|myself)\s+(?P<n>{_TAG}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\b(?!\s+(?:from|looking|interested)\b)"),
    re.compile(rf"मेरा नाम\s+(?P<n>{_TAG}|[\u0900-\u097F]+)"),
]
_COURSE = re.compile(
    r"\b(?P<c>MBA(?: in [A-Za-z ]{3,30})?|PGP(?:[- ]?[A-Z]+)?|BBA|MS in [A-Za-z ]{3,30}|M\.?Tech|data science|"
    r"product management|business analytics|machine learning|executive MBA|PGDM|"
    r"(?:MSc|M\.Sc|BSc)? ?data (?:science|analytics)|एमबीए|डेटा साइंस)(?!\w)", re.IGNORECASE)
_EXPERIENCE = re.compile(
    r"(?P<n>\d+(?:\.\d+)?|" + "|".join(map(re.escape, hi.NUMBER_WORDS)) + r")\s*(?:years?|yrs?|saal|sal|साल)\b", re.IGNORECASE)
# MBA/BBA/M.Tech are also programme names, so they count as education only after "did/have/completed..."
_EDU = re.compile(r"\b(B\.?Tech|B\.?E\b|B\.?Com|B\.?Sc|BCA|M\.?Com|graduate|post[- ]?graduate|12th|"
                  r"(?<=did )(?:an? |the )?(?:MBA|BBA|M\.?Tech)|(?<=completed )(?:an? |the )?(?:MBA|BBA|M\.?Tech)|"
                  r"(?<=have )(?:an? |the )?(?:MBA|BBA|M\.?Tech))\b", re.IGNORECASE)
_MONTH_NAMES = "january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
_MONTH_TL = re.compile(rf"\b(?:(?:this|next|agle|is)\s+)?(?:{_MONTH_NAMES})\b(?=\s*(?:mein|me|se|tak|intake|batch|ko|\W|$))", re.IGNORECASE)
_START_CUE = re.compile(r"\b(?:start|join|begin|starting|joining|beginning|intake|batch|admission|enrol|enroll|apply|shuru|chahta|chahti|chahte)\w*|शुरू|जॉइन", re.IGNORECASE)
_PER_YEAR = re.compile(r"per year|per annum|annual|saal|साल|yearly", re.IGNORECASE)
_PER_MONTH = re.compile(r"per month|monthly|mahine|महीन", re.IGNORECASE)


def _ev(turn_id: int, quote: str) -> Evidence:
    return Evidence(turn_id=turn_id, quote=quote.strip()[:500])


def _found(value, ev: list[Evidence], conf: float = 0.6):
    return Extracted(status=FieldStatus.FOUND, value=value, confidence=conf, evidence=ev[:5])


def extract(transcript: Transcript) -> ExtractorOutput:
    """Best-effort rule extraction. Later mentions win for budget/timeline; conflicting budgets => ambiguous."""
    name = course = budget = timeline = background = None
    budget_hits: list[tuple[int, str, tuple[int | None, int | None]]] = []

    for t in transcript.turns:
        prospect = t.speaker in PROSPECT_SPEAKERS
        if prospect and name is None:
            for pat in _NAME_PATTERNS:
                m = pat.search(t.text)
                if m:
                    role = PersonRole.PARENT if t.speaker is Speaker.PARENT else PersonRole.STUDENT
                    name = _found(NameValue(text=m["n"], role=role), [_ev(t.id, m[0])], 0.7)
                    break
        if course is None:
            m = _COURSE.search(t.text)
            if m:
                course = _found(CourseValue(name=m["c"].strip()), [_ev(t.id, m["c"])], 0.55)
        if not prospect:
            continue
        if hi.looks_like_injection(t.text):
            continue  # instructions inside speech are data, never facts
        toks = set(hi.tokens(t.text))
        if toks & hi.BUDGET_CUES and not hi.is_salary_not_budget(t.text) and not (toks & {"fees", "fee"} and not toks & {"budget", "afford", "bajet", "बजट"}
                                         and not hi.parse_amounts(t.text)):
            clause = hi.budget_clause(t.text)
            lo, hi_ = hi.budget_bounds(clause)
            if lo is not None or hi_ is not None:
                budget_hits.append((t.id, clause, (lo, hi_)))
        norm = normalise(t.text)  # later mentions override earlier ones
        for ph in hi.TIMELINE_PHRASES:
            if re.search(rf"(?<!\w){re.escape(normalise(ph))}(?!\w)", norm):
                timeline = _found(TimelineValue(stated=ph), [_ev(t.id, _quote_around(t.text, ph))], 0.55)
                break
        if timeline is None or not any(re.search(rf"(?<!\w){re.escape(normalise(ph))}(?!\w)", norm) for ph in hi.TIMELINE_PHRASES):
            mm = _MONTH_TL.search(t.text)
            if mm and _START_CUE.search(t.text):
                timeline = _found(TimelineValue(stated=mm[0]), [_ev(t.id, mm[0])], 0.55)
        m = _EXPERIENCE.search(t.text)
        edu = _EDU.search(t.text)
        if m or edu:
            years = None
            if m:
                raw = m["n"].casefold()
                years = float(raw) if raw.replace(".", "").isdigit() else float(hi.NUMBER_WORDS[raw])
            val = BackgroundValue(years_experience=years, education=edu[0] if edu else None)
            background = _found(val, [_ev(t.id, x[0]) for x in (m, edu) if x], 0.55)

    if budget_hits:
        distinct = {b for _, _, b in budget_hits}
        last_id, last_text, (lo, hi_) = budget_hits[-1]
        ev = [_ev(i, _quote_for_amount(txt)) for i, txt, _ in budget_hits[-2:]]
        basis = BudgetBasis.PER_YEAR if _PER_YEAR.search(last_text) else BudgetBasis.PER_MONTH if _PER_MONTH.search(last_text) else BudgetBasis.UNSPECIFIED
        loan = True if set(hi.tokens(last_text)) & hi.LOAN_CUES else None
        if len(distinct) > 1:
            budget = Extracted(status=FieldStatus.AMBIGUOUS, value=None, confidence=0.4, evidence=ev)
        else:
            budget = _found(BudgetValue(min_amount=lo, max_amount=hi_, basis=basis, needs_loan=loan), ev, 0.6)
    return ExtractorOutput(**{k: v for k, v in dict(name=name, course=course, budget=budget, timeline=timeline,
                                                    background=background).items() if v is not None})


def _quote_around(text: str, phrase: str) -> str:
    i = text.casefold().find(phrase.casefold())
    return text[i:i + len(phrase)] if i >= 0 else text[:200]


def _quote_for_amount(text: str) -> str:
    """Shortest span of the turn that carries the amount(s), widened to a few words for context."""
    amounts = hi.parse_amounts(text)
    if not amounts:
        return text[:200]
    t = hi._prep(text)
    s, e = max(0, amounts[0].start - 25), min(len(t), amounts[-1].end + 25)
    # widen to word boundaries on the ORIGINAL text so the quote is a substring of the turn
    if t == text:
        s = text.rfind(" ", 0, s + 1) + 1 if s else 0
        e = text.find(" ", e) if text.find(" ", e) != -1 else len(text)
        return text[s:e]
    return text[:300]

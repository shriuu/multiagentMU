"""Deterministic Hinglish helpers: money amounts, small numbers, spelling variants.

Money in calls is spoken: "do lakh", "dedh lakh", "2 L", "15-20 lakh", "50k", "१५ लाख",
"1.5 cr". The model is asked to quote the words; THIS code recomputes the number from the
quote, so a model arithmetic slip or invented figure cannot reach the output.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

UNITS: dict[str, int] = {
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "l": 100_000, "लाख": 100_000,
    "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000, "करोड़": 10_000_000, "करोड": 10_000_000,
    "k": 1_000, "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "hajar": 1_000, "हज़ार": 1_000, "हजार": 1_000,
}
_LONG_UNITS = [u for u in UNITS if len(u) > 2 or u in ("लाख",)]  # unit words allowed after number WORDS (no bare l/k/cr)

NUMBER_WORDS: dict[str, Decimal] = {
    "ek": Decimal(1), "do": Decimal(2), "teen": Decimal(3), "char": Decimal(4), "chaar": Decimal(4),
    "paanch": Decimal(5), "panch": Decimal(5), "chhe": Decimal(6), "chhah": Decimal(6), "saat": Decimal(7),
    "aath": Decimal(8), "nau": Decimal(9), "das": Decimal(10), "gyarah": Decimal(11), "barah": Decimal(12),
    "pandrah": Decimal(15), "bees": Decimal(20), "pachees": Decimal(25), "tees": Decimal(30),
    "chalis": Decimal(40), "pachas": Decimal(50), "dedh": Decimal("1.5"), "dhai": Decimal("2.5"),
    "dhaai": Decimal("2.5"), "sawa": Decimal("1.25"),
    "एक": Decimal(1), "दो": Decimal(2), "तीन": Decimal(3), "चार": Decimal(4), "पाँच": Decimal(5), "पांच": Decimal(5),
    "छह": Decimal(6), "छः": Decimal(6), "सात": Decimal(7), "आठ": Decimal(8), "नौ": Decimal(9), "दस": Decimal(10),
    "बीस": Decimal(20), "तीस": Decimal(30), "चालीस": Decimal(40), "पचास": Decimal(50), "डेढ़": Decimal("1.5"),
    "डेढ": Decimal("1.5"), "ढाई": Decimal("2.5"),
}

_RANGE_CONNECTOR = re.compile(r"^\s*(?:-|–|—|to|se|से|ya|या|or|and|aur|और)\s*$", re.IGNORECASE)
_NOT_LETTER_AFTER = r"(?![^\W\d_])"
_DIGIT_RE = re.compile(
    r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?)(?:\s*(" + "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r"))?"
    + _NOT_LETTER_AFTER, re.IGNORECASE)
_WORD_RE = re.compile(
    r"(?<![\w])(" + "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True)) + r")\s+("
    + "|".join(sorted(map(re.escape, _LONG_UNITS), key=len, reverse=True)) + r")" + _NOT_LETTER_AFTER, re.IGNORECASE)


@dataclass(frozen=True)
class Amount:
    value: int
    start: int
    end: int
    raw: str


def _prep(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DEV_DIGITS)


def _mult(unit: str | None) -> int | None:
    return None if unit is None else UNITS[unit.casefold()]


def parse_amounts(text: str) -> list[Amount]:
    """All money-looking amounts in `text`, in order. Unitless numbers under 1000 are not money."""
    t = _prep(text)
    raw: list[tuple[Decimal, int | None, int, int]] = []
    for m in _WORD_RE.finditer(t):
        raw.append((NUMBER_WORDS[m.group(1).casefold()], _mult(m.group(2)), m.start(), m.end()))
    word_spans = [(s, e) for _, _, s, e in raw]
    for m in _DIGIT_RE.finditer(t):
        if any(s <= m.start() < e for s, e in word_spans):
            continue
        raw.append((Decimal(m.group(1).replace(",", "")), _mult(m.group(2)), m.start(), m.end()))
    raw.sort(key=lambda r: r[2])
    out: list[Amount] = []
    for i, (num, mult, s, e) in enumerate(raw):
        if mult is None and i + 1 < len(raw) and raw[i + 1][1] is not None and _RANGE_CONNECTOR.match(t[e:raw[i + 1][2]]):
            mult = raw[i + 1][1]  # "15-20 lakh": first number inherits the unit
        value = num * (mult or 1)
        if mult is None and value < 1000:
            continue
        out.append(Amount(value=int(value), start=s, end=e, raw=t[s:e]))
    return out


def budget_bounds(text: str) -> tuple[int | None, int | None]:
    """(min, max) from a quote. One amount => (None, amount) as a ceiling; a range => (low, high)."""
    t = _prep(text)
    amounts = parse_amounts(text)
    if not amounts:
        return None, None
    if len(amounts) == 2 and _RANGE_CONNECTOR.match(t[amounts[0].end:amounts[1].start]):
        lo, hi = sorted((amounts[0].value, amounts[1].value))
        return lo, hi
    if len(amounts) == 1:
        return None, amounts[0].value
    return None, None  # several unrelated figures: refuse to guess


_CEILING_IDIOM = re.compile(
    r"\bse\s+(?:zyada|jyada|zyaada|jyaada|upar|adhik|bahar)\s+(?:nahi|nahin|nhi)\b|\b(?:not|no)\s+(?:more|above|over|higher)\s+than\b|"
    r"\bnot\s+(?:above|over|beyond)\b|से\s+(?:ज्यादा|ज़्यादा|ऊपर)\s+(?:नहीं|नही)", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"[,;.!?।]+|\bbut\b|\blekin\b|\bpar\b|\bmagar\b|\bto\b(?=\s)")


def negation_blocks_budget(text: str) -> bool:
    """True when a negation sits near the amount and changes its meaning ("15 lakh nahi de sakte").
    "do lakh se zyada nahi" / "not more than 2 lakh" are ceilings, not refusals."""
    if not set(tokens(text)) & NEGATIONS_HI:
        return False
    return not _CEILING_IDIOM.search(_prep(text))


def budget_clause(text: str) -> str:
    """The clause that actually states the budget, so a negated figure or a timeline phrase elsewhere in the turn
    ("15 lakh nahi, ... 8 lakh tak ho sakta hai") can't poison it. Falls back to the whole turn when unclear."""
    parts = [c.strip() for c in _CLAUSE_SPLIT.split(text) if c and c.strip()]
    good = [c for c in parts if parse_amounts(c) and not negation_blocks_budget(c)]
    if len(good) == 1 and text.find(good[0]) >= 0:
        return good[0]
    return text


_SMALL = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])|(?<![\w])(" + "|".join(map(re.escape, NUMBER_WORDS)) + r")(?![\w])", re.IGNORECASE)


def small_numbers(text: str) -> set[Decimal]:
    """Plain numbers (digits, Devanagari digits, Hindi number words): used to check 'N years of experience'."""
    out: set[Decimal] = set()
    for m in _SMALL.finditer(_prep(text)):
        out.add(Decimal(m.group(1)) if m.group(1) else NUMBER_WORDS[m.group(2).casefold()])
    return out


# Words for "fees/budget/afford" in Roman Hindi, Devanagari, English. Used as cues, never as values.
BUDGET_CUES = frozenset({"budget", "afford", "fees", "fee", "fees", "kharcha", "kharch", "paisa", "paise", "loan", "emi",
                         "lakh", "lakhs", "lac", "crore", "tak", "under", "within", "around", "lagbhag", "approx",
                         "बजट", "फीस", "खर्च", "लोन", "लाख", "तक", "करोड़"})
LOAN_CUES = frozenset({"loan", "emi", "ऋण", "लोन", "finance", "instalment", "installment"})
NEGATIONS_HI = frozenset({"nahi", "nahin", "nhi", "nai", "mat", "not", "no", "never", "नहीं", "नही", "मत", "cannot", "cant", "can't"})
MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS.update({"sept": 9, "janvari": 1, "फरवरी": 2, "जनवरी": 1})

TIMELINE_PHRASES = [
    "next intake", "this intake", "next year", "this year", "next month", "next batch", "asap", "as soon as possible",
    "agle saal", "agle mahine", "agli batch", "agle semester", "next semester", "agla semester", "is saal", "is year", "jaldi", "next sem", "after graduation",
    "अगले साल", "अगले महीने", "इस साल", "जल्दी", "अगली बैच",
]
SPELLING_VARIANTS = {"fees": {"fee", "fees", "फीस", "fees", "phees"}, "nahi": {"nahi", "nahin", "nhi", "नहीं", "नही"}}


def tokens(text: str) -> list[str]:
    return [w for w in re.split(r"[^\w\u0900-\u097F]+", _prep(text).casefold()) if w]


# Amounts that are NOT the prospect's programme budget (their pay, not their spending limit).
SALARY_CUES = frozenset({"salary", "ctc", "package", "income", "earn", "earning", "kamata", "kamati", "stipend", "lpa",
                         "सैलरी", "तनख्वाह", "पैकेज", "कमाता", "कमाती"})
STRONG_BUDGET_CUES = frozenset({"budget", "afford", "bajet", "बजट", "kharcha", "खर्च"})
_INJECTION = re.compile(
    r"ignore (?:all |any |your |the )?(?:previous|prior|above)|ignore (?:the )?instructions|system prompt|"
    r"you are now|disregard|set (?:my|the) (?:budget|name|timeline)|mark (?:me|this|the|it)(?: \w+)? as|override|"
    r"\bscore\b[^.]{0,25}\b(?:100|hot|high|maximum)\b|\b(?:lead|me) as (?:hot|high)", re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def is_salary_not_budget(text: str) -> bool:
    toks = set(tokens(text))
    return bool(toks & SALARY_CUES) and not (toks & STRONG_BUDGET_CUES)

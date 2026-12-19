"""Call-intent signals from the transcript: Hinglish-aware rules, verified model proposals.

Rules run on PROSPECT turns only (a counsellor asking "are you interested?" is not intent) and on
original text, so every quote is a real substring of its turn. Canonical polarity per kind is fixed
here; the model cannot flip it.
"""
from __future__ import annotations

import re

from app.contracts.evidence import Evidence, MatchKind, check_evidence
from app.contracts.extractor import ExtractorOutput
from app.contracts.fields import FieldStatus
from app.contracts.scoring import Polarity, Signal, SignalKind
from app.contracts.transcript import PROSPECT_SPEAKERS, Speaker, Transcript

K = SignalKind
POLARITY = {
    K.ASKED_ABOUT_FEES: Polarity.POSITIVE, K.ASKED_ABOUT_DEADLINE: Polarity.POSITIVE, K.ASKED_NEXT_STEPS: Polarity.POSITIVE,
    K.SHARED_BUDGET: Polarity.POSITIVE, K.SHARED_TIMELINE: Polarity.POSITIVE, K.COMPARING_OTHERS: Polarity.NEGATIVE,
    K.NEEDS_FAMILY_APPROVAL: Polarity.NEGATIVE, K.NON_COMMITTAL: Polarity.NEGATIVE, K.DECISION_MAKER_PRESENT: Polarity.POSITIVE,
    K.EXPLICIT_COMMITMENT: Polarity.POSITIVE, K.EXPLICIT_DISINTEREST: Polarity.NEGATIVE, K.REQUESTED_CALLBACK: Polarity.POSITIVE,
}
# points added to a base of 50 (call_score), scaled by signal confidence. Each kind counts once.
WEIGHTS = {
    K.EXPLICIT_COMMITMENT: 30, K.ASKED_NEXT_STEPS: 12, K.ASKED_ABOUT_DEADLINE: 10, K.ASKED_ABOUT_FEES: 6, K.SHARED_BUDGET: 8,
    K.SHARED_TIMELINE: 8, K.DECISION_MAKER_PRESENT: 8, K.REQUESTED_CALLBACK: 8, K.COMPARING_OTHERS: -4,
    K.NEEDS_FAMILY_APPROVAL: -8, K.NON_COMMITTAL: -12, K.EXPLICIT_DISINTEREST: -45,
}

_NEG_NEAR = re.compile(r"\b(?:nahi|nahin|nhi|not|no|never|dont|don't|won't|cannot|can't|mat)\b|नहीं|नही|मत", re.IGNORECASE)
_I = re.IGNORECASE
_PATTERNS: dict[SignalKind, list[re.Pattern]] = {k: [re.compile(p, _I) for p in ps] for k, ps in {
    K.ASKED_ABOUT_FEES: [r"\b(?:fees?|fee structure|kitna lagega|kitne ka hai|cost|price)\b[^.?!]{0,40}\b(?:kitn[aie]|how much|what)\b",
                         r"\bhow much (?:is|are|does)\b[^.?!]{0,30}\b(?:fees?|cost|programme|program|course)\b",
                         r"\b(?:fees?|fee)\s+(?:kitn[aie]|kya)\b", r"फीस\s+(?:कितनी|क्या)", r"कितना\s+(?:लगेगा|खर्च)"],
    K.ASKED_ABOUT_DEADLINE: [r"\blast date\b", r"\bdeadline\b", r"\bapplication (?:kab|date)\b", r"\bkab tak (?:apply|form|admission)\b",
                             r"\bwhen (?:does|do|is)\b[^.?!]{0,30}\b(?:apply|application|intake|close)", r"आखिरी तारीख", r"आवेदन.{0,10}कब"],
    K.ASKED_NEXT_STEPS: [r"\bhow (?:do|can) i (?:apply|enrol|enroll|join|register)\b", r"\bnext steps?\b", r"\bwhat(?:'s| is) the process\b",
                         r"\b(?:kaise|kese) (?:apply|join|register|admission)\b", r"\baage kya karna\b", r"\badmission process\b",
                         r"\bform (?:kahan|kahaan|kaise)\b", r"\bsend (?:me )?(?:the )?(?:link|form|details)\b", r"\bform bhej\w*", r"कैसे (?:अप्लाई|जॉइन|आवेदन)", r"(?:आवेदन|अप्लाई|एडमिशन|दाखिला)\s+कैसे",
                         r"आगे क्या करना"],
    K.COMPARING_OTHERS: [r"(?<!joined )(?<!enrolled in )(?<!joined in )\b(?:other|another|doosre|dusre) (?:college|colleges|universit\w+|programmes?|programs?|institutes?)\b",
                         r"\bcompar\w+", r"\b(?:isb|iim\w*|xlri|nmims|upgrad|great learning)\b", r"दूसरे (?:कॉलेज|संस्थान)"],
    K.NEEDS_FAMILY_APPROVAL: [r"\bghar (?:pe|par|mein|me) (?:puch|baat|discuss)\w*", r"\b(?:parents?|papa|mummy|mom|dad|family|wife|husband)\b[^.?!]{0,30}\b(?:se|ko|with)\b[^.?!]{0,20}\b(?:puch|baat|discuss|ask|talk|consult)\w*",
                              r"\b(?:discuss|talk|check|consult)\b[^.?!]{0,20}\b(?:with )?(?:my )?(?:family|parents?|wife|husband)\b",
                              r"घर (?:पे|पर|में) (?:पूछ|बात)\w*", r"(?:पापा|मम्मी|माता-पिता|परिवार) से (?:पूछ|बात)\w*"],
    K.NON_COMMITTAL: [r"\b(?:i(?:'ll| will)|let me|need to) think\b", r"\bsoch(?:na|ke|unga|ungi)\b", r"\bbaad (?:mein|me) (?:bata|baat|call|dekh)\w*",
                      r"\bwill (?:let you know|get back)\b", r"\bnot sure\b", r"\bpata nahi\b", r"सोच(?:ना|कर|ूँगा|ूंगा|ूँगी)", r"बाद में (?:बताता|बताती|बात)"],
    K.EXPLICIT_COMMITMENT: [r"\bi (?:want|would like|wish) to (?:enrol|enroll|join|take admission|apply)\b", r"\bi(?:'ll| will) (?:join|enrol|enroll|apply|pay|register)\b",
                            r"\bmain (?:join|admission|enrol|register|apply) (?:kar(?:ta|ti|unga|ungi)|lunga|lungi|lena)\b", r"\badmission (?:lena|leni) hai\b",
                            r"\b(?:register|enrol|enroll|admission) kar (?:do|dijiye|dena)\b", r"\bpayment (?:link|kar)\w*", r"\bready to (?:join|enrol|enroll|pay)\b",
                            r"मुझे (?:एडमिशन|दाखिला) (?:लेना|चाहिए)", r"मैं (?:जॉइन|अप्लाई) (?:करूँगा|करूंगा|करूँगी|करूंगी)"],
    K.EXPLICIT_DISINTEREST: [r"\bnot interested\b", r"\binterest(?:ed)? nahi\b", r"\bdon'?t (?:call|contact)\b", r"\bstop (?:calling|messaging)\b",
                             r"\b(?:call|message) mat (?:karo|karna|kijiye)\b", r"\bmujhe nahi chahiye\b", r"\brehne do\b", r"\bno,? thanks?\b",
                             r"\bremove (?:me|my number)\b", r"रुचि नहीं", r"इंटरेस्टेड नहीं", r"नहीं चाहिए", r"कॉल मत"],
    K.REQUESTED_CALLBACK: [r"\bcall (?:me )?(?:back|tomorrow|later|again|next week)\b", r"\b(?:kal|parso|baad mein) (?:call|phone) (?:karo|karna|kijiye)\b",
                           r"\bphone karna\b", r"\bcall karo\b", r"कल (?:कॉल|फोन) (?:करो|कीजिए|करना)", r"वापस कॉल"],
}.items()}
PATTERNS = _PATTERNS  # shared with the objection detector (one Hinglish lexicon for family/comparison/hesitation)
_OWN_MONEY = re.compile(r"\b(?:khud|myself|my own|apne aap)\b[^.?!]{0,25}\b(?:pay|afford|decide|karunga|karungi|dunga|dungi)\b|\bmera decision\b|मैं खुद", _I)
_NEGATION_SENSITIVE = {K.EXPLICIT_COMMITMENT, K.ASKED_NEXT_STEPS, K.REQUESTED_CALLBACK, K.ASKED_ABOUT_DEADLINE}
_MIN_PARENT_WORDS = 8
_MAX_Q = 120


def _quote(text: str, m: re.Match) -> str:
    s, e = m.span()
    return text[s:e].strip()[:_MAX_Q]


def _negated_nearby(text: str, m: re.Match) -> bool:
    after = text[m.end():m.end() + 25]
    before = text[max(0, m.start() - 12):m.start()]
    return bool(_NEG_NEAR.search(after) or _NEG_NEAR.search(before))


def rule_signals(tr: Transcript, extracted: ExtractorOutput | None = None) -> list[Signal]:
    found: dict[SignalKind, Signal] = {}

    def add(kind: SignalKind, turn_id: int, quote: str, conf: float) -> None:
        if kind not in found and quote:
            found[kind] = Signal(kind=kind, polarity=POLARITY[kind], confidence=conf,
                                 evidence=[Evidence(turn_id=turn_id, quote=quote[:500])])

    for t in tr.turns:
        if t.speaker not in PROSPECT_SPEAKERS:
            continue
        for kind, pats in _PATTERNS.items():
            if kind in found:
                continue
            for p in pats:
                m = p.search(t.text)
                if not m:
                    continue
                if kind in _NEGATION_SENSITIVE and _negated_nearby(t.text, m):
                    continue  # "join nahi karunga" must not read as commitment
                add(kind, t.id, _quote(t.text, m), 0.75)
                break
        if K.DECISION_MAKER_PRESENT not in found:
            m = _OWN_MONEY.search(t.text)
            if m:
                add(K.DECISION_MAKER_PRESENT, t.id, _quote(t.text, m), 0.7)
            elif t.speaker is Speaker.PARENT and len(t.text.split()) >= _MIN_PARENT_WORDS:
                add(K.DECISION_MAKER_PRESENT, t.id, " ".join(t.text.split()[:12]), 0.6)
    if extracted is not None:
        for field, kind in (("budget", K.SHARED_BUDGET), ("timeline", K.SHARED_TIMELINE)):
            f = getattr(extracted, field)
            if f.status is FieldStatus.FOUND and f.evidence and kind not in found:
                found[kind] = Signal(kind=kind, polarity=POLARITY[kind], confidence=min(0.9, max(0.5, f.confidence)),
                                     evidence=f.evidence[:1])
    return list(found.values())


def quote_supports(kind: SignalKind, quote: str) -> bool:
    """Lexical support: does this quote say what the signal kind claims? Kinds with no lexicon can't be supported."""
    return any(p.search(quote) for p in _PATTERNS.get(kind, ()))


def verify_model_signals(proposed: list[Signal], tr: Transcript, warnings: list[str], *,
                         allow_unsupported: bool = False) -> list[Signal]:
    """Keep only model signals whose quote exists in a prospect turn AND lexically supports the claimed kind.

    A real quote is not enough: a hostile or sloppy model can attach a true quote to a false claim (eval: `hallucinating`).
    `allow_unsupported=True` is the knob for live evals that measure whether model paraphrase recall is worth the risk.
    Polarity is forced to canonical.
    """
    from app.agents.extractor.hinglish import looks_like_injection
    out: list[Signal] = []
    for s in proposed:
        ev, fuzzy = [], False
        for e in s.evidence:
            r = check_evidence(tr, e, require_prospect=True)
            if r.match is MatchKind.FAILED or not r.speaker_ok:
                warnings.append(f"{s.kind.value}: dropped evidence turn {e.turn_id} ({r.reason or 'not prospect speech'})")
            elif looks_like_injection(e.quote):
                warnings.append(f"{s.kind.value}: quote looks like an instruction, dropped")
            else:
                ev.append(e)
                fuzzy |= r.match is MatchKind.FUZZY
        if not ev:
            continue
        if not allow_unsupported:
            ev = [e for e in ev if quote_supports(s.kind, e.quote)]
            if not ev:
                warnings.append(f"{s.kind.value}: model claim not supported by its quote, dropped")
                continue
        if s.polarity is not POLARITY[s.kind]:
            warnings.append(f"{s.kind.value}: polarity corrected to {POLARITY[s.kind].value}")
        conf = min(s.confidence, 0.6 if fuzzy else 0.7)  # model-only signals never outrank verified rule hits
        out.append(Signal(kind=s.kind, polarity=POLARITY[s.kind], evidence=ev[:3], confidence=conf))
    return out


def merge(rule: list[Signal], model: list[Signal]) -> list[Signal]:
    by: dict[SignalKind, Signal] = {s.kind: s for s in rule}
    for s in model:
        cur = by.get(s.kind)
        if cur is None:
            by[s.kind] = s
        elif s.confidence > cur.confidence:
            by[s.kind] = cur.model_copy(update={"confidence": s.confidence})  # agreement: keep rule quote, take higher confidence
    return list(by.values())


def call_score(signals: list[Signal]) -> int:
    total = 50.0 + sum(WEIGHTS[s.kind] * s.confidence / 0.75 for s in signals)  # 0.75 = rule confidence: full weight
    return max(0, min(100, round(total)))

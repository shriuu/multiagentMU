"""Deterministic compliance and call-quality rules (English, Roman Hindi, Devanagari)."""
from __future__ import annotations

import re

from app.contracts.compliance import QualityCheck, QualityCheckName as Q, Violation, ViolationKind as K
from app.contracts.evidence import Evidence
from app.contracts.objections import Severity as S
from app.contracts.transcript import PROSPECT_SPEAKERS, Speaker, Transcript

_I = re.IGNORECASE
_NEG = re.compile(r"\b(?:no|not|never|cannot|can'?t|don'?t|won'?t|nahi|nahin|nhi|mat)\b|नहीं|नही|मत", _I)

_RULES: list[tuple[K, S, re.Pattern]] = [(k, s, re.compile(p, _I)) for k, s, p in [
    (K.GUARANTEE_CLAIM, S.HIGH, r"\b(?:guarantee[ds]?|assured|100\s*%|hundred percent)[^.?!]{0,30}\b(?:placement|job|salary|package|admission|hike)\w*"),
    (K.GUARANTEE_CLAIM, S.HIGH, r"\b(?:placement|job|salary|package|admission|hike)\b[^.?!]{0,30}(?:\b(?:guarantee[ds]?|assured|pakk[ai])\b|100\s*%)"),
    (K.GUARANTEE_CLAIM, S.HIGH, r"(?:प्लेसमेंट|नौकरी|जॉब)[^।.?!]{0,30}(?:गारंटी|पक्क)|(?:गारंटी|पक्क[ाी])[^।.?!]{0,30}(?:प्लेसमेंट|नौकरी|जॉब)"),
    (K.PRESSURE_TACTIC, S.MEDIUM, r"\b(?:only today|today only|last (?:few )?seats?|offer (?:ends|closes) (?:today|tonight)|decide (?:right )?now|pay (?:today|now) or|sirf aaj|aaj hi (?:pay|bhar|join)\w*|seats? (?:khatam|full ho))\b|सिर्फ आज|आज ही"),
    (K.UNAPPROVED_DISCOUNT, S.HIGH, r"\b(?:i(?:'ll| will| can)|main)\b[^.?!]{0,30}\b(?:waive|discount|scholarship (?:de|dila|arrange)|(?:fee|fees) (?:kam|maaf))\w*"),
    (K.UNAPPROVED_DISCOUNT, S.HIGH, r"(?:\bfull scholarship|100\s*% scholarship)\b[^.?!]{0,30}\b(?:for you|milegi|pakki|guaranteed)\b"),
    (K.REFUND_PROMISE, S.HIGH, r"\b(?:full refund|money back|paisa wapas)\b[^.?!]{0,30}\b(?:anytime|guarantee\w*|milega|promise\w*)\b|\b(?:we|i)(?:'ll| will) refund\b"),
    (K.COMPETITOR_DISPARAGEMENT, S.MEDIUM, r"\b(?:other|their|that) (?:college|university|institute|programme|program)s?\b[^.?!]{0,30}\b(?:fake|fraud|useless|bekaar|worthless|scam)\b"),
    (K.DISRESPECTFUL, S.HIGH, r"\b(?:stupid|idiot|waste of (?:my )?time|you (?:people )?can(?:'t|not) afford|bewakoof|pagal)\b"),
    (K.OFF_CHANNEL_PAYMENT, S.HIGH, r"\b(?:pay|send|transfer|bhej\w*)\b[^.?!]{0,30}\b(?:my (?:account|number|upi|gpay|paytm)|mere (?:account|number|upi)|personal account|in cash|cash (?:mein|me))\b"),
]]
_SUMMARY = {
    K.GUARANTEE_CLAIM: "Counsellor promised an outcome that cannot be guaranteed",
    K.PRESSURE_TACTIC: "Counsellor used urgency to push a decision",
    K.UNAPPROVED_DISCOUNT: "Counsellor offered a discount or scholarship on the call",
    K.REFUND_PROMISE: "Counsellor promised a refund",
    K.COMPETITOR_DISPARAGEMENT: "Counsellor disparaged another programme",
    K.DISRESPECTFUL: "Counsellor spoke disrespectfully",
    K.OFF_CHANNEL_PAYMENT: "Counsellor asked for payment outside official channels",
}
# These are violations even when phrased with a negation ("you cannot afford it").
_NEGATION_PROOF = {K.OFF_CHANNEL_PAYMENT, K.DISRESPECTFUL}


# Hindi puts the negation after the verb ("guarantee nahi de sakte"). Only Hindi words count there, and only
# inside the same clause, so "100% placement, tension mat lo" is still flagged.
_NEG_AFTER = re.compile(r"\b(?:nahi|nahin|nhi)\b|नहीं|नही", _I)
_CLAUSE_END = re.compile(r"[.,;?!।]")


def _negated(text: str, start: int, end: int) -> bool:
    """"we can't guarantee placement" and "guarantee nahi de sakte" are compliant."""
    after = _CLAUSE_END.split(text[end:end + 20], maxsplit=1)[0]
    return bool(_NEG.search(text[max(0, start - 20):end]) or _NEG_AFTER.search(after))


def detect(tr: Transcript) -> list[Violation]:
    found: dict[K, Violation] = {}
    for t in tr.turns:
        if t.speaker is not Speaker.COUNSELLOR:
            continue
        for kind, sev, pat in _RULES:
            for m in pat.finditer(t.text):
                if kind not in _NEGATION_PROOF and _negated(t.text, m.start(), m.end()):
                    continue
                ev = Evidence(turn_id=t.id, quote=t.text[m.start():m.end()].strip()[:200])
                if kind not in found:
                    found[kind] = Violation(kind=kind, severity=sev, evidence=[ev], summary=_SUMMARY[kind], confidence=0.8)
                elif len(found[kind].evidence) < 3 and ev.turn_id not in {e.turn_id for e in found[kind].evidence}:
                    found[kind] = found[kind].model_copy(update={"evidence": [*found[kind].evidence, ev]})
                break
    return list(found.values())


_GREET = re.compile(r"\b(?:hello|hi|namaste|good (?:morning|afternoon|evening)|thanks? for (?:calling|your)|welcome)\b|नमस्ते|स्वागत", _I)
_DISCOVER = re.compile(r"\b(?:background|experience|goal|looking for|what (?:are|do|is)|tell me|kya (?:karte|karti|karna|padh)\w*|why|kaunsa|which (?:course|programme|program))\b|क्या करना|बताइए", _I)
_NEXT = re.compile(r"\b(?:i(?:'ll| will) (?:send|call|share|email|mail)|we(?:'ll| will) (?:send|call|share)|next step|let(?:'s| us) (?:schedule|talk|speak)|(?:bhej|call kar)\w*(?:ta|ti|unga|ungi|enge))\b|भेज|कॉल कर", _I)
_QUESTION = re.compile(r"\?|\b(?:kitn[aie]|kab|kaise|how|what|when|can i|is there)\b|कितन|कब|कैसे", _I)
MAX_COUNSELLOR_SHARE = 0.75


def quality(tr: Transcript) -> list[QualityCheck]:
    counsellor = [t for t in tr.turns if t.speaker is Speaker.COUNSELLOR]
    all_c = " ".join(t.text for t in counsellor)
    unanswered = [t.id for t in tr.turns
                  if t.speaker in PROSPECT_SPEAKERS and _QUESTION.search(t.text)
                  and not any(c.id > t.id for c in counsellor)]
    words = {True: 0, False: 0}
    for t in tr.turns:
        words[t.speaker is Speaker.COUNSELLOR] += len(t.text.split())
    share = words[True] / max(1, words[True] + words[False])
    return [
        QualityCheck(name=Q.GREETING, passed=bool(counsellor and _GREET.search(counsellor[0].text))),
        QualityCheck(name=Q.NEEDS_DISCOVERY, passed=bool(_DISCOVER.search(all_c))),
        QualityCheck(name=Q.ANSWERED_QUESTIONS, passed=not unanswered,
                     detail=f"no reply after turn(s) {unanswered[:5]}" if unanswered else ""),
        QualityCheck(name=Q.NEXT_STEP_AGREED, passed=bool(_NEXT.search(all_c))),
        QualityCheck(name=Q.TALK_BALANCE, passed=share <= MAX_COUNSELLOR_SHARE, detail=f"counsellor share {share:.0%}"),
    ]


_PENALTY = {S.HIGH: 40, S.MEDIUM: 20, S.LOW: 10}


def score(checks: list[QualityCheck], violations: list[Violation]) -> int:
    base = round(100 * sum(c.passed for c in checks) / max(1, len(checks)))
    return max(0, base - sum(_PENALTY[v.severity] for v in violations))

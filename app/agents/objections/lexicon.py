"""Objection lexicon (Roman Hindi, Devanagari, English) and rule-based detector.

Runs on PROSPECT turns only: a counsellor naming a concern ("many students find the fee high")
is not the prospect's objection. Patterns run on original text so every quote is a substring.

Each rule = (category, explicit, severity, pattern, guard). `explicit` means directly stated
("bahut mehnga hai"); non-explicit means indirect (a question, a hedge, repeated asking).
`guard` rules skip when a negation sits right next to the match ("mehnga nahi hai").
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.contracts.evidence import Evidence
from app.contracts.objections import Category as C, Escalation, Objection, Severity as S
from app.contracts.transcript import PROSPECT_SPEAKERS, Transcript
from app.agents.scorer.signals import PATTERNS as SCORER_PATTERNS
from app.contracts.scoring import SignalKind

_I = re.IGNORECASE
_NEG = re.compile(r"\b(?:nahi|nahin|nhi|not|no|never|kam|less|cheap|sasta|affordable)\b|नहीं|नही|कम|सस्ता", _I)


@dataclass(frozen=True)
class Rule:
    category: C
    explicit: bool
    severity: S
    pattern: re.Pattern
    guard: bool = False


def R(cat, explicit, sev, pat, guard=False):
    return Rule(cat, explicit, sev, re.compile(pat, _I), guard)


RULES: list[Rule] = [
    # fees
    R(C.FEES, True, S.HIGH, r"\b(?:can(?:'|no)?t|cannot|won'?t|unable to)\s+afford\b"),
    R(C.FEES, True, S.HIGH, r"\bafford\s+(?:nahi|nahin|nhi)\b|\bbudget\s+(?:se\s+(?:bahar|zyada|upar|jyada)|nahi|nahin|exceed\w*)\b|\bpaise\s+(?:nahi|nahin|kam)\b|\bbahut\s+kam\s+budget\b"),
    R(C.FEES, True, S.MEDIUM, r"\b(?:too|very|bahut|kaafi|itna|itni|zyada|jyada)\s+(?:expensive|costly|mehng[ai]|high)\b", True),
    R(C.FEES, True, S.MEDIUM, r"\b(?:mehng[ai]|costly|expensive|pricey)\b", True),
    R(C.FEES, True, S.MEDIUM, r"\b(?:fees?|cost|price)\b[^.?!]{0,25}\b(?:zyada|jyada|high|bahut|kaafi|too much|more)\b", True),
    R(C.FEES, True, S.MEDIUM, r"महंगा|महँगा|फीस\s+(?:बहुत\s+)?(?:ज्यादा|ज़्यादा)|बजट\s+(?:नहीं|से बाहर)|बहुत\s+ज्यादा"),
    # scholarship / loan (info seeking unless pressing)
    R(C.SCHOLARSHIP_OR_LOAN, False, S.LOW, r"\b(?:scholarships?|loans?|emi|instal?lments?|discounts?|financing|concession|waiver)\b|स्कॉलरशिप|लोन|छूट|किस्त"),
    R(C.SCHOLARSHIP_OR_LOAN, False, S.MEDIUM, r"\b(?:loan|scholarship|emi|discount)\b[^.?!]{0,20}\b(?:chahiye|zaroori|required|need|without)\b|\bwithout\s+(?:a\s+)?(?:loan|emi)\b"),
    # placements / return
    R(C.PLACEMENTS_AND_RETURN, False, S.MEDIUM, r"\b(?:roi|return on investment|worth it|worth the (?:money|fees?|cost)|paisa vasool|salary hike|job guarantee|placement guarantee)\b"),
    R(C.PLACEMENTS_AND_RETURN, False, S.LOW, r"\bplacements?\b[^.?!]{0,30}\b(?:guarantee|assured|pakka|record|percentage|kitn[ae]|how many|real|actual)\b|प्लेसमेंट"),
    R(C.PLACEMENTS_AND_RETURN, True, S.MEDIUM, r"\bplacements?\b[^.?!]{0,20}\b(?:nahi|not|poor|bad|weak)\b|\bno placements?\b"),
    R(C.PLACEMENTS_AND_RETURN, False, S.LOW, r"\bplacements?\b[^.?!]{0,20}\b(?:kaisa|kaise|kaisi|kya|how)\b|\b(?:average|avg)\s+package\b|प्लेसमेंट\s+कैसा"),
    # eligibility
    R(C.ELIGIBILITY, False, S.MEDIUM, r"\b(?:am i eligible|eligib\w+|criteria|backlogs?|gap year|age limit)\b|\b(?:work experience|experience)\s+(?:nahi|nahin|nhi)\b|\bno (?:work )?experience\b|\b(?:marks?|percentage)\s+(?:kam|low)\b"),
    # time commitment
    R(C.TIME_COMMITMENT, True, S.MEDIUM, r"\b(?:time|samay)\s+(?:nahi|nahin|nhi)\b|\bno time\b|\btoo busy\b|समय\s+नहीं|वक्त\s+नहीं"),
    R(C.TIME_COMMITMENT, False, S.LOW, r"\btime\s+(?:kaise\s+)?manage\b|\bjob\s+(?:bhi\s+)?kar(?:ta|ti|te)\b[^.?!]{0,30}\b(?:time|manage|mushkil)\b|\bmanage\s+(?:kaise|hoga)\b"),
    R(C.FEES, True, S.MEDIUM, r"\b(?:a bit|bit|little|quite|bit too)\s+(?:high|steep|much)\b[^.?!]{0,15}\b(?:for me|for us)\b|\bseems?\s+(?:a bit\s+)?(?:high|steep)\b", True),
    R(C.TIME_COMMITMENT, False, S.LOW, r"\b(?:job ke saath|with (?:my )?(?:full[- ]time )?job|working professional|weekend (?:classes|batch)|part[- ]?time|how many hours|hours per week|kitna time|class timings?)\b"),
    # relocation
    R(C.RELOCATION, False, S.MEDIUM, r"\b(?:relocat\w+|shift (?:hona|karna)|city (?:se )?bahar|hostel|campus (?:mein|me|me jana)|move to|(?:delhi|mumbai|bangalore|bengaluru|pune|gurgaon|hyderabad|chennai) (?:jana|aana|shift))\b|शिफ्ट"),
    # credibility
    R(C.CREDIBILITY, False, S.MEDIUM, r"\b(?:is (?:it|this|the (?:degree|programme|program|course)) (?:recogni[sz]ed|valid|genuine|legit|approved|accredited)|ugc|aicte|naac|accredit\w*|recogni[sz]ed|reviews?|reputation|genuine hai|legit hai)\b"),
    R(C.CREDIBILITY, True, S.HIGH, r"\b(?:scam|fake|bharosa nahi|don'?t trust|not trust|trust nahi)\b|भरोसा\s+नहीं"),
    # career fit
    R(C.CAREER_FIT, False, S.MEDIUM, r"\b(?:career (?:switch|change|fit)|will (?:it|this) help (?:me|my career)|mera field alag|different field|kaam aayega|fayda hoga|useful hoga)\b|काम आएगा|फायदा होगा"),
    R(C.CAREER_FIT, False, S.MEDIUM, r"\bnot sure (?:if|whether)\b[^.?!]{0,40}\b(?:suit|fit|right for me|help)\b"),
]

# family approval, comparison and hesitation reuse the scorer's lexicon (one source of truth)
REUSED = [
    (C.FAMILY_APPROVAL, False, S.MEDIUM, SignalKind.NEEDS_FAMILY_APPROVAL),
    (C.COMPARING_PROGRAMMES, False, S.MEDIUM, SignalKind.COMPARING_OTHERS),
    (C.OTHER, False, S.LOW, SignalKind.NON_COMMITTAL),  # unexplained hesitation: indirect, needs a counsellor to ask why
]
for cat, explicit, sev, kind in REUSED:
    RULES += [Rule(cat, explicit, sev, p) for p in SCORER_PATTERNS[kind]]

ESCALATIONS: list[tuple[Escalation, C, re.Pattern]] = [
    (Escalation.REFUND, C.FEES, re.compile(r"\brefund\w*\b|\bmoney back\b|\bpaisa wapas\b|\bpaise wapas\b|पैसे वापस|रिफंड", _I)),
    (Escalation.COMPLAINT, C.CREDIBILITY, re.compile(
        r"\bcomplain\w*\b|\bcheat(?:ed|ing)?\b|\bdhoka\b|\bdhokha\b|\bmislead\w*\b|\bfalse (?:promise|claim)s?\b|\blied to me\b|\bjhooth\b|\bshikayat\b|\bfraud\b|शिकायत|धोखा|झूठ", _I)),
    (Escalation.DISTRESS, C.OTHER, re.compile(
        r"\bsuicid\w*\b|\bend my life\b|\bkill myself\b|\bwant to die\b|\bhopeless\b|\bcan'?t (?:cope|take (?:it|this) anymore)\b|\bdepress(?:ed|ion)\b|\bpanic attacks?\b|\bbreakdown\b|"
        r"\bmarna chah\w+\b|\bjeena nahi\b|\btension (?:mein|me) hoon\b|\b(?:very|too|bahut) stress(?:ed)?\b|आत्महत्या|मरना चाहत|जीना नहीं|डिप्रेशन|तनाव में", _I)),
]
_POLICY_Q = re.compile(r"\brefund policy\b|\bpolicy (?:on|for) refunds?\b|\brefund (?:milega|hota|possible)\b", _I)
_MAX_Q = 120
_SEV_ORDER = {S.LOW: 0, S.MEDIUM: 1, S.HIGH: 2}
_FEE_Q = SCORER_PATTERNS[SignalKind.ASKED_ABOUT_FEES]


def _quote(text: str, m: re.Match) -> str:
    return text[m.start():m.end()].strip()[:_MAX_Q]


def _negated(text: str, m: re.Match) -> bool:
    return bool(_NEG.search(text[max(0, m.start() - 12):m.start()]) or _NEG.search(text[m.end():m.end() + 14]))


def detect(tr: Transcript) -> list[Objection]:
    """Rule detection: one Objection per category (strongest, up to 3 quotes from different turns),
    plus one separate Objection per escalation type so a refund request never hides inside a fee objection."""
    best: dict[C, Objection] = {}
    escalated: dict[Escalation, Objection] = {}

    def put(cat: C, explicit: bool, sev: S, turn_id: int, quote: str, conf: float) -> None:
        if not quote:
            return
        ev = Evidence(turn_id=turn_id, quote=quote[:500])
        cur = best.get(cat)
        if cur is None:
            best[cat] = Objection(category=cat, explicit=explicit, severity=sev, evidence=[ev], summary=_summary(cat, explicit), confidence=conf)
            return
        evs = cur.evidence if any(e.turn_id == turn_id for e in cur.evidence) else cur.evidence + [ev]  # one quote per turn
        best[cat] = cur.model_copy(update={
            "evidence": evs[:3], "explicit": cur.explicit or explicit,
            "severity": sev if _SEV_ORDER[sev] > _SEV_ORDER[cur.severity] else cur.severity,
            "confidence": max(cur.confidence, conf)})

    fee_turns: list[tuple[int, str]] = []
    for t in tr.turns:
        if t.speaker not in PROSPECT_SPEAKERS:
            continue
        for rule in RULES:
            for m in rule.pattern.finditer(t.text):
                if rule.guard and _negated(t.text, m):
                    continue
                put(rule.category, rule.explicit, rule.severity, t.id, _quote(t.text, m), 0.75 if rule.explicit else 0.65)
                break
        for esc, cat, pat in ESCALATIONS:
            m = pat.search(t.text)
            if m and esc not in escalated:
                policy = esc is Escalation.REFUND and _POLICY_Q.search(t.text)
                escalated[esc] = Objection(category=cat, explicit=True, severity=S.MEDIUM if policy else S.HIGH,
                                           evidence=[Evidence(turn_id=t.id, quote=_quote(t.text, m))], escalation=esc, confidence=0.8,
                                           summary=f"Prospect raised a {esc.value}: a counsellor must handle this")
        for p in _FEE_Q:
            m = p.search(t.text)
            if m:
                fee_turns.append((t.id, _quote(t.text, m)))
                break
    if len(fee_turns) >= 2 and C.FEES not in best:  # asked about fees again and again: indirect price sensitivity
        best[C.FEES] = Objection(category=C.FEES, explicit=False, severity=S.MEDIUM, confidence=0.6, summary=_summary(C.FEES, False),
                                 evidence=[Evidence(turn_id=i, quote=q) for i, q in fee_turns[:3]])
    return list(best.values()) + list(escalated.values())


def _summary(cat: C, explicit: bool) -> str:
    how = "stated" if explicit else "hinted at"
    return f"Prospect {how} a concern about {cat.value.replace('_', ' ')}"

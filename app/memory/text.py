"""Text for semantic retrieval, with a Hinglish canonical form.

Production should use a multilingual embedding model (it handles Hindi/English natively). The canonical form
below helps any embedder and makes the deterministic fake embedder useful in tests: spelling variants collapse
("nahi/nahin/nhi/नहीं" -> "nahi") and common Devanagari words map to their Roman form.
"""
from __future__ import annotations

from app.contracts.evidence import normalise
from app.contracts.transcript import PROSPECT_SPEAKERS, Transcript

CANON: dict[str, str] = {}
for _canon, _variants in {
    "nahi": "nahi nahin nhi nai नहीं नही", "fees": "fee fees phees फीस फ़ीस", "mehnga": "mehnga mehngi mehengi mahnga महंगा महँगा",
    "loan": "loan loans emi लोन", "ghar": "ghar घर", "puchna": "puchna puchhna poochna पूछना", "padega": "padega padegi पड़ेगा",
    "paisa": "paisa paise पैसा पैसे", "lakh": "lakh lakhs lac lacs लाख", "scholarship": "scholarship scholarships स्कॉलरशिप",
    "placement": "placement placements प्लेसमेंट", "job": "job नौकरी जॉब", "time": "time samay वक्त समय", "budget": "budget बजट",
    "college": "college colleges कॉलेज", "family": "family parents mummy papa परिवार", "sochna": "sochna sochenge सोचना",
    "zyada": "zyada jyada ज्यादा ज़्यादा", "chahiye": "chahiye chahie चाहिए चाहिये", "bahut": "bahut bohot बहुत", "hai": "hai है", "kya": "kya क्या", "mujhe": "mujhe मुझे", "refund": "refund रिफंड", "career": "career करियर", "admission": "admission एडमिशन दाखिला",
}.items():
    for _v in _variants.split():
        CANON[normalise(_v)] = _canon

_MAX_CHARS = 1500


def canon(text: str) -> str:
    return " ".join(CANON.get(w, w) for w in normalise(text).split())


def episode_text(tr: Transcript, categories: list[str] | None = None) -> str:
    """What gets embedded for a call: the prospect's own words (the counsellor's pitch is noise) plus category tags."""
    said = " ".join(t.text for t in tr.turns if t.speaker in PROSPECT_SPEAKERS)
    tags = " ".join(f"objection_{c}" for c in (categories or []))
    return f"{canon(said)[:_MAX_CHARS - len(tags) - 1]} {tags}".strip()  # tags added after canon(): it would split on "_"


def episode_summary(tr: Transcript, limit: int = 240) -> str:
    """Short masked excerpt shown to counsellors for same-lead recall; never returned for cross-lead hits."""
    said = " | ".join(t.text for t in tr.turns if t.speaker in PROSPECT_SPEAKERS)
    return said[:limit]

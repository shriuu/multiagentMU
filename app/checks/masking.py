"""PII masking for text that arrives unmasked (speech-to-text output).

Regex only: emails, phone and ID numbers (typed or spoken digit by digit) and self-introduced names.
It will miss names mentioned in other ways, so this is a floor, not a guarantee.
"""
from __future__ import annotations

import re

_DIGIT_WORD = (r"(?:zero|one|two|three|four|five|six|seven|eight|nine|oh|shunya|ek|do|teen|chaar|char|paanch|panch|"
               r"chhe|che|saat|aath|nau|शून्य|एक|दो|तीन|चार|पांच|पाँच|छह|सात|आठ|नौ)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_SPOKEN_EMAIL = re.compile(r"\b[\w.]+\s+at\s+(?:the rate\s+)?[\w-]+\s+dot\s+(?:com|in|org|edu)\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<!\w)\+?\d(?:[\s-]?\d){8,17}(?!\w)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SPOKEN_NUMBER = re.compile(rf"(?<!\w)(?:{_DIGIT_WORD}[\s,-]+){{7,}}{_DIGIT_WORD}(?!\w)", re.IGNORECASE)
_NAME = re.compile(
    r"(?P<lead>(?i:\b(?:my name is|this is|mera naam|my son is|my daughter is)\b|मेरा नाम)\s+)"
    r"(?P<name>(?:[A-Z][a-z]+|[\u0900-\u097F]+)(?:\s+[A-Z][a-z]+)?)")


class Masker:
    """One per call, so the same value always gets the same tag."""

    def __init__(self):
        self._tags: dict[tuple[str, str], str] = {}

    def _tag(self, kind: str, value: str) -> str:
        key = (kind, re.sub(r"[\s-]", "", value).casefold())
        if key not in self._tags:
            self._tags[key] = f"<{kind}_{sum(k == kind for k, _ in self._tags) + 1}>"
        return self._tags[key]

    def mask(self, text: str) -> str:
        for kind, pat in (("EMAIL", _EMAIL), ("EMAIL", _SPOKEN_EMAIL), ("ID", _PAN), ("NUMBER", _NUMBER),
                          ("NUMBER", _SPOKEN_NUMBER)):
            text = pat.sub(lambda m, kind=kind: self._tag(kind, m.group()), text)
        return _NAME.sub(lambda m: m["lead"] + self._tag("PERSON", m["name"]), text)

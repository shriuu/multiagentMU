"""Pure, deterministic cleaning rules. No I/O, no model. Fast and fully testable.

Guarantee (property-tested): cleaning only ever DELETES or RE-JOINS words. It never
translates, paraphrases or invents text, so every later evidence quote still exists.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from app.contracts.cleaner import ChangeKind, CleanerInput
from app.contracts.transcript import MAX_TURN_CHARS, Speaker

FILLERS = frozenset({"um", "umm", "ummm", "uh", "uhh", "uhm", "er", "erm", "hmm", "hmmm", "hm", "mm", "mmm", "aah",
                     "उम", "उम्म", "उम्"})
_NOISE = re.compile(r"[\[\(<]\s*(?:noise|inaudible|crosstalk|cross-talk|unintelligible|unclear|silence|music|static)\b[^\]\)>]*[\]\)>]",
                    re.IGNORECASE)
_ZERO_WIDTH = re.compile("[\u200b\ufeff\u2060]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

ROLE_LABELS: dict[str, Speaker] = {}
for _spk, _words in {
    Speaker.COUNSELLOR: "counsellor counselor agent advisor adviser admissions rep representative executive",
    Speaker.STUDENT: "student caller candidate prospect applicant customer user lead",
    Speaker.PARENT: "parent mother father mom dad guardian mummy papa mother-in-law",
}.items():
    for _w in _words.split():
        ROLE_LABELS[_w] = _spk

_COUNSELLOR_CUES = re.compile(
    r"thank you for calling|thanks for calling|how can i help|how may i help|this is \w+ from|welcome to|"
    r"calling from|our (?:programme|program|course|admissions)|i(?:'ll| will) send you|let me explain|"
    r"aapka swagat|kaise madad|main .* se baat kar", re.IGNORECASE)
_PARENT_CUES = re.compile(
    r"my (?:son|daughter|child|ward)|mera (?:beta|beti|bacha|bachcha)|meri beti|mere (?:bete|bachche)|"
    r"(?:beta|beti|bete) ke liye|\bhamara (?:beta|beti)\b|मेरा बेटा|मेरी बेटी|मेरे बेटे", re.IGNORECASE)


@dataclass
class Draft:
    label: str  # normalised source label ("" when none)
    speaker: Speaker
    text: str
    unclear: bool = False
    start_ms: int | None = None
    end_ms: int | None = None
    events: list[tuple[ChangeKind, str]] = field(default_factory=list)


def _bare(tok: str) -> str:
    """Token without punctuation. Keeps combining marks (Devanagari virama is category Mn, not \\w)."""
    return "".join(c for c in tok if unicodedata.category(c)[0] not in "PSZC").casefold()


def clean_text(text: str) -> tuple[str, int, bool, bool]:
    """Returns (cleaned, fillers_removed, saw_noise_marker, normalised_changed)."""
    original = text
    text = _CONTROL.sub(" ", _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text)))
    noise = bool(_NOISE.search(text))
    text = _NOISE.sub(" ", text)
    kept, removed = [], 0
    for tok in text.split():
        if _bare(tok) in FILLERS:
            removed += 1
        else:
            kept.append(tok)
    cleaned = " ".join(kept)
    normalised = unicodedata.normalize("NFKC", original) != original or bool(_ZERO_WIDTH.search(original))
    return cleaned, removed, noise, normalised


def norm_label(label: str | None) -> str:
    return " ".join((label or "").split()).casefold()


def role_for_label(label: str) -> Speaker | None:
    """Explicit role labels only ("Counsellor", "Parent 2"). Diarisation ids ("SPEAKER_01") return None."""
    for word in re.split(r"[\s_:\-]+", label):
        if word in ROLE_LABELS:
            return ROLE_LABELS[word]
    return None


def build_drafts(inp: CleanerInput) -> list[Draft]:
    drafts: list[Draft] = []
    for seg in inp.segments:
        text, fillers, noise, normalised = clean_text(seg.text)
        label = norm_label(seg.speaker_label)
        events: list[tuple[ChangeKind, str]] = []
        if normalised:
            events.append((ChangeKind.NORMALISED, "unicode/zero-width normalised"))
        if fillers:
            events.append((ChangeKind.FILLER_REMOVED, f"{fillers} filler(s)"))
        if noise:
            events.append((ChangeKind.MARKED_UNCLEAR, "noise marker removed"))
        if not text:
            continue  # nothing left after cleaning: drop the turn
        role = role_for_label(label) if label else None
        drafts.append(Draft(label=label, speaker=role or Speaker.UNKNOWN, text=text, unclear=noise,
                            start_ms=seg.start_ms, end_ms=seg.end_ms, events=events))
    return drafts


def attribute_labels(drafts: list[Draft]) -> dict[str, tuple[Speaker, str]]:
    """Rule-based role for diarisation labels that have no explicit role. Returns label -> (speaker, reason).

    Only labels on UNKNOWN drafts are considered. Labels it cannot decide stay unknown (model step may help).
    """
    unresolved = [l for l in dict.fromkeys(d.label for d in drafts if d.speaker is Speaker.UNKNOWN and d.label)]
    if not unresolved:
        return {}
    text_by = {l: " ".join(d.text for d in drafts if d.label == l) for l in unresolved}
    c_score = {l: len(_COUNSELLOR_CUES.findall(t)) for l, t in text_by.items()}
    p_score = {l: len(_PARENT_CUES.findall(t)) for l, t in text_by.items()}
    out: dict[str, tuple[Speaker, str]] = {}
    counsellor = [l for l in unresolved if c_score[l] > 0 and c_score[l] > p_score[l]]
    for l in counsellor:
        out[l] = (Speaker.COUNSELLOR, f"counsellor cues={c_score[l]}")
    rest = [l for l in unresolved if l not in out]
    for l in rest:
        if p_score[l] > 0:
            out[l] = (Speaker.PARENT, f"parent cues={p_score[l]}")
    rest = [l for l in rest if l not in out]
    already_student = any(d.speaker is Speaker.STUDENT for d in drafts)
    if len(rest) == 1 and counsellor and not already_student:
        out[rest[0]] = (Speaker.STUDENT, "only remaining speaker beside counsellor")
    return out


def apply_label_roles(drafts: list[Draft], roles: dict[str, tuple[Speaker, str]]) -> None:
    for d in drafts:
        if d.speaker is Speaker.UNKNOWN and d.label in roles:
            spk, why = roles[d.label]
            d.speaker = spk
            d.events.append((ChangeKind.SPEAKER_RELABELLED, why))


def merge_and_split(drafts: list[Draft], max_gap_ms: int = 2000) -> list[Draft]:
    """Join consecutive turns from the same speaker+label, then split anything over MAX_TURN_CHARS."""
    merged: list[Draft] = []
    for d in drafts:
        prev = merged[-1] if merged else None
        gap_ok = prev is None or prev.end_ms is None or d.start_ms is None or d.start_ms - prev.end_ms <= max_gap_ms
        if prev and prev.speaker is d.speaker and prev.label == d.label and gap_ok:
            prev.text = f"{prev.text} {d.text}"
            prev.unclear |= d.unclear
            prev.end_ms = d.end_ms if d.end_ms is not None else prev.end_ms
            prev.events += d.events + [(ChangeKind.TURNS_MERGED, "same speaker consecutive")]
        else:
            merged.append(Draft(**{**d.__dict__, "events": list(d.events)}))
    out: list[Draft] = []
    for d in merged:
        if len(d.text) <= MAX_TURN_CHARS:
            out.append(d)
            continue
        rest, first = d.text, True
        while rest:
            if len(rest) <= MAX_TURN_CHARS:
                piece, rest = rest, ""
            else:
                cut = rest.rfind(" ", 0, MAX_TURN_CHARS)
                cut = cut if cut > 0 else MAX_TURN_CHARS
                piece, rest = rest[:cut], rest[cut:].lstrip()
            out.append(Draft(label=d.label, speaker=d.speaker, text=piece, unclear=d.unclear,
                             events=(d.events if first else []) + [(ChangeKind.TURN_SPLIT, "over max length")]))
            first = False
    return out


def usability(drafts: list[Draft]) -> str | None:
    """None when usable, else a counsellor-readable reason."""
    words = sum(len(d.text.split()) for d in drafts)
    prospect = any(d.speaker in (Speaker.STUDENT, Speaker.PARENT) for d in drafts)
    unknown = sum(d.speaker is Speaker.UNKNOWN for d in drafts)
    if len(drafts) < 2 or words < 15:
        return f"Call is too short to analyse ({len(drafts)} turns, {words} words). Please check the transcript."
    if not prospect and unknown == len(drafts):
        return "Could not tell who is speaking in any turn. Please provide speaker labels."
    return None

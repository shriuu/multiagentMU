"""Field-level precision/recall for extractor outputs against hand-labelled gold.

A prediction counts only when status is `found`. `ambiguous` and `not_mentioned` are
abstentions: they cost recall (if gold had a value) but never precision. That is the right
incentive: abstaining is safer than a confident wrong answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.contracts.evidence import normalise
from app.contracts.extractor import ExtractorOutput
from app.contracts.fields import FieldStatus

FIELDS = ("name", "course", "budget", "timeline", "background")


def canon_pred(f: str, out: ExtractorOutput):
    fld = getattr(out, f)
    if fld.status is not FieldStatus.FOUND or fld.value is None:
        return None
    v = fld.value
    if f == "name":
        return normalise(v.text)
    if f == "course":
        return normalise(v.name)
    if f == "budget":
        return (v.min_amount, v.max_amount)
    if f == "timeline":
        return normalise(v.stated)
    return (normalise(v.education) if v.education else None, v.years_experience)


def canon_gold(f: str, g):
    if g is None:
        return None
    if f in ("name", "course", "timeline"):
        return normalise(g)
    if f == "budget":
        return (g.get("min"), g.get("max"))
    return (normalise(g["education"]) if g.get("education") else None, g.get("years"))


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0


@dataclass
class Report:
    per_field: dict[str, Counts] = field(default_factory=lambda: {f: Counts() for f in FIELDS})
    errors: list[str] = field(default_factory=list)

    def add(self, call_id: str, out: ExtractorOutput, gold: dict) -> None:
        for f in FIELDS:
            p, g = canon_pred(f, out), canon_gold(f, gold.get(f))
            c = self.per_field[f]
            if p is not None and g is not None and p == g:
                c.tp += 1
            else:
                if p is not None:
                    c.fp += 1
                    self.errors.append(f"{call_id}.{f}: predicted {p!r}, gold {g!r}")
                if g is not None:
                    c.fn += 1
                    if p is None:
                        self.errors.append(f"{call_id}.{f}: missed {g!r}")

    def micro(self) -> Counts:
        t = Counts()
        for c in self.per_field.values():
            t.tp += c.tp; t.fp += c.fp; t.fn += c.fn
        return t

    def summary(self) -> str:
        lines = [f"{f:11s} P={c.precision:.2f} R={c.recall:.2f} (tp={c.tp} fp={c.fp} fn={c.fn})" for f, c in self.per_field.items()]
        m = self.micro()
        lines.append(f"{'micro':11s} P={m.precision:.2f} R={m.recall:.2f}")
        return "\n".join(lines)


def set_prf(pairs: list[tuple[set, set]]) -> tuple[float, float]:
    """Micro precision/recall over (predicted, gold) label sets, one pair per call. Empty sets are vacuously perfect."""
    tp = sum(len(p & g) for p, g in pairs)
    fp = sum(len(p - g) for p, g in pairs)
    fn = sum(len(g - p) for p, g in pairs)
    return (tp / (tp + fp) if tp + fp else 1.0), (tp / (tp + fn) if tp + fn else 1.0)

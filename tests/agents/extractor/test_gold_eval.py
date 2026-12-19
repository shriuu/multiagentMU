"""Golden-set eval for the extractor (rules-only path, deterministic, runs in CI).

The same Report is reused by the live-model eval later. NOTE: the 12 seed calls were used while
writing the rules, so these numbers are optimistic until a held-out set exists (design.md: hold back 5).
"""
import json
from pathlib import Path

import pytest

from app.agents.extractor import rules
from app.agents.extractor.verify import verify
from app.contracts import Transcript
from app.contracts.extractor import BudgetValue, ExtractorOutput, NameValue
from app.contracts.fields import Extracted, FieldStatus
from app.contracts.evidence import Evidence
from app.evals.metrics import Counts, Report

GOLD = json.loads((Path(__file__).parents[3] / "data" / "gold" / "extractor.json").read_text(encoding="utf-8"))["calls"]


def evaluate():
    r = Report()
    for c in GOLD:
        t = Transcript.from_text(c["id"], c["transcript"])
        r.add(c["id"], verify(rules.extract(t), t), c["gold"])
    return r


def test_gold_set_has_hinglish_and_trap_coverage():
    tags = {t for c in GOLD for t in c["tags"]}
    assert {"hinglish", "devanagari", "roman", "trap", "negation", "injection", "salary", "numerals", "parent"} <= tags


def test_rules_precision_and_recall_thresholds():
    r = evaluate()
    print("\n" + r.summary())
    m = r.micro()
    assert m.precision >= 0.95, "\n".join(r.errors)
    assert m.recall >= 0.85, "\n".join(r.errors)
    for f in ("budget", "timeline"):
        assert r.per_field[f].precision == 1.0, f  # never a confident wrong budget/timeline


def test_every_reported_quote_exists_in_transcript():
    from app.contracts.evidence import MatchKind, check_evidence
    for c in GOLD:
        t = Transcript.from_text(c["id"], c["transcript"])
        out = verify(rules.extract(t), t)
        for f in ("name", "course", "budget", "timeline", "background"):
            for ev in getattr(out, f).evidence:
                assert check_evidence(t, ev).match is not MatchKind.FAILED, (c["id"], f, ev)


def test_metrics_semantics():
    def out(**kw):
        return ExtractorOutput(**kw)
    found = lambda v: Extracted(status=FieldStatus.FOUND, value=v, confidence=0.9, evidence=[Evidence(turn_id=0, quote="q")])
    r = Report()
    r.add("a", out(budget=found(BudgetValue(max_amount=100))), {"budget": {"max": 100}})        # tp
    r.add("b", out(budget=found(BudgetValue(max_amount=200))), {"budget": {"max": 100}})        # fp + fn
    r.add("c", out(budget=found(BudgetValue(max_amount=100))), {})                               # fp
    r.add("d", out(), {"budget": {"max": 100}})                                                  # fn (abstained)
    r.add("e", out(budget=Extracted(status=FieldStatus.AMBIGUOUS, confidence=0.4, evidence=[Evidence(turn_id=0, quote="q")])), {})  # abstain: free
    c = r.per_field["budget"]
    assert (c.tp, c.fp, c.fn) == (1, 2, 2)
    assert c.precision == pytest.approx(1 / 3) and c.recall == pytest.approx(1 / 3)
    assert Counts().precision == 1.0 and Counts().recall == 1.0  # empty => vacuous

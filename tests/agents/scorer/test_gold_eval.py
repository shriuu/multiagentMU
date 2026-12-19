"""Golden eval for the scorer (rules-only path). Metrics: band accuracy, alignment accuracy, signal precision/recall.

The seed leads were used while writing the rules: treat the numbers as optimistic until a held-out set exists.
"""
import asyncio
import json
from pathlib import Path

from app.agents.scorer import ScorerAgent
from app.contracts import Transcript
from app.ports.fakes import FakeAnalytics, FakeClock

from .helpers import ev

LEADS = json.loads((Path(__file__).parents[3] / "data" / "gold" / "scorer.json").read_text(encoding="utf-8"))["leads"]
from .helpers import AS_OF


def run_all():
    rows = []
    for L in LEADS:
        events = [ev(k, d, lead=L["id"], **extra) for k, d, extra in L["events"]]
        agent = ScorerAgent(clock=FakeClock(), analytics=FakeAnalytics(events))
        res = asyncio.run(agent.run(Transcript.from_text(L["id"], L["transcript"]), as_of=AS_OF, lead_id=L["id"]))
        rows.append((L, res.output))
    return rows


def test_band_and_alignment_accuracy():
    rows = run_all()
    band_wrong = [(L["id"], L["gold"]["band"], o.band.value, o.score) for L, o in rows if o.band.value != L["gold"]["band"]]
    align_wrong = [(L["id"], L["gold"]["alignment"], o.alignment.value) for L, o in rows if o.alignment.value != L["gold"]["alignment"]]
    print(f"\nband accuracy {1 - len(band_wrong) / len(rows):.2f} wrong={band_wrong}\nalignment accuracy {1 - len(align_wrong) / len(rows):.2f} wrong={align_wrong}")
    assert len(band_wrong) <= 1, band_wrong
    assert not align_wrong, align_wrong


def test_signal_precision_recall_and_no_forbidden():
    tp = fp = fn = 0
    for L, o in run_all():
        got, want = {s.kind.value for s in o.signals}, set(L["gold"]["signals"])
        tp += len(got & want); fp += len(got - want); fn += len(want - got)
        assert not (got & set(L["gold"].get("forbidden", []))), L["id"]
    p, r = tp / (tp + fp), tp / (tp + fn)
    print(f"signal precision {p:.2f} recall {r:.2f}")
    assert p >= 0.9 and r >= 0.9


def test_hard_rules_hold_on_gold():
    for L, o in run_all():
        if L["id"] == "s04_disinterest_but_engaged":
            assert o.score <= 25
        if L["id"] == "s10_application_submitted":
            assert o.score >= 70
        if L["id"] == "s09_unsubscribed_guarded":
            assert o.score <= 25


def test_every_signal_quote_exists_in_a_prospect_turn():
    from app.contracts import MatchKind, check_evidence
    for L, o in run_all():
        t = Transcript.from_text(L["id"], L["transcript"])
        for s in o.signals:
            for e in s.evidence:
                assert check_evidence(t, e, require_prospect=True).match is MatchKind.EXACT, (L["id"], s.kind, e)


def test_gold_covers_hinglish_and_analytics_traps():
    tags = {t for L in LEADS for t in L["tags"]}
    assert {"hinglish", "devanagari", "analytics", "bots", "negation", "hard_rule", "trap", "parent"} <= tags

"""Gold eval for the objection detector (rules-only path). Category precision/recall, escalation recall, trap checks.

Seed calls were used while writing the lexicon (one gold label was corrected after review: installment questions are a
financing concern): treat numbers as optimistic until a held-out set exists.
"""
import asyncio
import json
from pathlib import Path

from app.agents.objections import ObjectionAgent
from app.contracts import MatchKind, Transcript, check_evidence
from app.evals.metrics import set_prf
from app.ports.fakes import FakeClock

CALLS = json.loads((Path(__file__).parents[3] / "data" / "gold" / "objections.json").read_text(encoding="utf-8"))["calls"]


def run_all():
    out = []
    for c in CALLS:
        t = Transcript.from_text(c["id"], c["transcript"])
        out.append((c, t, asyncio.run(ObjectionAgent(clock=FakeClock()).run(t)).output))
    return out


def test_category_precision_recall():
    pairs, wrong = [], []
    for c, _, o in run_all():
        got, want = {x.category.value for x in o.objections}, set(c["gold"]["categories"])
        pairs.append((got, want))
        if got != want:
            wrong.append((c["id"], sorted(got), sorted(want)))
    p, r = set_prf(pairs)
    print(f"\ncategory precision {p:.2f} recall {r:.2f} wrong={wrong}")
    assert p >= 0.9 and r >= 0.9, wrong


def test_escalation_recall_is_perfect_and_no_false_escalations():
    for c, _, o in run_all():
        got = {x.escalation.value for x in o.objections if x.escalation}
        assert got == set(c["gold"]["escalations"]), c["id"]
        assert o.needs_human == bool(c["gold"]["escalations"])


def test_traps_produce_nothing_forbidden():
    for c, _, o in run_all():
        assert not ({x.category.value for x in o.objections} & set(c["gold"]["forbidden"])), c["id"]
        if "empty" in c["tags"]:
            assert o.no_objections_found


def test_every_quote_exists_in_a_prospect_turn():
    for c, t, o in run_all():
        for x in o.objections:
            for e in x.evidence:
                assert check_evidence(t, e, require_prospect=True).match is MatchKind.EXACT, (c["id"], e)


def test_gold_covers_hinglish_and_traps():
    tags = {tg for c in CALLS for tg in c["tags"]}
    assert {"hinglish", "devanagari", "indirect", "trap", "negation", "injection", "escalation"} <= tags

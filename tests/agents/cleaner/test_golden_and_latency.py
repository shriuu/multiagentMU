"""Mini golden eval for the cleaner (the full 20-call golden set comes in the evals step).

Metric: speaker accuracy per turn against hand labels, plus rules-only latency budget.
"""
import asyncio
import time

import pytest

from app.agents.cleaner import CleanerAgent
from app.contracts.cleaner import CleanerInput, RawSegment
from app.ports.fakes import FakeClock

# (call, [(raw label, text, gold speaker)]) - hand labelled, Roman Hindi, Devanagari and English
GOLD = [
    [("Counsellor", "Namaste, thanks for calling Masters Union.", "counsellor"),
     ("Student", "Hi, MBA ki fees kitni hai?", "student"),
     ("Counsellor", "The total fee is listed on our brochure and I can explain it.", "counsellor")],
    [("SPEAKER_00", "Thank you for calling, how can I help you today?", "counsellor"),
     ("SPEAKER_01", "Mera beta product management karna chahta hai", "parent"),
     ("SPEAKER_00", "Let me explain our programme structure and timeline.", "counsellor")],
    [("Agent", "Welcome to the admissions desk, how may I help?", "counsellor"),
     ("Caller", "मुझे फीस के बारे में जानना है", "student"),
     ("Agent", "Sure, let me explain the instalment plan we have.", "counsellor")],
    [("Parent", "Hamara beta placement ke baare mein puchh raha hai", "parent"),
     ("Counsellor", "Our placement report is shared with every applicant.", "counsellor"),
     ("Parent", "Theek hai, hum ghar pe puchenge", "parent")],
]


def run_gold():
    correct = total = 0
    for call in GOLD:
        inp = CleanerInput(call_id="g", segments=[RawSegment(speaker_label=l, text=t) for l, t, _ in call])
        res = asyncio.run(CleanerAgent(clock=FakeClock()).run(inp))
        got = [t.speaker.value for t in res.output.transcript.turns]
        want = [g for *_, g in call]
        assert len(got) == len(want)  # no merges in the gold set, 1:1 comparison valid
        correct += sum(a == b for a, b in zip(got, want)); total += len(want)
    return correct / total


def test_rules_only_speaker_accuracy_on_gold():
    assert run_gold() >= 0.95


@pytest.mark.latency
def test_rules_only_latency_budget_2000_turns():
    segs = [RawSegment(speaker_label="counsellor" if i % 2 else "student", text="um the fees are uh quite high for us " * 3)
            for i in range(2000)]
    inp = CleanerInput(call_id="big", segments=segs)
    t0 = time.perf_counter()
    res = asyncio.run(CleanerAgent(clock=FakeClock()).run(inp))
    assert res.status.value == "ok" and time.perf_counter() - t0 < 0.5

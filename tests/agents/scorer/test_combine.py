import pytest

from app.agents.scorer.combine import combine, next_best_action
from app.contracts.evidence import Evidence
from app.contracts.scoring import Alignment, Contribution, EngagementSummary, IntentBand, Signal, SignalKind as K
from app.agents.scorer.signals import POLARITY


def S(*kinds):
    return [Signal(kind=k, polarity=POLARITY[k], confidence=0.75, evidence=[Evidence(turn_id=0, quote="q")]) for k in kinds]


def summ(n=5, flags=(), contribs=()):
    return EngagementSummary(window_days=30, events_considered=n, events_ignored=0, negative_flags=list(flags), contributions=list(contribs))


def test_blend_weights():
    score, al, _ = combine(80, 40, summ(), [], analytics_available=True)
    assert score == round(0.6 * 80 + 0.4 * 40) == 64 and al is Alignment.ALIGNED


@pytest.mark.parametrize("call,eng,expected", [(90, 20, Alignment.CALL_STRONGER), (30, 80, Alignment.ENGAGEMENT_STRONGER), (60, 50, Alignment.ALIGNED),
                                                (75, 25, Alignment.ALIGNED), (75, 24, Alignment.CALL_STRONGER),
                                                (39, 50, Alignment.ENGAGEMENT_STRONGER), (40, 90, Alignment.ALIGNED), (39, 49, Alignment.ALIGNED)])
def test_alignment(call, eng, expected):
    assert combine(call, eng, summ(), [], analytics_available=True)[1] is expected


def test_no_activity_and_no_analytics_use_call_only_without_penalty():
    s, al, r = combine(90, 0, summ(n=0), [], analytics_available=True)
    assert (s, al) == (90, Alignment.NO_ACTIVITY) and "No tracked activity" in r[0]
    s, al, _ = combine(90, None, None, [], analytics_available=False)
    assert (s, al) == (90, Alignment.NO_ANALYTICS)


def test_disinterest_caps_even_with_heavy_engagement():
    s, _, r = combine(5, 100, summ(), S(K.EXPLICIT_DISINTEREST), analytics_available=True)
    assert s <= 25
    s, _, r = combine(90, 100, summ(), S(K.EXPLICIT_DISINTEREST, K.EXPLICIT_COMMITMENT), analytics_available=True)
    assert s == 25 and any("Capped" in x for x in r)


def test_unsubscribe_plus_guarded_call_caps():
    assert combine(40, 60, summ(flags=["unsubscribed"]), S(K.NON_COMMITTAL), analytics_available=True)[0] <= 25
    assert combine(70, 60, summ(flags=["unsubscribed"]), S(K.ASKED_ABOUT_FEES), analytics_available=True)[0] > 25


def test_commitment_floor_and_application_floor():
    assert combine(40, 0, summ(), S(K.EXPLICIT_COMMITMENT), analytics_available=True)[0] == 60
    applied = summ(contribs=[Contribution(bucket="application_submitted", points=60, count=1)])
    assert combine(20, 40, applied, [], analytics_available=True)[0] == 70
    assert combine(20, 40, applied, S(K.EXPLICIT_DISINTEREST), analytics_available=True)[0] <= 25


@pytest.mark.parametrize("signals,band,align,needle", [
    (S(K.EXPLICIT_DISINTEREST), IntentBand.COLD, Alignment.ALIGNED, "Do not chase"),
    (S(K.EXPLICIT_COMMITMENT), IntentBand.HOT, Alignment.ALIGNED, "application link"),
    (S(K.NEEDS_FAMILY_APPROVAL), IntentBand.WARM, Alignment.ALIGNED, "family"),
    ([], IntentBand.WARM, Alignment.ENGAGEMENT_STRONGER, "24 hours"),
    ([], IntentBand.COLD, Alignment.ALIGNED, "nurture"),
])
def test_next_best_action_never_promises_or_invents_facts(signals, band, align, needle):
    a = next_best_action(band, signals, align)
    assert needle in a and "discount" not in a.lower() and "scholarship" not in a.lower()


def test_engagement_weight_ramps_with_event_count():
    few = combine(80, 0, summ(n=1), [], analytics_available=True)[0]
    some = combine(80, 0, summ(n=3), [], analytics_available=True)[0]
    full = combine(80, 0, summ(n=5), [], analytics_available=True)[0]
    more = combine(80, 0, summ(n=50), [], analytics_available=True)[0]
    assert few > some > full == more == round(0.6 * 80)

import random

import pytest
from hypothesis import given, settings, strategies as st

from app.agents.scorer.engagement import events_digest, score_engagement
from app.contracts.analytics import EventKind

from .helpers import AS_OF, ev


def score(events, **kw):
    return score_engagement(events, AS_OF, **kw).score


def test_empty_is_zero_with_summary():
    r = score_engagement([], AS_OF)
    assert r.score == 0 and r.summary.events_considered == 0 and r.summary.last_activity_days is None


def test_session_attended_via_email_outweighs_noisy_opens():
    assert score([ev("session_attended", 2, duration_s=1800)]) > score([ev("email_open", 2) for _ in range(30)])


def test_short_attendance_worth_less_than_full():
    assert score([ev("session_attended", 0, duration_s=120)]) < score([ev("session_attended", 0, duration_s=1800)])


def test_pricing_click_worth_more_than_generic_click():
    assert score([ev("email_click", 0, url="https://x.edu/fees")]) > score([ev("email_click", 0, url="https://x.edu/news")])


def test_page_category_inferred_from_url():
    a = score_engagement([ev("page_view", 0, url="https://x.edu/apply/now")], AS_OF).summary.contributions[0].points
    b = score_engagement([ev("page_view", 0, url="https://x.edu/blog/post")], AS_OF).summary.contributions[0].points
    assert a == 6.0 and b == 1.0


def test_caps_stop_one_channel_from_maxing_the_score():
    assert score([ev("email_open", 0) for _ in range(500)]) == 8  # cap 5 raw points
    assert score([ev("email_click", 0) for _ in range(500)]) == 33  # cap 20 raw points


def test_scanner_clicks_and_flagged_bots_ignored():
    r = score_engagement([ev("email_click", 0, seconds_after_send=1), ev("email_open", 0, is_bot=True)], AS_OF)
    assert r.score == 0 and r.summary.events_ignored == 2 and r.summary.events_considered == 0


def test_duplicates_future_and_out_of_window_ignored():
    e = ev("brochure_download", 1)
    r = score_engagement([e, e, ev("brochure_download", -1), ev("brochure_download", 45)], AS_OF)
    assert r.summary.events_considered == 1 and r.summary.events_ignored == 3


def test_time_decay_half_life():
    fresh, old = score([ev("brochure_download", 0)]), score([ev("brochure_download", 14)])
    assert fresh == 17 and old == 8  # 10 and 5 raw points


def test_negative_events_do_not_decay_or_stack():
    r = score_engagement([ev("application_started", 0), ev("unsubscribe", 25), ev("unsubscribe", 20)], AS_OF)
    assert r.summary.negative_flags == ["unsubscribed"] and r.score == round((30 - 25) * 100 / 60)


def test_score_never_negative_or_over_100():
    assert score([ev("spam_complaint", 0), ev("unsubscribe", 0)]) == 0
    assert score([ev("application_submitted", 0), ev("application_started", 0), ev("session_attended", 0, duration_s=3000),
                  ev("brochure_download", 0), ev("form_submit", 0)]) == 100


def test_last_activity_and_contributions_sorted_by_impact():
    r = score_engagement([ev("web_visit", 3), ev("application_started", 1)], AS_OF)
    assert r.summary.last_activity_days == 1.0 and r.summary.contributions[0].bucket == "application_started"


kinds = st.sampled_from(list(EventKind))
events_st = st.lists(st.builds(lambda k, d, n: ev(k.value, d, event_id=f"h{n}", **({"duration_s": 900} if k is EventKind.SESSION_ATTENDED else {})),
                               kinds, st.floats(-2, 40), st.integers(0, 10_000)), max_size=40, unique_by=lambda e: e.event_id)


@settings(max_examples=120, deadline=None)
@given(events_st, st.integers(0, 10_000))
def test_property_bounded_and_order_independent(events, seed):
    shuffled = events[:]
    random.Random(seed).shuffle(shuffled)
    a, b = score_engagement(events, AS_OF), score_engagement(shuffled, AS_OF)
    assert 0 <= a.score <= 100 and a == b


@settings(max_examples=120, deadline=None)
@given(events_st, st.sampled_from([k for k in EventKind if k.value not in ("unsubscribe", "email_bounce", "spam_complaint")]))
def test_property_adding_a_positive_event_never_lowers_score(events, kind):
    extra = ev(kind.value, 0.5, event_id="extra", **({"duration_s": 900} if kind is EventKind.SESSION_ATTENDED else {}))
    assert score(events + [extra]) >= score(events)


@settings(max_examples=60, deadline=None)
@given(events_st)
def test_property_redelivery_is_idempotent(events):
    assert score(events + events) == score(events)


def test_digest_changes_with_new_event_and_ignores_order():
    a, b = ev("email_click", 1), ev("web_visit", 2)
    assert events_digest([a, b]) == events_digest([b, a]) != events_digest([a])

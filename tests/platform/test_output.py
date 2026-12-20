"""app/output: idempotent dashboard store, CRM payload redaction, webhook error mapping, HTML escaping.

The CRM webhook is tested with a fake opener; nothing here opens a socket.
"""
import asyncio
import io
import json
import urllib.error
import urllib.request

import pytest

from app.contracts import Transcript
from app.contracts.review import Lane, MergedReport, ReviewItem
from app.contracts.summary import ActionType, NextAction
from app.observability import AgentRun
from app.output.dashboard import render
from app.output.sinks import CrmWebhookSink, DashboardStore, crm_payload
from app.ports.interfaces import PortError
from tests.platform._support import GREEN_CALL, transcript

URL = "https://crm.example.test/hook"


def report(call_id="c1", lane=Lane.GREEN, **kw) -> MergedReport:
    base = dict(call_id=call_id, lead_id="L1", lane=lane, needs_human_review=lane is not Lane.GREEN,
                actions_blocked=lane is Lane.RED, summary="Asked about MBA fees.", intent_score=72,
                intent_band="warm", quality_score=80,
                next_action=NextAction(action=ActionType.SEND_FEE_DETAILS, due_in_days=1, reason="Fee question"))
    base.update(kw)
    return MergedReport(**base)


def run_record(agent="extractor", cost=0.01) -> AgentRun:
    return AgentRun(agent=agent, status="ok", model=None, prompt_version=None, latency_ms=12, attempts=1,
                    input_tokens=10, output_tokens=5, cost_usd=cost, cached=False, fallback=None)


def deliver(sink, rep: MergedReport, runs=()) -> None:
    asyncio.run(sink.deliver(rep, transcript(rep.call_id, GREEN_CALL), list(runs)))


# --- DashboardStore ------------------------------------------------------------------------------

def test_dashboard_store_is_idempotent_per_call():
    store = DashboardStore()
    deliver(store, report("c1"), [run_record("extractor", 0.01)])
    deliver(store, report("c1"), [run_record("extractor", 0.01)])   # retried job
    assert len(store.reports()) == 1
    stats = store.agent_stats()
    assert stats["extractor"]["runs"] == 1
    assert stats["extractor"]["cost_usd"] == pytest.approx(0.01)


def test_redelivery_replaces_the_stored_cost_rather_than_adding_to_it():
    store = DashboardStore()
    deliver(store, report("c1"), [run_record(cost=0.25)])
    deliver(store, report("c1"), [run_record(cost=0.25)])
    ((_, cost),) = store.reports()
    assert cost == pytest.approx(0.25)


def test_reports_are_listed_red_then_amber_then_green():
    store = DashboardStore()
    for cid, lane in [("g", Lane.GREEN), ("r", Lane.RED), ("a", Lane.AMBER)]:
        deliver(store, report(cid, lane))
    assert [r.lane for r, _ in store.reports()] == [Lane.RED, Lane.AMBER, Lane.GREEN]


def test_stored_report_round_trips_through_json():
    store = DashboardStore()
    rep = report("c9", Lane.AMBER, reasons=["fuzzy quote in turn 3"],
                 items=[ReviewItem(source="extractor", label="budget", lane=Lane.AMBER, reasons=["low confidence 0.40"])])
    deliver(store, rep)
    ((back, _),) = store.reports()
    assert back == rep


# --- CRM payload ----------------------------------------------------------------------------------

def test_green_payload_carries_summary_and_score():
    p = crm_payload(report("g1", Lane.GREEN))
    assert p["summary"] == "Asked about MBA fees."
    assert p["intent_score"] == 72 and p["intent_band"] == "warm"
    assert p["next_action"] == "send_fee_details" and p["due_in_days"] == 1
    assert p["needs_human_review"] is False


def test_red_payload_hides_summary_and_score_and_asks_for_a_person():
    p = crm_payload(report("r1", Lane.RED, reasons=["compliance produced no output"],
                           next_action=NextAction(action=ActionType.COUNSELLOR_REVIEW, due_in_days=0, reason="Red")))
    assert p["summary"] == ""
    assert p["intent_score"] is None and p["intent_band"] is None
    assert p["next_action"] == "counsellor_review"
    assert p["needs_human_review"] is True
    assert p["review_reasons"] == ["compliance produced no output"]


def test_payload_never_contains_transcript_text_or_quotes():
    p = crm_payload(report("c1"))
    assert set(p) == {"external_id", "lead_id", "lane", "needs_human_review", "summary", "intent_score",
                       "intent_band", "next_action", "due_in_days", "review_reasons"}
    assert "counsellor" not in json.dumps(p).lower()


def test_review_reasons_are_capped_at_ten():
    p = crm_payload(report("c1", Lane.AMBER, reasons=[f"reason {i}" for i in range(25)]))
    assert len(p["review_reasons"]) == 10


def test_payload_without_next_action_is_null_not_an_error():
    p = crm_payload(report("c1", next_action=None))
    assert p["next_action"] is None and p["due_in_days"] is None


# --- CRM webhook ---------------------------------------------------------------------------------

class FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Opener:
    """Stands in for urllib.request.urlopen: records requests, then answers with `result`."""

    def __init__(self, result=None):
        self.result, self.requests, self.timeouts = result, [], []

    def __call__(self, req, timeout):
        self.requests.append(req)
        self.timeouts.append(timeout)
        if isinstance(self.result, BaseException):
            raise self.result
        return FakeResponse()


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(URL, code, f"status {code}", hdrs=None, fp=io.BytesIO(b""))


def test_webhook_rejects_plain_http():
    with pytest.raises(ValueError, match="https"):
        CrmWebhookSink("http://crm.example.test/hook", opener=Opener())


def test_webhook_accepts_https_and_posts_json_with_idempotency_key():
    opener = Opener()
    sink = CrmWebhookSink(URL, token="tok-123", timeout_s=2.5, opener=opener)
    deliver(sink, report("call-42", Lane.GREEN))

    (req,) = opener.requests
    assert isinstance(req, urllib.request.Request)
    assert req.get_method() == "POST" and req.full_url == URL
    assert req.get_header("Idempotency-key") == "call-42"
    assert req.get_header("Authorization") == "Bearer tok-123"
    assert req.get_header("Content-type") == "application/json"
    body = json.loads(req.data)
    assert body["external_id"] == "call-42" and body["lane"] == "green"
    assert opener.timeouts == [2.5]


def test_webhook_without_token_sends_no_authorization_header():
    opener = Opener()
    deliver(CrmWebhookSink(URL, opener=opener), report("c1"))
    assert opener.requests[0].get_header("Authorization") is None


def test_webhook_500_is_retryable():
    sink = CrmWebhookSink(URL, opener=Opener(http_error(500)))
    with pytest.raises(PortError) as info:
        deliver(sink, report())
    assert info.value.retryable is True
    assert "500" in str(info.value)


def test_webhook_429_is_retryable():
    sink = CrmWebhookSink(URL, opener=Opener(http_error(429)))
    with pytest.raises(PortError) as info:
        deliver(sink, report())
    assert info.value.retryable is True


@pytest.mark.parametrize("code", [400, 401, 404, 422])
def test_webhook_client_errors_are_not_retryable(code):
    sink = CrmWebhookSink(URL, opener=Opener(http_error(code)))
    with pytest.raises(PortError) as info:
        deliver(sink, report())
    assert info.value.retryable is False


def test_webhook_network_failure_is_retryable():
    sink = CrmWebhookSink(URL, opener=Opener(urllib.error.URLError("connection refused")))
    with pytest.raises(PortError) as info:
        deliver(sink, report())
    assert info.value.retryable is True


def test_webhook_timeout_is_retryable():
    sink = CrmWebhookSink(URL, opener=Opener(TimeoutError("read timed out")))
    with pytest.raises(PortError) as info:
        deliver(sink, report())
    assert info.value.retryable is True


# --- dashboard HTML escaping ----------------------------------------------------------------------

def test_dashboard_escapes_call_text_so_it_cannot_inject_markup():
    store = DashboardStore()
    evil = '<script>alert("x")</script>'
    rep = report("c1", Lane.AMBER, summary=evil, reasons=[f"</td><img src=x onerror={evil}>"],
                 next_action=NextAction(action=ActionType.ANSWER_QUESTION, due_in_days=2, reason="r"))
    deliver(store, rep)
    html = render(store)
    assert "<script>" not in html
    assert "<img" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;/td&gt;&lt;img" in html


def test_dashboard_escapes_quotes_and_ampersands_in_summary():
    store = DashboardStore()
    deliver(store, report("c1", summary='Tom & "Jerry" \'s'))
    html = render(store)
    assert "Tom &amp; &quot;Jerry&quot; &#x27;s" in html


def test_dashboard_renders_counts_and_agent_table():
    store = DashboardStore()
    deliver(store, report("r1", Lane.RED), [run_record("compliance")])
    deliver(store, report("g1", Lane.GREEN), [run_record("compliance")])
    html = render(store)
    assert "2 calls: 1 red, 0 amber, 1 green" in html
    assert "<td>compliance</td>" in html
    assert 'class="red"' in html and 'class="green"' in html

import pytest
from pydantic import ValidationError

from app.contracts import AgentError, AgentMeta, AgentResult, ErrorCode, Status, idempotency_key, validate_result
from app.contracts.objections import ObjectionOutput


def meta(**kw):
    base = dict(agent="objections", agent_version="1.0.0", prompt_version="p1", model="small", latency_ms=120)
    return AgentMeta(**{**base, **kw})


KEY = "a" * 32
OUT = ObjectionOutput(no_objections_found=True)


def result(**kw):
    base = dict(call_id="c1", idempotency_key=KEY, status="ok", output=OUT, meta=meta())
    return AgentResult[ObjectionOutput](**{**base, **kw})


def test_ok_roundtrip_via_registry():
    r = result()
    back = validate_result("objections", r.model_dump_json())
    assert back == r
    assert validate_result("objections", r.model_dump(mode="json")) == r


def test_registry_rejects_wrong_agent():
    with pytest.raises(ValueError):
        validate_result("objections", result(meta=meta(agent="scorer")).model_dump_json())


def test_registry_rejects_payload_shape_of_another_agent():
    with pytest.raises(ValidationError):
        validate_result("scorer", result().model_dump_json())


def test_failed_needs_error_not_output():
    err = AgentError(code=ErrorCode.TIMEOUT, message="took too long", retryable=True)
    assert result(status="failed", output=None, error=err).error.retryable
    with pytest.raises(ValidationError):
        result(status="failed", output=None)
    with pytest.raises(ValidationError):
        result(status="failed", error=err)


def test_ok_and_degraded_rules():
    err = AgentError(code=ErrorCode.INTERNAL, message="x")
    with pytest.raises(ValidationError):
        result(output=None)
    with pytest.raises(ValidationError):
        result(error=err)
    with pytest.raises(ValidationError):
        result(status="degraded")  # must name the fallback
    assert result(status="degraded", meta=meta(fallback_used="rules_v1")).status is Status.DEGRADED


@pytest.mark.parametrize("kw", [dict(latency_ms=-1), dict(attempts=0), dict(agent="Bad Name"), dict(cost_usd=-0.1)])
def test_meta_bounds(kw):
    with pytest.raises(ValidationError):
        meta(**kw)


def test_idempotency_key_properties():
    base = dict(call_id="c", transcript_hash="h", agent="a", agent_version="1", prompt_version="p", model="m")
    k = idempotency_key(**base)
    assert k == idempotency_key(**base) and len(k) == 32
    for field, other in [("call_id", "d"), ("transcript_hash", "i"), ("agent", "b"), ("agent_version", "2"),
                         ("prompt_version", "q"), ("model", "n")]:
        assert idempotency_key(**{**base, field: other}) != k, field
    int(k, 16)

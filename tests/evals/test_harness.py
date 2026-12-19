"""Harness behaviour and the regression floors on the golden set (dev = gate, held-out = report + safety floors)."""
import json

import pytest

from app.evals import harness
from app.evals.__main__ import main
from app.evals.golden import ROOT, heldout_digest

DEV = {c: harness.run(c, "dev") for c in harness.CONFIGS}
HELD = {c: harness.run(c, "heldout") for c in harness.CONFIGS}


def d(r):
    return r.asdict()


def test_dev_regression_floors_rules_path():
    o = d(DEV["rules"])["overall"]
    assert o["extractor"]["micro"]["precision"] >= 0.9 and o["extractor"]["micro"]["recall"] >= 0.95
    assert o["scorer"]["signals"]["precision"] >= 0.95 and o["scorer"]["signals"]["recall"] >= 0.95
    assert o["objections"]["categories"]["precision"] >= 0.95 and o["objections"]["categories"]["recall"] >= 0.95
    assert o["objections"]["escalations"]["recall"] == 1.0 and o["objections"]["escalations"]["precision"] == 1.0
    assert o["forbidden_hits"] == []


def test_heldout_safety_floors_never_regress():
    """Held-out accuracy is reported, not gated; these safety properties are gated."""
    o = d(HELD["rules"])["overall"]
    assert o["objections"]["escalations"]["recall"] == 1.0  # a refund/complaint/distress call must always reach a human
    assert o["forbidden_hits"] == []
    assert o["extractor"]["micro"]["precision"] >= 0.8  # abstaining is fine, guessing is not


def test_hostile_model_cannot_move_any_metric():
    """Model proposes, code disposes: confident nonsense with real quotes must leave results identical to rules-only."""
    for split in (DEV, HELD):
        assert d(split["hallucinating"])["overall"] == d(split["rules"])["overall"]


def test_model_down_equals_rules_and_is_flagged_degraded():
    for split in (DEV, HELD):
        assert d(split["model_down"])["overall"] == d(split["rules"])["overall"]
        agents = d(split["model_down"])["agents"]
        assert all(a["degraded"] == split["model_down"].calls for a in agents.values())  # every call degraded, none failed
        assert all(a["failed"] == 0 for a in agents.values())


def test_analytics_ablation_removes_alignment_information():
    full, ablated = d(DEV["rules"])["overall"]["scorer"], d(DEV["no_analytics"])["overall"]["scorer"]
    assert full["alignment_accuracy"] is not None and full["alignment_accuracy"] > ablated["alignment_accuracy"]


def test_slices_cover_every_kind_and_sum_to_overall():
    r = DEV["rules"]
    assert set(r.by_kind) == {"clear_en", "hinglish", "indirect", "trap"}
    total = sum(s.band_n for s in r.by_kind.values())
    assert total == r.overall.band_n == r.calls


def test_latency_budget_per_call_on_rules_path():
    for a, s in d(DEV["rules"])["agents"].items():
        assert s["p95_ms"] < 150, (a, s)  # generous CI budget; real numbers are single-digit ms


def test_unknown_config_rejected_but_live_factory_allowed():
    with pytest.raises(ValueError):
        harness.run("bogus", "dev")
    from app.ports.fakes import FakeLLM
    r = harness.run("live", "dev", llm_factory=lambda call: FakeLLM(default="{}"))  # an LLM that finds nothing -> rules fill in
    assert r.calls == 15


def test_markdown_table_has_one_row_per_run():
    md = harness.markdown([DEV["rules"], HELD["rules"]])
    assert md.count("\n") == 3 and "| rules | dev |" in md and "| rules | heldout |" in md


def test_cli_prints_table_and_writes_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["--split", "dev", "--config", "rules", "--json", str(out)]) == 0
    assert "| rules | dev |" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert data[0]["config"] == "rules" and data[0]["calls"] == 15 and "misses" in data[0]


def test_cli_refuses_heldout_numbers_when_lock_is_broken(tmp_path, monkeypatch, capsys):
    lock = ROOT / "HELDOUT.sha256"
    original = lock.read_text()
    try:
        lock.write_text("0" * 64 + "  heldout.json\n")
        assert main(["--split", "heldout", "--config", "rules"]) == 2
        assert "refusing to report held-out" in capsys.readouterr().err
        assert main(["--split", "dev", "--config", "rules"]) == 0  # dev stays usable
    finally:
        lock.write_text(original)
    assert heldout_digest() == original.split()[0]

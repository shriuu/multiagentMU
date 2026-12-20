"""Static HTML dashboard over the DashboardStore. Every value is escaped: call text is untrusted."""
from __future__ import annotations

from html import escape

from .sinks import DashboardStore

_CSS = """body{font:14px system-ui,sans-serif;margin:24px;color:#1c1c1c}table{border-collapse:collapse;width:100%;margin-bottom:24px}
th,td{border:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top}th{background:#f4f4f4}
.red{background:#fde2e2}.amber{background:#fff1cc}.green{background:#e1f5e1}"""


def _row(cells: list, cls: str = "") -> str:
    return f'<tr class="{cls}">' + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>"


def _table(head: list[str], rows: list[str]) -> str:
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join(rows) + "</table>"


def render(store: DashboardStore) -> str:
    reports = store.reports()
    calls = [_row([r.call_id, r.lane.value, r.intent_score if r.intent_score is not None else "-",
                   r.quality_score if r.quality_score is not None else "-",
                   r.next_action.action.value if r.next_action else "-", r.summary,
                   "; ".join([*r.reasons, *r.contradictions][:5]), f"${c:.5f}"], r.lane.value)
             for r, c in reports]
    agents = [_row([a, s["runs"], s["degraded"], s["failed"], round(s["latency_ms"] / s["runs"]), f"${s['cost_usd']:.5f}"])
              for a, s in sorted(store.agent_stats().items())]
    lanes = {n: sum(r.lane.value == n for r, _ in reports) for n in ("red", "amber", "green")}
    total = sum(c for _, c in reports)
    return (f"<!doctype html><meta charset=utf-8><title>Admissions call review</title><style>{_CSS}</style>"
            f"<h1>Admissions call review</h1><p>{len(reports)} calls: {lanes['red']} red, {lanes['amber']} amber, "
            f"{lanes['green']} green. Model cost ${total:.5f}.</p>"
            + _table(["Call", "Lane", "Intent", "Quality", "Next action", "Summary", "Why review", "Cost"], calls)
            + "<h2>Agents</h2>" + _table(["Agent", "Runs", "Degraded", "Failed", "Avg ms", "Cost"], agents))

"""Single source of truth for agent names -> output models.

Person B's validator/merger imports this to validate any agent's payload without
hard-coding model classes, and `export.py` derives the committed JSON Schemas.
"""
from __future__ import annotations

from .base import StrictModel
from .analytics import AnalyticsEvent
from .cleaner import CleanerInput, CleanerOutput
from .compliance import ComplianceOutput
from .envelope import AgentResult
from .extractor import ExtractorOutput
from .objections import ObjectionOutput
from .review import MergedReport
from .scoring import ScoringOutput
from .summary import SummaryOutput
from .transcript import Transcript

AGENT_OUTPUTS: dict[str, type[StrictModel]] = {
    "cleaner": CleanerOutput,
    "extractor": ExtractorOutput,
    "scorer": ScoringOutput,
    "objections": ObjectionOutput,
    "compliance": ComplianceOutput,
    "summary": SummaryOutput,
}


def validate_result(agent: str, payload: dict | str) -> AgentResult:
    """Validate a raw envelope (dict or JSON string) for a named agent."""
    model = AgentResult[AGENT_OUTPUTS[agent]]  # KeyError => unknown agent, a programming error
    result = model.model_validate_json(payload) if isinstance(payload, str) else model.model_validate(payload)
    if result.meta.agent != agent:
        raise ValueError(f"envelope says agent={result.meta.agent!r}, expected {agent!r}")
    return result


def all_schemas() -> dict[str, dict]:
    schemas = {"transcript": Transcript.model_json_schema(), "cleaner_input": CleanerInput.model_json_schema(),
               "analytics_event": AnalyticsEvent.model_json_schema(),
               "merged_report": MergedReport.model_json_schema()}
    for name, model in AGENT_OUTPUTS.items():
        schemas[f"{name}_result"] = AgentResult[model].model_json_schema()
    return schemas

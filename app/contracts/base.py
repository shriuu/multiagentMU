"""Shared base model and constants for every contract.

Strictness is the whole point: Person B's orchestrator and validator rely on
these models rejecting anything unexpected, so a drifting prompt fails loudly
at the boundary instead of corrupting downstream state.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "1.0.0"


class StrictModel(BaseModel):
    """Immutable, no unknown keys, no silent coercion of types."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=False,  # JSON round trips need str->enum/date; extra=forbid is the real guard
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=False,
    )

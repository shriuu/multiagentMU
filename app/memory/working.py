"""Per-call working memory: the scratchpad shared by agents of ONE call.

Rules (read/write):
  * keyed by (call_id); lives only for the call, never persisted here;
  * each key has exactly one owner agent (first writer); others may read, not overwrite;
  * values must be JSON-serialisable so the snapshot can be logged or handed to long-term memory;
  * promotion to per-lead long-term memory is a separate, explicit step (memory step), not automatic.
"""
from __future__ import annotations

import json
from typing import Any


class OwnershipError(Exception):
    pass


class WorkingMemory:
    def __init__(self, call_id: str):
        self.call_id = call_id
        self._data: dict[str, Any] = {}
        self._owner: dict[str, str] = {}

    def write(self, agent: str, key: str, value: Any) -> None:
        json.dumps(value)  # raises TypeError for non-serialisable values
        owner = self._owner.setdefault(key, agent)
        if owner != agent:
            raise OwnershipError(f"{key!r} is owned by {owner!r}, not {agent!r}")
        self._data[key] = value

    def read(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._data))

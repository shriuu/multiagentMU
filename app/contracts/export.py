"""`python -m app.contracts.export [dir]` writes JSON Schemas for Person B."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .registry import all_schemas


def render(schema: dict) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(out: str = "docs/schemas") -> None:
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    for name, schema in all_schemas().items():
        (path / f"{name}.schema.json").write_text(render(schema), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:2])

"""Contract tests: committed JSON Schemas (what Person B codes against) must
match the Python models. Change a model => regenerate with
`python -m app.contracts.export` and review the diff; that diff IS the API change."""
import json
from pathlib import Path

import pytest

from app.contracts import all_schemas
from app.contracts.export import render

SCHEMA_DIR = Path(__file__).parents[2] / "docs" / "schemas"


@pytest.mark.parametrize("name", sorted(all_schemas()))
def test_committed_schema_matches_models(name):
    committed = (SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8")
    assert committed == render(all_schemas()[name]), f"run: python -m app.contracts.export  ({name} drifted)"


def test_no_orphan_schema_files():
    assert {p.name for p in SCHEMA_DIR.glob("*.json")} == {f"{n}.schema.json" for n in all_schemas()}


def test_every_object_schema_forbids_extra_keys():
    def walk(node, path="$"):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                assert node.get("additionalProperties") is False, path
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
    for name, s in all_schemas().items():
        walk(json.loads(json.dumps(s)), name)

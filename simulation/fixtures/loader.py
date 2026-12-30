"""Fixture set loading and request-to-record matching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_FIXTURE_SET_PATH = Path(__file__).resolve().parent / "fixture_set.json"


def load_fixture_set(path: str | Path = DEFAULT_FIXTURE_SET_PATH) -> list[dict[str, Any]]:
    """Load the fixture records from ``path`` as a list of dicts."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        records = data.get("records")
    else:
        records = data
    if not isinstance(records, list) or not records:
        raise ValueError(f"fixture set {path} contains no records")
    return records


def find_record(
    body_text: str,
    records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pick the record whose ``user_query`` matches the body, longest match wins.

    Falls back to the first record when no ``user_query`` appears in the body.
    """
    if records is None:
        records = load_fixture_set()
    if not records:
        raise ValueError("fixture set contains no records")

    text = str(body_text)
    best_record: dict[str, Any] | None = None
    best_length = -1
    for record in records:
        query = str(record.get("user_query", ""))
        if query and query in text and len(query) > best_length:
            best_record = record
            best_length = len(query)
    return best_record if best_record is not None else records[0]

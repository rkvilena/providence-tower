"""Preflight check: every expected golden-dataset chunk ID exists in the store.

Usage (from project root):
    python -m test.benchmark_preflight [--dataset PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from test.benchmark_schemas import TEST_DIR, load_jsonl, parse_expected_chunk_ids

GOLDEN_DATASET = TEST_DIR / "GOLDEN-DATASET.jsonl"


def find_missing(rows: list[dict], store) -> dict[int, list[str]]:
    """Map question IDs to expected chunk IDs absent from ``store``."""
    expected = {
        int(row["id"]): parse_expected_chunk_ids(row["context_chunk"])
        for row in rows
    }
    all_ids = sorted({cid for ids in expected.values() for cid in ids})
    if not all_ids:
        return {}
    present = set(store.existing_ids(all_ids))
    missing = {
        qid: [cid for cid in ids if cid not in present]
        for qid, ids in expected.items()
    }
    return {qid: ids for qid, ids in missing.items() if ids}


def main(argv: list[str] | None = None, *, store=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify expected golden-dataset chunk IDs exist in the store."
    )
    parser.add_argument("--dataset", type=Path, default=GOLDEN_DATASET)
    args = parser.parse_args(argv)

    rows = load_jsonl(args.dataset)
    if store is None:
        from core.vector_store_factory import create_vector_store

        store = create_vector_store()

    missing = find_missing(rows, store)
    if missing:
        for qid in sorted(missing):
            print(f"#{qid}: missing {missing[qid]}")
        total = sum(len(ids) for ids in missing.values())
        print(f"preflight FAILED: {total} expected chunk ID(s) missing")
        return 1

    print("preflight OK: all expected chunk IDs present")
    return 0


if __name__ == "__main__":
    sys.exit(main())

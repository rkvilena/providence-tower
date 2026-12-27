"""
Seed the vector store from embedding artifacts with content-hash reconcile.

The pipeline is artifact-first: `embed.py` writes JSONL parts plus a
`manifest.json`; this module is the only writer into the vector store.

Algorithm:
1) Read `export_dir/manifest.json` and the listed `part_*.jsonl` files.
2) Completeness gate BEFORE any store contact: the manifest must parse, carry
   a valid `vector_dim`, list existing part files whose row counts match the
   manifest and sum to `written_rows` — otherwise raise `ValueError`.
3) Resolve the index/key scope, build the store, and verify the store index
   dimension (`ensure_index`) — a mismatch raises loudly.
4) Reconcile: delete store ids that are absent from the artifact set (only on a
   verified-complete set — never under `--resume-from`), then upsert rows that
   are new or whose stored `content_hash` differs from the artifact hash.

How to run:
uv run python core/embedding/seed_embeddings.py
uv run python core/embedding/seed_embeddings.py --export-dir embed_chunk --index-name rag_chunks_idx --key-prefix rag:chunk:
uv run python core/embedding/seed_embeddings.py --resume-from 41
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow direct script execution: `uv run python core/embedding/seed_embeddings.py`
if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import numpy as np  # noqa: E402

from core.embedding.lineage import content_hash  # noqa: E402
from core.embedding.schema import ChunkDocument  # noqa: E402
from core.vector_store_factory import create_vector_store  # noqa: E402

_READ_BATCH_SIZE = 1000


def seed(
    export_dir: Path,
    *,
    index_name: str | None = None,
    key_prefix: str = "rag:chunk:",
    write_batch_size: int = 1000,
    resume_from: int | None = None,
) -> dict[str, Any]:
    export_dir = Path(export_dir)
    manifest_path = export_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"manifest.json not found in {export_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifest.json is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must contain a JSON object")

    resolved_index_name = str(
        index_name or manifest.get("index_name") or "rag_chunks_idx"
    )
    vector_dim = int(manifest.get("vector_dim") or 0)
    if vector_dim < 1:
        raise ValueError("Invalid vector_dim in manifest")

    parts = manifest.get("parts", [])
    if not isinstance(parts, list) or not parts:
        raise ValueError("No parts found in manifest")

    # ---- completeness gate (no store contact before this passes) --------------
    artifact_rows: list[tuple[Any, str, dict[str, Any], str]] = []
    for part in parts:
        part_number = part.get("part")
        part_file_name = part.get("file") or part.get("metadata_file")
        if not part_file_name:
            raise ValueError(f"Part entry missing file field: {part}")

        part_path = export_dir / str(part_file_name)
        if not part_path.exists():
            raise ValueError(f"Part file not found: {part_path}")

        part_rows = _read_part_rows(part_path)
        manifest_rows = int(part.get("rows") or 0)
        if len(part_rows) != manifest_rows:
            raise ValueError(
                f"Part {part_file_name}: read {len(part_rows)} rows, "
                f"manifest lists {manifest_rows}"
            )
        for row in part_rows:
            chunk_id = str(row["chunk_id"])
            artifact_rows.append((part_number, chunk_id, row, _row_hash(row)))

    total_rows = len(artifact_rows)
    expected_rows = int(manifest.get("written_rows") or 0)
    if total_rows != expected_rows:
        raise ValueError(
            f"Artifact total {total_rows} does not match manifest "
            f"written_rows {expected_rows}"
        )

    artifact_ids = {chunk_id for _, chunk_id, _, _ in artifact_rows}

    store = create_vector_store(index_name=resolved_index_name, key_prefix=key_prefix)
    store.ensure_index(vector_dim)

    store_ids = set(store.list_ids())

    # ---- orphan deletion (full, verified set only) ----------------------------
    orphans = store_ids - artifact_ids
    if resume_from is None:
        deleted = store.delete_ids(orphans) if orphans else 0
    else:
        if orphans:
            print(
                f"WARNING: --resume-from={resume_from} set; skipping deletion of "
                f"{len(orphans)} orphan(s)"
            )
        deleted = 0

    # ---- upsert new / changed rows --------------------------------------------
    pending = [
        (chunk_id, row, row_hash)
        for part_number, chunk_id, row, row_hash in artifact_rows
        if resume_from is None or part_number is None or part_number >= resume_from
    ]

    changed_docs: list[ChunkDocument] = []
    changed_vectors: list[np.ndarray] = []
    skipped = 0
    for start in range(0, len(pending), _READ_BATCH_SIZE):
        batch = pending[start : start + _READ_BATCH_SIZE]
        stored = store.stored_hashes([chunk_id for chunk_id, _, _ in batch])
        for chunk_id, row, row_hash in batch:
            if chunk_id in store_ids and stored.get(chunk_id) == row_hash:
                skipped += 1
                continue
            changed_docs.append(_row_to_document(row, row_hash))
            changed_vectors.append(np.asarray(row["embedding"], dtype=np.float32))

    upserted = 0
    if changed_docs:
        upserted = store.upsert_documents(
            changed_docs,
            np.array(changed_vectors),
            batch_size=write_batch_size,
        )

    return {
        "status": "ok",
        "index_name": resolved_index_name,
        "total": total_rows,
        "upserted": upserted,
        "skipped": skipped,
        "deleted": deleted,
    }


def _read_part_rows(part_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with part_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _row_to_document(row: dict[str, Any], row_hash: str | None) -> ChunkDocument:
    return ChunkDocument(
        chunk_id=str(row["chunk_id"]),
        page_id=int(row.get("page_id", 0)),
        page_title=str(row.get("page_title", "")),
        section=str(row.get("section", "")),
        subsection=str(row.get("subsection", "")),
        source_file=str(row.get("source_file", "")),
        text=str(row.get("text", "")),
        content_hash=row_hash,
    )


def _row_hash(row: dict[str, Any]) -> str:
    declared = row.get("content_hash")
    if declared:
        return str(declared)
    return content_hash(_row_to_document(row, None))


def build_parser() -> argparse.ArgumentParser:
    root_path = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Seed vector store from embedding artifacts (content-hash reconcile)"
    )
    parser.add_argument(
        "--export-dir",
        default=str(root_path / "embed_chunk"),
        help="Directory containing manifest.json and part_*.jsonl",
    )
    parser.add_argument(
        "--index-name",
        default="rag_chunks_idx",
        help="Override index name (otherwise manifest/default)",
    )
    parser.add_argument(
        "--key-prefix",
        default="rag:chunk:",
        help="Key prefix scoping the store ids enumerated for reconcile",
    )
    parser.add_argument(
        "--write-batch-size",
        type=int,
        default=1000,
        help="Vector store write batch size",
    )
    parser.add_argument(
        "--resume-from",
        type=int,
        default=None,
        help="Part number to resume from (inclusive). All parts with a lower "
        "part number are skipped and orphan deletion is disabled. "
        "E.g. --resume-from 41 starts at part_00041.jsonl.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = seed(
        export_dir=Path(args.export_dir),
        index_name=args.index_name,
        key_prefix=args.key_prefix,
        write_batch_size=args.write_batch_size,
        resume_from=args.resume_from,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

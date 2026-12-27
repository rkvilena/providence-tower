from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

root_path = Path(__file__).resolve().parents[2]

# Allow direct script execution: `uv run --extra embedding-cpu python core/embedding/embed.py`
if __package__ is None or __package__ == "":
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))

from core.embedding.embedding_service import EmbeddingService  # noqa: E402
from core.embedding.lineage import content_hash  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export chunk embeddings as JSONL parts + manifest.json"
    )
    parser.add_argument(
        "--input-dir",
        default=str(root_path / "data" / "chunked_md"),
        help="Directory containing *.chunked.md files",
    )
    parser.add_argument(
        "--output-dir",
        default=str(root_path / "data" / "embed_artifacts"),
        help="Directory for the JSONL parts and manifest.json",
    )
    parser.add_argument(
        "--model", default="BAAI/bge-small-en-v1.5", help="Embedding model name"
    )
    parser.add_argument(
        "--device", default=None, help="Embedding device, e.g. cpu, cuda, cuda:0"
    )
    parser.add_argument(
        "--batch-size", type=int, default=256, help="Embedding batch size"
    )
    parser.add_argument(
        "--write-part-size",
        type=int,
        default=256,
        help="Maximum rows per JSONL part file",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser


def _source_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root_path,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _chunker_info(input_dir: Path) -> tuple[str, dict[str, Any]]:
    manifest_path = input_dir / "chunk_manifest.json"
    if not manifest_path.exists():
        return "unknown", {}
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return "unknown", {}
    if not isinstance(entries, list):
        return "unknown", {}
    for entry in entries:
        if isinstance(entry, dict) and entry.get("chunker"):
            params = entry.get("params")
            return str(entry["chunker"]), params if isinstance(params, dict) else {}
    return "unknown", {}


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    start = time.perf_counter()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Start from a clean artifact set so stale parts never survive a re-run.
    for stale_part in output_dir.glob("part_*.jsonl"):
        stale_part.unlink()
    stale_manifest = output_dir / "manifest.json"
    if stale_manifest.exists():
        stale_manifest.unlink()

    service = EmbeddingService(
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
    )

    logger.info("Loading chunk documents from %s", input_dir)
    documents = service.load_documents_from_directory(input_dir)
    if not documents:
        raise RuntimeError(f"No chunk documents found in: {input_dir}")

    filtered_documents = service.filter_documents_for_embedding(documents)
    skipped_documents = len(documents) - len(filtered_documents)
    if skipped_documents:
        logger.info("Skipping %s chunks shorter than 60 characters", skipped_documents)
    if not filtered_documents:
        raise RuntimeError("No chunk documents met the minimum length requirement")

    chunker, chunker_config = _chunker_info(input_dir)

    logger.info(
        "Embedding %s chunks using model '%s'",
        len(filtered_documents),
        args.model,
    )

    parts: list[dict[str, Any]] = []
    buffer: list[dict[str, Any]] = []
    written_rows = 0
    part_index = 0
    vector_dim = 0

    def flush_part() -> None:
        nonlocal buffer, part_index, written_rows
        if not buffer:
            return
        part_index += 1
        file_name = f"part_{part_index:05d}.jsonl"
        with (output_dir / file_name).open("w", encoding="utf-8") as handle:
            for row in buffer:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        parts.append({"part": part_index, "file": file_name, "rows": len(buffer)})
        written_rows += len(buffer)
        logger.info(
            "Exported %s: %s rows (cumulative=%s)",
            file_name,
            len(buffer),
            written_rows,
        )
        buffer = []

    for batch_docs, batch_vectors in service.iter_embeddings_by_batch(
        documents,
        batch_size=args.batch_size,
    ):
        if batch_vectors.size == 0:
            continue
        if vector_dim == 0:
            vector_dim = int(batch_vectors.shape[1])

        for doc, vector in zip(batch_docs, batch_vectors, strict=False):
            buffer.append(
                {
                    "chunk_id": doc.chunk_id,
                    "page_id": doc.page_id,
                    "page_title": doc.page_title,
                    "section": doc.section,
                    "subsection": doc.subsection,
                    "source_file": doc.source_file,
                    "text": doc.text,
                    "embedding": vector.tolist(),
                    "content_hash": content_hash(doc),
                }
            )
            if len(buffer) >= args.write_part_size:
                flush_part()

    flush_part()

    if vector_dim == 0 or written_rows == 0:
        raise RuntimeError("No vectors generated from eligible documents")

    manifest = {
        "status": "ok",
        "mode": "embedding-artifact-export",
        "model_name": args.model,
        "normalize_embeddings": service.normalize_embeddings,
        "vector_dim": vector_dim,
        "device": args.device or "auto",
        "input_dir": str(input_dir),
        "export_dir": str(output_dir),
        "chunker": chunker,
        "chunker_config": chunker_config,
        "source_commit": _source_commit(),
        "created_at": datetime.now(UTC).isoformat(),
        "total_documents": len(documents),
        "eligible_documents": len(filtered_documents),
        "skipped_documents": skipped_documents,
        "written_rows": written_rows,
        "parts": parts,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": "embedding-artifact-export",
                "export_dir": str(output_dir),
                "manifest": str(manifest_path),
                "rows": written_rows,
                "vector_dim": vector_dim,
                "parts": len(parts),
                "elapsed_seconds": round(elapsed, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Seed the simulation fixture corpus into the configured vector store.

Importing this module does not open a Redis connection; ``main`` builds the
vector store lazily from the environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from simulation.fixtures.embedding import (  # noqa: E402
    EMBEDDING_DIMENSIONS,
    blend_vector,
    embed_text,
)
from simulation.fixtures.loader import (  # noqa: E402
    DEFAULT_FIXTURE_SET_PATH,
    load_fixture_set,
)


def build_chunk_vectors(record: dict[str, Any]) -> list[list[float]]:
    """Build one deterministic unit vector per chunk for ``record``."""
    base_vector = embed_text(record["planned_queries"][0])
    return [
        blend_vector(
            base_vector,
            float(chunk["target_similarity"]),
            str(chunk["chunk_id"]),
        )
        for chunk in record["chunks"]
    ]


def build_documents(records: list[dict[str, Any]]) -> list[Any]:
    """Build ChunkDocument objects for every fixture chunk."""
    from core.embedding.schema import ChunkDocument

    documents: list[ChunkDocument] = []
    for record in records:
        for chunk in record["chunks"]:
            documents.append(
                ChunkDocument(
                    chunk_id=str(chunk["chunk_id"]),
                    page_id=int(chunk.get("page_id", 0)),
                    page_title=str(chunk.get("page_title", "")),
                    section=str(chunk.get("section", "")),
                    subsection=str(chunk.get("subsection", "")),
                    source_file="simulation/fixtures/fixture_set.json",
                    text=str(chunk.get("text", "")),
                )
            )
    return documents


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture-set",
        default=str(DEFAULT_FIXTURE_SET_PATH),
        help="Path to the fixture set JSON file",
    )
    parser.add_argument("--index-name", default="rag_chunks_idx")
    parser.add_argument("--key-prefix", default="rag:chunk:")
    args = parser.parse_args(argv)

    import numpy as np

    from core.vector_store_factory import create_vector_store

    records = load_fixture_set(Path(args.fixture_set))
    documents = build_documents(records)
    vectors: list[list[float]] = []
    for record in records:
        vectors.extend(build_chunk_vectors(record))

    store = create_vector_store(
        index_name=args.index_name,
        key_prefix=args.key_prefix,
    )
    store.ensure_index(EMBEDDING_DIMENSIONS)
    written = store.upsert_documents(
        documents,
        np.asarray(vectors, dtype=np.float32),
    )

    summary = {
        "index_name": args.index_name,
        "records": len(records),
        "chunks": len(documents),
        "upserted": written,
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

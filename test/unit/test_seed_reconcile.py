"""Unit tests for the seeder's content-hash reconcile semantics."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.embedding.lineage import content_hash
from core.embedding.schema import ChunkDocument
from core.embedding.seed_embeddings import seed

DIM = 4


def make_row(chunk_id: str, text: str) -> dict:
    doc = ChunkDocument(
        chunk_id=chunk_id,
        page_id=1,
        page_title="Page",
        section="Sec",
        subsection="Sub",
        source_file="f.chunked.md",
        text=text,
    )
    return {
        "chunk_id": chunk_id,
        "page_id": 1,
        "page_title": "Page",
        "section": "Sec",
        "subsection": "Sub",
        "source_file": "f.chunked.md",
        "text": text,
        "embedding": [0.1] * DIM,
        "content_hash": content_hash(doc),
    }


def write_artifacts(export_dir: Path, parts: list[list[dict]]) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest_parts = []
    for index, rows in enumerate(parts, start=1):
        file_name = f"part_{index:05d}.jsonl"
        with (export_dir / file_name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        manifest_parts.append({"part": index, "file": file_name, "rows": len(rows)})
    manifest = {
        "status": "ok",
        "model_name": "BAAI/bge-small-en-v1.5",
        "vector_dim": DIM,
        "written_rows": sum(len(rows) for rows in parts),
        "parts": manifest_parts,
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class FakeStore:
    def __init__(self, ids=None, hashes=None) -> None:
        self.ids = set(ids or [])
        self.hashes = dict(hashes or {})
        self.ensure_calls: list[int] = []
        self.deleted: list[set[str]] = []
        self.upserted_docs: list[ChunkDocument] = []

    def ensure_index(self, dim: int) -> None:
        self.ensure_calls.append(dim)

    def list_ids(self) -> set[str]:
        return set(self.ids)

    def stored_hashes(self, ids) -> dict[str, str | None]:
        return {
            chunk_id: self.hashes[chunk_id]
            for chunk_id in ids
            if chunk_id in self.hashes
        }

    def delete_ids(self, ids) -> int:
        id_list = list(ids)
        self.deleted.append(set(id_list))
        removed = [chunk_id for chunk_id in id_list if chunk_id in self.ids]
        for chunk_id in removed:
            self.ids.discard(chunk_id)
            self.hashes.pop(chunk_id, None)
        return len(removed)

    def upsert_documents(self, documents, vectors, *, batch_size: int = 1000) -> int:
        for doc in documents:
            self.ids.add(doc.chunk_id)
            self.hashes[doc.chunk_id] = doc.content_hash
        self.upserted_docs.extend(documents)
        return len(documents)


def patched_factory(store: FakeStore):
    return patch(
        "core.embedding.seed_embeddings.create_vector_store", return_value=store
    )


def test_first_seed_upserts_all_rows(tmp_path):
    rows = [make_row("a", "text a"), make_row("b", "text b")]
    write_artifacts(tmp_path, [rows])
    store = FakeStore()

    with patched_factory(store) as factory:
        summary = seed(tmp_path)

    assert summary == {
        "status": "ok",
        "index_name": "rag_chunks_idx",
        "total": 2,
        "upserted": 2,
        "skipped": 0,
        "deleted": 0,
    }
    assert factory.call_args.kwargs["key_prefix"] == "rag:chunk:"
    assert store.ensure_calls == [DIM]


def test_identical_rerun_is_a_zero_write_noop(tmp_path):
    rows = [make_row("a", "text a"), make_row("b", "text b")]
    write_artifacts(tmp_path, [rows])
    store = FakeStore(
        ids={row["chunk_id"] for row in rows},
        hashes={row["chunk_id"]: row["content_hash"] for row in rows},
    )

    with patched_factory(store):
        summary = seed(tmp_path)

    assert summary["upserted"] == 0
    assert summary["deleted"] == 0
    assert summary["skipped"] == 2


def test_changed_hash_upserts_only_changed_rows(tmp_path):
    rows = [make_row("a", "text a"), make_row("b", "text b")]
    write_artifacts(tmp_path, [rows])
    store = FakeStore(
        ids={"a", "b"},
        hashes={"a": "stale-hash", "b": rows[1]["content_hash"]},
    )

    with patched_factory(store):
        summary = seed(tmp_path)

    assert summary["upserted"] == 1
    assert summary["skipped"] == 1
    assert summary["deleted"] == 0
    assert [doc.chunk_id for doc in store.upserted_docs] == ["a"]


def test_missing_stored_hash_counts_as_changed(tmp_path):
    rows = [make_row("a", "text a")]
    write_artifacts(tmp_path, [rows])
    store = FakeStore(ids={"a"}, hashes={})

    with patched_factory(store):
        summary = seed(tmp_path)

    assert summary["upserted"] == 1
    assert summary["skipped"] == 0


def test_orphan_is_deleted_only(tmp_path):
    rows = [make_row("a", "text a")]
    write_artifacts(tmp_path, [rows])
    store = FakeStore(
        ids={"a", "orphan"},
        hashes={"a": rows[0]["content_hash"], "orphan": "x"},
    )

    with patched_factory(store):
        summary = seed(tmp_path)

    assert summary["upserted"] == 0
    assert summary["deleted"] == 1
    assert "orphan" not in store.ids


def test_incomplete_artifact_set_raises_before_any_store_contact(tmp_path):
    rows = [make_row("a", "text a")]
    write_artifacts(tmp_path, [rows])
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["written_rows"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    store = FakeStore()
    with patched_factory(store) as factory:
        with pytest.raises(ValueError):
            seed(tmp_path)

    factory.assert_not_called()
    assert store.ensure_calls == []
    assert store.upserted_docs == []


def test_missing_part_file_raises_before_any_store_contact(tmp_path):
    rows = [make_row("a", "text a")]
    write_artifacts(tmp_path, [rows])
    (tmp_path / "part_00001.jsonl").unlink()

    store = FakeStore()
    with patched_factory(store) as factory:
        with pytest.raises(ValueError):
            seed(tmp_path)

    factory.assert_not_called()


def test_resume_from_skips_orphan_deletion(tmp_path):
    rows = [make_row("a", "text a")]
    write_artifacts(tmp_path, [rows])
    store = FakeStore(
        ids={"a", "orphan"},
        hashes={"a": rows[0]["content_hash"], "orphan": "x"},
    )

    with patched_factory(store):
        summary = seed(tmp_path, resume_from=1)

    assert summary["deleted"] == 0
    assert "orphan" in store.ids
    assert store.deleted == []

"""Unit tests for the embed lineage helpers and their use in EmbeddingService."""

from __future__ import annotations

import hashlib
from unittest.mock import patch

import numpy as np

from core.embedding.embedding_service import EmbeddingService
from core.embedding.lineage import content_hash, embedded_text
from core.embedding.schema import ChunkDocument


def make_doc(chunk_id: str = "1-0001", text: str = "x" * 80) -> ChunkDocument:
    return ChunkDocument(
        chunk_id=chunk_id,
        page_id=1,
        page_title="Page",
        section="Sec",
        subsection="Sub",
        source_file="f.chunked.md",
        text=text,
    )


def test_embedded_text_matches_documented_formula():
    doc = make_doc()

    assert embedded_text(doc) == (
        f"[Page: Page][Section: Sec][Subsection: Sub] {doc.text}"
    )


def test_content_hash_is_sha256_of_embedded_text():
    doc = make_doc()
    expected = hashlib.sha256(embedded_text(doc).encode("utf-8")).hexdigest()

    assert content_hash(doc) == expected
    assert len(content_hash(doc)) == 64


class FakeModel:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, texts, **kwargs):
        self.texts.extend(texts)
        return np.zeros((len(texts), 3), dtype=np.float32)


def make_service():
    fake = FakeModel()
    with patch("core.embedding.embedding_service.SentenceTransformer") as model_cls:
        model_cls.return_value = fake
        service = EmbeddingService(model_name="fake", batch_size=2)
    return service, fake


def test_iter_embeddings_embeds_the_lineage_text():
    service, fake = make_service()
    docs = [make_doc("1-0001"), make_doc("1-0002")]

    list(service.iter_embeddings_by_batch(docs))

    assert fake.texts == [embedded_text(doc) for doc in docs]


def test_embed_documents_embeds_the_lineage_text():
    service, fake = make_service()
    docs = [make_doc("1-0001")]

    service.embed_documents(docs)

    assert fake.texts == [embedded_text(doc) for doc in docs]

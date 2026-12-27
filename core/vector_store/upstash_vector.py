from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import httpx
import numpy as np

from core.embedding.schema import ChunkDocument
from core.vector_store.protocol import VectorStoreProtocol
from core.vector_store.search_result import VectorSearchResult

LOGGER = logging.getLogger(__name__)


class UpstashVectorStore(VectorStoreProtocol):
    """Upstash Vector HTTP-based vector store driver.

    Handles the 4 critical mismatches between local Redis Stack and
    Upstash's REST API:

    1. Flat HASH → nested JSON metadata
    2. Float32 bytes → Python float list
    3. RediSearch tag syntax → SQL-like filter expressions
    4. Cosine distance (0=perfect, ASC) → Cosine similarity (1=perfect, DESC)
    """

    def __init__(
        self,
        url: str,
        token: str,
        *,
        index_name: str = "rag_chunks_idx",
    ) -> None:
        self._url = url.rstrip("/")
        self._token = token
        self.index_name = index_name
        self._client = httpx.Client(
            base_url=self._url, headers=self._headers(), timeout=30
        )

    # ---- VectorStoreProtocol --------------------------------------------------

    def ensure_index(self, vector_dim: int) -> None:
        """Verify the Upstash index dimension (created on first upsert)."""
        resp = self._client.get("/info", timeout=10)
        if resp.status_code == 200:
            stored_dim = self._read_index_dimension(resp.json())
            if stored_dim is None:
                raise RuntimeError(
                    f"Upstash index '{self.index_name}' info has no readable "
                    "dimension; cannot verify embedding dimension"
                )
            if stored_dim != vector_dim:
                raise RuntimeError(
                    f"Upstash index '{self.index_name}' has embedding dim "
                    f"{stored_dim}, requested {vector_dim}"
                )
            LOGGER.info(
                "Upstash index '%s' reachable (dim=%s)", self.index_name, vector_dim
            )
        elif resp.status_code == 404:
            LOGGER.info(
                "Upstash index '%s' will be created on first upsert (dim=%s)",
                self.index_name,
                vector_dim,
            )
        else:
            LOGGER.warning("Upstash info returned %s: %s", resp.status_code, resp.text)

    def search_similar(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 20,
        filter_entities: list[str] | None = None,
    ) -> list[VectorSearchResult]:
        vector_list = np.asarray(query_vector, dtype=np.float32).tolist()
        payload: dict[str, Any] = {
            "vector": vector_list,
            "topK": top_k,
            "includeMetadata": True,
            "includeVectors": False,
        }
        filter_str = self._build_upstash_filter(filter_entities)
        if filter_str:
            payload["filter"] = filter_str

        resp = self._client.post("/query", json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return self._parse_upstash_results(data)

    def search_hybrid(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 20,
        filter_entities: list[str] | None = None,
    ) -> list[VectorSearchResult]:
        # Upstash Vector natively supports dense-only search.
        # Pass through to search_similar with optional filter.
        return self.search_similar(
            query_vector, top_k=top_k, filter_entities=filter_entities
        )

    def existing_ids(self, ids: Iterable[str]) -> set[str]:
        id_list = list(ids)
        if not id_list:
            return set()
        resp = self._client.post(
            "/fetch/",
            json={
                "ids": id_list,
                "includeMetadata": False,
                "includeVectors": False,
            },
            timeout=30,
        )
        resp.raise_for_status()
        fetched = resp.json().get("result") or []
        return {
            chunk_id
            for chunk_id, item in zip(id_list, fetched, strict=False)
            if item is not None
        }

    def delete_ids(self, ids: Iterable[str]) -> int:
        id_list = list(ids)
        if not id_list:
            return 0
        deleted = 0
        for start in range(0, len(id_list), 1000):
            batch = id_list[start : start + 1000]
            resp = self._client.post("/delete", json={"ids": batch}, timeout=30)
            resp.raise_for_status()
            deleted += self._deleted_count(resp.json(), len(batch))
        return deleted

    def stored_hashes(self, ids: Iterable[str]) -> dict[str, str | None]:
        id_list = list(ids)
        if not id_list:
            return {}
        hashes: dict[str, str | None] = {}
        for start in range(0, len(id_list), 1000):
            batch = id_list[start : start + 1000]
            resp = self._client.post(
                "/fetch/",
                json={
                    "ids": batch,
                    "includeMetadata": True,
                    "includeVectors": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            fetched = resp.json().get("result") or []
            for chunk_id, item in zip(batch, fetched, strict=False):
                if item is None:
                    continue
                value = (item.get("metadata") or {}).get("content_hash")
                hashes[chunk_id] = None if value is None else str(value)
        return hashes

    def list_ids(self) -> set[str]:
        ids: set[str] = set()
        cursor = "0"
        while True:
            resp = self._client.post(
                "/range/",
                json={
                    "cursor": cursor,
                    "limit": 1000,
                    "includeMetadata": False,
                    "includeVectors": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            result = resp.json().get("result") or {}
            for item in result.get("vectors") or []:
                vector_id = item.get("id")
                if vector_id is not None:
                    ids.add(str(vector_id))
            next_cursor = result.get("nextCursor") or ""
            if not next_cursor:
                break
            cursor = next_cursor
        return ids

    # ---- ingest helper --------------------------------------------------------

    def upsert_documents(
        self,
        documents: list[ChunkDocument],
        vectors: np.ndarray,
        *,
        batch_size: int = 1000,
    ) -> int:
        """Upsert documents into Upstash Vector.

        Each document is converted to Upstash's expected shape:
        ``{"id": str, "vector": float[], "metadata": {...}}``.
        """

        if len(documents) != len(vectors):
            raise ValueError("documents and vectors length mismatch")
        if not documents:
            return 0

        written = 0
        for start in range(0, len(documents), batch_size):
            batch_docs = documents[start : start + batch_size]
            batch_vecs = vectors[start : start + batch_size]
            items: list[dict[str, Any]] = []
            for doc, vec in zip(batch_docs, batch_vecs, strict=False):
                metadata: dict[str, Any] = {
                    "chunk_id": doc.chunk_id,
                    "page_id": doc.page_id,
                    "page_title": doc.page_title,
                    "section": doc.section or "",
                    "subsection": doc.subsection or "",
                    "source_file": doc.source_file,
                    "text": doc.text,
                }
                if doc.content_hash is not None:
                    metadata["content_hash"] = doc.content_hash
                items.append(
                    {
                        "id": f"{doc.chunk_id}",
                        "vector": np.asarray(vec, dtype=np.float32).tolist(),
                        "metadata": metadata,
                    }
                )
            resp = self._client.post("/upsert", json=items, timeout=60)
            resp.raise_for_status()
            written += len(items)
            LOGGER.debug("Upserted %d vectors to Upstash", len(items))

        return written

    # ---- internals ------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _deleted_count(data: Any, fallback: int) -> int:
        if isinstance(data, dict):
            result = data.get("result", data)
            if isinstance(result, dict) and isinstance(result.get("deleted"), int):
                return int(result["deleted"])
            if isinstance(result, int):
                return result
        return fallback

    @staticmethod
    def _read_index_dimension(data: Any) -> int | None:
        if not isinstance(data, dict):
            return None
        result = data.get("result", data)
        if not isinstance(result, dict):
            return None
        value = result.get("dimension")
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    def _build_upstash_filter(self, entities: list[str] | None) -> str | None:
        """Build an Upstash SQL-like filter expression from entity tokens.

        NOTE: Upstash Vector only supports SQL ``IN`` (exact match) on
        metadata fields, *not* full‑text containment like RediSearch's
        ``@text:()`` syntax.  Since the ``text`` metadata field contains
        full paragraphs (not short tags), using ``text IN (...)`` here
        would **always return zero results** — a paragraph never equals
        an entity token like ``"Edgar"`` exactly.

        To avoid silently killing all search results the entity pre‑filter
        is disabled for Upstash.  The dense vector similarity search alone
        provides adequate relevance.
        """
        return None

    def _parse_upstash_results(self, data: dict[str, Any]) -> list[VectorSearchResult]:
        """Parse Upstash query response into uniform ``VectorSearchResult``.

        Handles score inversion: Upstash returns cosine similarity
        (1 = perfect, 0 = worst, DESC) while the pipeline expects
        cosine distance (0 = perfect, higher = worse, ASC).
        We normalise: ``score = 1.0 - similarity``
        """
        results: list[VectorSearchResult] = []
        for item in data.get("result", []):
            metadata = item.get("metadata", {}) or {}
            upstash_score = float(item.get("score", 0.0))
            # Invert: similarity → distance (0 = perfect match)
            normalized_score = 1.0 - upstash_score

            results.append(
                VectorSearchResult(
                    key=str(item.get("id", "")),
                    score=max(0.0, normalized_score),  # clamp at 0
                    text=str(metadata.get("text", "")),
                    metadata={
                        "chunk_id": str(metadata.get("chunk_id", "")),
                        "page_id": str(metadata.get("page_id", "")),
                        "page_title": str(metadata.get("page_title", "")),
                        "section": str(metadata.get("section", "")) or None,
                        "subsection": str(metadata.get("subsection", "")) or None,
                        "source_file": str(metadata.get("source_file", "")) or None,
                    },
                )
            )
        return results

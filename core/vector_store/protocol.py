from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

import numpy as np

from core.vector_store.search_result import VectorSearchResult


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Structural subtyping interface for vector store drivers.

    Every concrete provider (local Redis Stack, Upstash Vector, …) must
    satisfy this contract so the RAG pipeline remains completely engine-
    agnostic.
    """

    def ensure_index(self, vector_dim: int) -> None:
        """Verify / build the vector index for the given dimension."""
        ...

    def search_similar(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 20,
        filter_entities: list[str] | None = None,
    ) -> list[VectorSearchResult]:
        """Dense vector similarity search.

        Parameters
        ----------
        query_vector:
            Query embedding (normalised float32 NumPy array).
        top_k:
            Maximum number of results to return.
        filter_entities:
            Optional list of entity tokens to filter on.  Each driver
            translates these into its own native filter syntax.

        Returns
        -------
        A list of ``VectorSearchResult`` sorted by score (ascending
        distance — 0 = perfect match).
        """
        ...

    def search_hybrid(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 20,
        filter_entities: list[str] | None = None,
    ) -> list[VectorSearchResult]:
        """Hybrid dense / keyword search.

        The default implementation forwards to ``search_similar``, but
        specialised drivers may override this to combine keyword and
        vector signals.
        """
        ...

    def existing_ids(self, ids: Iterable[str]) -> set[str]:
        """Return the subset of the given chunk IDs present in the store."""
        ...

    def delete_ids(self, ids: Iterable[str]) -> int:
        """Delete the given chunk IDs and return the number actually removed."""
        ...

    def stored_hashes(self, ids: Iterable[str]) -> dict[str, str | None]:
        """Read back stored ``content_hash`` values for the given chunk IDs.

        Returns one entry per id present in the store (absent ids are
        omitted); the value is the stored hash or ``None`` when the stored
        vector carries no hash.
        """
        ...

    def list_ids(self) -> set[str]:
        """Enumerate every chunk id stored under this index's key scope."""
        ...

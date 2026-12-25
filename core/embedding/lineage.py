"""Single source of truth for the embedded text of a chunk and its hash.

The breadcrumb prefix + body is exactly what gets embedded, so its SHA-256 is
the content fingerprint used by the seeder's reconcile.
"""

from __future__ import annotations

import hashlib

from core.embedding.schema import ChunkDocument


def embedded_text(doc: ChunkDocument) -> str:
    """Return the exact text embedded for ``doc`` (breadcrumb prefix + body)."""
    return (
        f"[Page: {doc.page_title}][Section: {doc.section}]"
        f"[Subsection: {doc.subsection}] {doc.text}"
    )


def content_hash(doc: ChunkDocument) -> str:
    """Return the SHA-256 hex digest of the embedded text of ``doc``."""
    return hashlib.sha256(embedded_text(doc).encode("utf-8")).hexdigest()

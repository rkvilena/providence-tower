"""RecursiveCharacterTextSplitter-based chunker variant.

Reuses all of :class:`MarkdownChunker` (block parsing, breadcrumbs, filtering,
sanitization, chunk ids, rendering) and overrides only the piece-splitting, so
the emitted ``chunked_md`` format stays identical to the markdown chunker.
"""

from __future__ import annotations

from core.chunking.markdown_chunker import MarkdownChunker


class RCTSChunker(MarkdownChunker):
    chunker_name = "rcts"

    def _splitter(self):
        # Imported lazily so the markdown chunking path stays dependency-free.
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        return RecursiveCharacterTextSplitter(
            chunk_size=self.max_chars,
            chunk_overlap=self.overlap_chars,
            length_function=len,
        )

    def _split_text_block(self, text: str) -> list[str]:
        if len(text) <= self.max_chars:
            return [text]
        pieces = self._splitter().split_text(text)
        return [piece.strip() for piece in pieces if piece.strip()]

    def _split_table_block(self, table_text: str) -> list[str]:
        if len(table_text) <= self.max_chars:
            return [table_text]
        pieces = self._splitter().split_text(table_text)
        return [piece.strip() for piece in pieces if piece.strip()]

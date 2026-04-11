"""Recursive character text splitter with overlap."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextChunk:
    """A chunk of text with associated metadata."""

    text: str
    metadata: dict[str, object] = field(default_factory=dict)


class RecursiveCharacterTextSplitter:
    """Split text recursively on a priority list of separators."""

    _SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 60) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def split_text(self, text: str) -> list[str]:
        """Return a list of text chunks, each at most chunk_size characters."""
        chunks = self._split(text, self._SEPARATORS)
        return [c for c in chunks if c.strip()]

    def split_documents(
        self, texts: list[str], metadatas: list[dict[str, object]]
    ) -> list[TextChunk]:
        """Split multiple texts and attach metadata to each resulting chunk."""
        result: list[TextChunk] = []
        for text, meta in zip(texts, metadatas):
            for idx, chunk_text in enumerate(self.split_text(text)):
                result.append(TextChunk(text=chunk_text, metadata={**meta, "chunk_index": idx}))
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        sep = separators[0] if separators else ""
        next_seps = separators[1:] if len(separators) > 1 else []

        if sep and sep in text:
            parts = text.split(sep)
        elif next_seps:
            return self._split(text, next_seps)
        else:
            # Hard split by characters
            return self._hard_split(text)

        chunks: list[str] = []
        current = ""
        for part in parts:
            joined = (current + sep + part) if current else part
            if len(joined) <= self.chunk_size:
                current = joined
            else:
                if current:
                    chunks.append(current)
                if len(part) > self.chunk_size:
                    sub = self._split(part, next_seps) if next_seps else self._hard_split(part)
                    if sub:
                        chunks.extend(sub[:-1])
                        current = sub[-1]
                    else:
                        current = ""
                else:
                    current = part
        if current:
            chunks.append(current)

        return self._add_overlap(chunks)

    def _hard_split(self, text: str) -> list[str]:
        """Split by characters when no separator works."""
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return [c for c in chunks if c.strip()]

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        """Re-merge adjacent chunks to ensure overlap between consecutive chunks."""
        if len(chunks) <= 1:
            return chunks
        result: list[str] = [chunks[0]]
        for chunk in chunks[1:]:
            prev = result[-1]
            overlap_text = prev[-self.chunk_overlap :] if self.chunk_overlap else ""
            candidate = overlap_text + " " + chunk if overlap_text else chunk
            if len(candidate) <= self.chunk_size:
                # Merge short chunks
                merged = prev + " " + chunk
                if len(merged) <= self.chunk_size:
                    result[-1] = merged
                    continue
            result.append(chunk)
        return result

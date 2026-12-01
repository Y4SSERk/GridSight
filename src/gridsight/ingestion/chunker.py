"""Structure-aware chunking and normalization for extracted document elements."""

from __future__ import annotations

import hashlib
import re

from gridsight.domain.models import ElementType, ExtractedChunk


def _suffix(idx: int) -> str:
    """Return a stable sub-chunk suffix: a..z, then z27, z28... (never non-alphanumeric)."""
    return chr(96 + idx) if 1 <= idx <= 26 else f"z{idx}"


class DocumentChunker:
    """Normalizes and bounds text paragraphs to standard token/character limits."""

    def __init__(self, max_chars_per_chunk: int = 1500, min_chars_per_chunk: int = 20) -> None:
        self.max_chars_per_chunk = max_chars_per_chunk
        self.min_chars_per_chunk = min_chars_per_chunk

    def process(self, raw_chunks: list[ExtractedChunk]) -> list[ExtractedChunk]:
        """Normalize whitespace, enforce chunk boundaries, and recompute hashes."""
        processed_chunks: list[ExtractedChunk] = []

        for chunk in raw_chunks:
            if chunk.element_type == ElementType.FIGURE:
                # Figures are preserved as discrete visual elements
                processed_chunks.append(chunk)
                continue

            if chunk.element_type == ElementType.TABLE_ROW:
                # Table rows are already bounded discrete elements
                processed_chunks.append(chunk)
                continue

            # Text paragraph processing: split if excessively long
            text = self._clean_text(chunk.content_text)
            if len(text) < self.min_chars_per_chunk:
                continue

            if len(text) <= self.max_chars_per_chunk:
                chunk.content_text = text
                chunk.content_hash_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
                processed_chunks.append(chunk)
            else:
                # Split large paragraphs on sentence boundaries
                sub_chunks = self._split_paragraph(chunk, text)
                processed_chunks.extend(sub_chunks)

        return processed_chunks

    def _split_paragraph(self, base_chunk: ExtractedChunk, text: str) -> list[ExtractedChunk]:
        """Split a long paragraph into sentence-aligned sub-chunks."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sub_chunks: list[ExtractedChunk] = []

        current_parts: list[str] = []
        current_len = 0
        sub_idx = 1

        for sentence in sentences:
            sentence_len = len(sentence)
            if current_len + sentence_len > self.max_chars_per_chunk and current_parts:
                part_text = " ".join(current_parts).strip()
                sub_id = f"{base_chunk.element_id}-{_suffix(sub_idx)}"  # e.g. -a, -b
                sub_chunks.append(
                    ExtractedChunk(
                        element_id=sub_id,
                        element_type=base_chunk.element_type,
                        page_number=base_chunk.page_number,
                        content_text=part_text,
                        structured_data=dict(base_chunk.structured_data),
                        content_hash_sha256=hashlib.sha256(part_text.encode("utf-8")).hexdigest(),
                    )
                )
                current_parts = [sentence]
                current_len = sentence_len
                sub_idx += 1
            else:
                current_parts.append(sentence)
                current_len += sentence_len

        if current_parts:
            part_text = " ".join(current_parts).strip()
            sub_id = (
                f"{base_chunk.element_id}-{_suffix(sub_idx)}"
                if sub_idx > 1
                else base_chunk.element_id
            )
            sub_chunks.append(
                ExtractedChunk(
                    element_id=sub_id,
                    element_type=base_chunk.element_type,
                    page_number=base_chunk.page_number,
                    content_text=part_text,
                    structured_data=dict(base_chunk.structured_data),
                    content_hash_sha256=hashlib.sha256(part_text.encode("utf-8")).hexdigest(),
                )
            )

        return sub_chunks

    def _clean_text(self, text: str) -> str:
        """Normalize line breaks and repeated whitespace."""
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
        cleaned = "\n".join(lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

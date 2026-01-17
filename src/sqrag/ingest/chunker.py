"""Text chunking for document processing."""

from __future__ import annotations

from dataclasses import dataclass

from .pdf_loader import Document


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    text: str
    source: str
    page_number: int
    chunk_index: int
    total_chunks: int

    @property
    def metadata(self) -> dict:
        """Return chunk metadata as a dictionary."""
        return {
            "source": self.source,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
        }

    @property
    def chunk_id(self) -> str:
        """Generate a unique ID for this chunk."""
        return f"{self.source}_p{self.page_number}_c{self.chunk_index}"


class TextChunker:
    """Split documents into overlapping chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """Initialize the text chunker.

        Args:
            chunk_size: Target size of each chunk in tokens (approximate).
            chunk_overlap: Number of tokens to overlap between chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Approximate tokens as words (rough estimate: 1 token ~= 0.75 words)
        self._chars_per_token = 4

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk a list of documents.

        Args:
            documents: List of Document objects to chunk.

        Returns:
            List of Chunk objects.
        """
        all_chunks = []

        for doc in documents:
            chunks = self.chunk_text(doc)
            all_chunks.extend(chunks)

        return all_chunks

    def chunk_text(self, document: Document) -> list[Chunk]:
        """Split a document's text into overlapping chunks.

        Args:
            document: Document to chunk.

        Returns:
            List of Chunk objects.
        """
        text = document.text
        chunk_char_size = self.chunk_size * self._chars_per_token
        overlap_char_size = self.chunk_overlap * self._chars_per_token

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            # Find end of chunk
            end = start + chunk_char_size

            # Try to end at a sentence boundary if possible
            if end < len(text):
                end = self._find_break_point(text, end, chunk_char_size)

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=document.source,
                        page_number=document.page_number,
                        chunk_index=chunk_index,
                        total_chunks=0,  # Will be updated after
                    )
                )
                chunk_index += 1

            # Move start position, accounting for overlap
            start = end - overlap_char_size
            if start <= chunks[-1].chunk_index if chunks else 0:
                start = end  # Prevent infinite loop

        # Update total_chunks for all chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total

        return chunks

    def _find_break_point(self, text: str, position: int, max_lookback: int) -> int:
        """Find a good break point near the target position.

        Tries to break at sentence boundaries (. ! ?) or paragraph breaks.

        Args:
            text: The text to search.
            position: Target position.
            max_lookback: Maximum characters to look back for a break point.

        Returns:
            Best break position found.
        """
        # Look for paragraph break first (double newline)
        lookback_start = max(0, position - max_lookback // 4)
        paragraph_break = text.rfind("\n\n", lookback_start, position)
        if paragraph_break != -1:
            return paragraph_break + 2

        # Look for sentence ending punctuation
        for punct in [". ", "! ", "? ", ".\n", "!\n", "?\n"]:
            break_pos = text.rfind(punct, lookback_start, position)
            if break_pos != -1:
                return break_pos + len(punct)

        # Fall back to any whitespace
        space_pos = text.rfind(" ", lookback_start, position)
        if space_pos != -1:
            return space_pos + 1

        # No good break found, just return original position
        return min(position, len(text))

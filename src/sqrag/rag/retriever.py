"""Document retrieval from vector store."""

from __future__ import annotations

from dataclasses import dataclass

from ..vectorstore.store import VectorStore


@dataclass
class RetrievalResult:
    """Result from document retrieval."""

    text: str
    source: str
    page_number: int
    similarity: float

    def format_citation(self) -> str:
        """Format a citation string for this result."""
        return f"[{self.source}, Page {self.page_number}]"

    def format_with_citation(self) -> str:
        """Format the text with its citation."""
        return f"{self.text}\n— {self.format_citation()}"


class Retriever:
    """Retrieve relevant document chunks for a query."""

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        """Initialize the retriever.

        Args:
            vector_store: VectorStore instance to search.
            top_k: Number of results to retrieve.
        """
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Retrieve relevant chunks for a query.

        Args:
            query: The query to search for.
            top_k: Optional override for number of results.

        Returns:
            List of RetrievalResult objects.
        """
        k = top_k if top_k is not None else self.top_k

        results = self.vector_store.search(query, top_k=k)

        retrieval_results = []
        for result in results:
            retrieval_results.append(
                RetrievalResult(
                    text=result["text"],
                    source=result["metadata"].get("source", "Unknown"),
                    page_number=result["metadata"].get("page_number", 0),
                    similarity=result["similarity"],
                )
            )

        return retrieval_results

    def format_context(self, results: list[RetrievalResult]) -> str:
        """Format retrieval results as context for the LLM.

        Args:
            results: List of RetrievalResult objects.

        Returns:
            Formatted context string.
        """
        if not results:
            return "No relevant policy documents found."

        context_parts = []
        for i, result in enumerate(results, start=1):
            context_parts.append(
                f"[Document {i}] Source: {result.source}, Page {result.page_number}\n"
                f"{result.text}"
            )

        return "\n\n---\n\n".join(context_parts)

    def get_sources(self, results: list[RetrievalResult]) -> list[str]:
        """Get unique source documents from results.

        Args:
            results: List of RetrievalResult objects.

        Returns:
            List of unique source document names.
        """
        sources = set()
        for result in results:
            sources.add(result.source)
        return sorted(sources)

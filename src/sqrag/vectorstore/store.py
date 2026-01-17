"""ChromaDB vector store operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from ..ingest.chunker import Chunk


class VectorStore:
    """Manage ChromaDB vector store for document embeddings."""

    def __init__(
        self,
        persist_dir: Path | str,
        embedding_model: str = "all-MiniLM-L6-v2",
        collection_name: str = "policy_documents",
    ):
        """Initialize the vector store.

        Args:
            persist_dir: Directory to persist the ChromaDB database.
            embedding_model: Name of the sentence-transformers model to use.
            collection_name: Name of the ChromaDB collection.
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_model_name = embedding_model
        self.collection_name = collection_name

        # Initialize embedding model
        self._embedder = SentenceTransformer(embedding_model)

        # Initialize ChromaDB client with persistent storage (new API)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))

        # Get or create the collection
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 100) -> int:
        """Add chunks to the vector store.

        Args:
            chunks: List of Chunk objects to add.
            batch_size: Number of chunks to process at once.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        total_added = 0

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            ids = [chunk.chunk_id for chunk in batch]
            texts = [chunk.text for chunk in batch]
            metadatas = [chunk.metadata for chunk in batch]

            # Generate embeddings
            embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()

            # Add to collection
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            total_added += len(batch)

        return total_added

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict]:
        """Search for relevant chunks.

        Args:
            query: The search query.
            top_k: Number of results to return.
            filter_metadata: Optional metadata filters.

        Returns:
            List of results with text, metadata, and similarity score.
        """
        # Generate query embedding
        query_embedding = self._embedder.encode([query], show_progress_bar=False).tolist()

        # Search the collection
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )

        # Format results
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                result = {
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0,
                    "similarity": 1 - results["distances"][0][i] if results["distances"] else 1.0,
                }
                formatted_results.append(result)

        return formatted_results

    def get_collection_stats(self) -> dict:
        """Get statistics about the collection.

        Returns:
            Dictionary with collection statistics.
        """
        count = self._collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "embedding_model": self.embedding_model_name,
            "persist_dir": str(self.persist_dir),
        }

    def clear(self) -> None:
        """Clear all documents from the collection."""
        # Delete and recreate the collection
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks from a specific source document.

        Args:
            source: The source filename to delete.

        Returns:
            Number of chunks deleted (approximate).
        """
        # Get IDs of documents with this source
        results = self._collection.get(
            where={"source": source},
            include=[],
        )

        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            return len(results["ids"])

        return 0

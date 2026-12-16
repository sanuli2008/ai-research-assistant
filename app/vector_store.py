"""
vector_store.py - Step 4: store chunk vectors and search them by meaning.

ChromaDB is a vector database: you give it vectors + the original text,
and later ask "which stored vectors are closest to this query vector?".
It saves everything to data/chroma_db so it survives restarts.
"""
import chromadb

from app import config

COLLECTION_NAME = "documents"


class VectorStore:
    def __init__(self, path: str | None = None):
        self.client = chromadb.PersistentClient(path=str(path or config.CHROMA_DIR))
        # "cosine" = measure similarity by the angle between vectors
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.add(
            ids=[f"{c['source']}::{c['chunk_index']}" for c in chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
        )

    def delete_source(self, source: str) -> None:
        """Remove every chunk that came from one document."""
        self.collection.delete(where={"source": source})

    def list_sources(self) -> list[dict]:
        """Return each stored document name with its number of chunks."""
        data = self.collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in data["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return [{"name": name, "chunks": n} for name, n in sorted(counts.items())]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        sources: list[str] | None = None,
    ) -> list[dict]:
        """
        Find the top_k chunks most similar to the query.
        `sources` optionally limits the search to some documents.
        """
        if self.collection.count() == 0:
            return []

        where = None
        if sources:
            where = {"source": {"$in": sources}}

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for text, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append({
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                # Chroma returns cosine *distance* (0 = identical).
                # similarity = 1 - distance is easier to read (1 = identical).
                "similarity": round(1 - dist, 4),
            })
        return hits

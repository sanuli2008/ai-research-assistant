"""Tests for app/vector_store.py.
Uses tiny fake 3-number vectors instead of real embeddings, so no model is needed."""
from app.vector_store import VectorStore


def test_vector_store_search_and_delete(tmp_path):
    store = VectorStore(path=tmp_path)
    chunks = [
        {"text": "about cats", "source": "a.pdf", "page": 1, "chunk_index": 0},
        {"text": "about dogs", "source": "b.pdf", "page": 2, "chunk_index": 0},
    ]
    store.add_chunks(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    hits = store.search([0.9, 0.1, 0.0], top_k=1)
    assert hits[0]["source"] == "a.pdf" and hits[0]["similarity"] > 0.9

    hits = store.search([0.9, 0.1, 0.0], top_k=2, sources=["b.pdf"])
    assert [h["source"] for h in hits] == ["b.pdf"]

    store.delete_source("a.pdf")
    assert store.list_sources() == [{"name": "b.pdf", "chunks": 1}]

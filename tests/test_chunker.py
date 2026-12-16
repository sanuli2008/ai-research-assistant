"""Tests for app/chunker.py - run with: pytest"""
import pytest

from app.chunker import chunk_pages


def make_page(n_words, page=1):
    return {"page": page, "text": " ".join(f"w{i}" for i in range(n_words))}


def test_short_page_is_one_chunk():
    chunks = chunk_pages([make_page(10)], "doc.pdf", chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0]["page"] == 1 and chunks[0]["source"] == "doc.pdf"


def test_overlap_repeats_words():
    chunks = chunk_pages([make_page(8)], "doc", chunk_size=5, overlap=2)
    assert chunks[0]["text"] == "w0 w1 w2 w3 w4"
    assert chunks[1]["text"] == "w3 w4 w5 w6 w7"
    assert len(chunks) == 2  # no tiny leftover chunk


def test_chunks_keep_page_numbers():
    chunks = chunk_pages([make_page(5, 1), make_page(5, 2)], "doc", chunk_size=10, overlap=2)
    assert [c["page"] for c in chunks] == [1, 2]


def test_empty_pages_are_skipped():
    assert chunk_pages([{"page": 1, "text": ""}], "doc") == []


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_pages([make_page(10)], "doc", chunk_size=5, overlap=5)

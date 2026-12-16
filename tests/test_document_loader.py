"""Tests for app/document_loader.py - run with: pytest"""
import pytest

from app.document_loader import clean_text, load_document


def test_clean_text():
    assert clean_text("infor-\nmation   is\n\nhere") == "information is here"


def test_load_txt(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("Hello   world\nsecond line")
    assert load_document(f) == [{"page": 1, "text": "Hello world second line"}]


def test_unsupported_file(tmp_path):
    f = tmp_path / "image.png"
    f.write_bytes(b"x")
    with pytest.raises(ValueError):
        load_document(f)

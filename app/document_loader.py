"""
document_loader.py - Step 1 of the pipeline: get plain text out of files.

We keep the page number with every piece of text, because later we want to
cite sources like "paper.pdf, page 4".
"""
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_document(path: str | Path) -> list[dict]:
    """
    Read a document and return a list of pages:
        [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]
    Text files are treated as a single page.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, TXT or MD.")

    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""   # scanned pages return no text
            pages.append({"page": i, "text": clean_text(text)})
        return pages

    # .txt / .md
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"page": 1, "text": clean_text(text)}]


def clean_text(text: str) -> str:
    """Remove extra spaces and broken line endings that PDFs often contain."""
    # Join words split by a hyphen at the end of a line: "infor-\nmation" -> "information"
    text = text.replace("-\n", "")
    # Collapse all whitespace (newlines, tabs, double spaces) into single spaces
    return " ".join(text.split())

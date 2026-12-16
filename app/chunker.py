"""
chunker.py - Step 2: split long text into small, overlapping chunks.

Why chunk?
  * Embedding models work best on short passages (a few hundred words).
  * We only want to send the *relevant* parts of a document to the LLM.

Why overlap?
  * If an important sentence sits on the border between two chunks,
    overlap makes sure it appears whole in at least one of them.

Example with chunk_size=5, overlap=2 (in words):
  text:    w1 w2 w3 w4 w5 w6 w7 w8
  chunk 1: w1 w2 w3 w4 w5
  chunk 2:          w4 w5 w6 w7 w8
"""


def chunk_pages(
    pages: list[dict],
    source: str,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict]:
    """
    Split each page into chunks of `chunk_size` words, with `overlap` words
    repeated between neighbouring chunks. Chunks never cross page borders,
    so every chunk has exactly one page number for citations.

    Returns: [{"text", "source", "page", "chunk_index"}, ...]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    step = chunk_size - overlap  # how far the window moves each time
    chunks = []

    for page in pages:
        words = page["text"].split()
        if not words:
            continue  # empty page (e.g. an image-only page)

        for start in range(0, len(words), step):
            window = words[start:start + chunk_size]
            chunks.append({
                "text": " ".join(window),
                "source": source,
                "page": page["page"],
                "chunk_index": len(chunks),
            })
            # Stop once this window reached the end of the page,
            # otherwise we'd create a tiny duplicate chunk at the end.
            if start + chunk_size >= len(words):
                break

    return chunks

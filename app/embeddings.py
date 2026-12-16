"""
embeddings.py - Step 3: turn text into vectors (lists of numbers).

An embedding captures the *meaning* of a text. Texts with similar meaning
get vectors that point in a similar direction, even if they use different
words ("car" vs "vehicle").

We use sentence-transformers' all-MiniLM-L6-v2:
  * free, runs on your own laptop (no API key)
  * produces 384 numbers per text
  * downloads once (~90 MB) the first time it runs
"""
from functools import lru_cache

from app import config


@lru_cache(maxsize=1)
def _get_model():
    """Load the model only once and reuse it (loading is slow)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts. normalize_embeddings=True scales every vector to
    length 1, so cosine similarity becomes a simple dot product.
    """
    if not texts:
        return []
    model = _get_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single question."""
    return embed_texts([text])[0]

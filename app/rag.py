"""
rag.py - The heart of the project: connects all the steps.

INGEST (when a document is uploaded):
    file -> load text -> chunk -> embed -> store in ChromaDB

ASK (when a question comes in):
    question -> embed -> search ChromaDB -> keep relevant chunks
             -> build prompt with numbered sources -> LLM -> answer + citations
"""
from pathlib import Path

from app import config
from app.chunker import chunk_pages
from app.document_loader import load_document
from app.embeddings import embed_query, embed_texts
from app.llm import generate
from app.vector_store import VectorStore

NOT_FOUND_MESSAGE = "I couldn't find information about this in the uploaded documents."

SYSTEM_PROMPT = f"""You are a research assistant that answers questions using ONLY the provided sources.

Rules:
1. Use only information from the sources. Do not use outside knowledge.
2. After each fact, cite its source number in square brackets, e.g. [1] or [2][3].
3. If the sources do not contain the answer, reply exactly: "{NOT_FOUND_MESSAGE}"
4. Be clear and concise."""

_store: VectorStore | None = None


def get_store() -> VectorStore:
    """Create the vector store once and reuse it."""
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


# ---------------------------------------------------------------- INGEST
def ingest_document(path: str | Path, source_name: str | None = None) -> dict:
    path = Path(path)
    source = source_name or path.name

    pages = load_document(path)
    chunks = chunk_pages(pages, source, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        raise ValueError(
            "No text found in this document. It may be a scanned PDF (images only)."
        )

    store = get_store()
    store.delete_source(source)  # re-uploading the same file replaces it
    embeddings = embed_texts([c["text"] for c in chunks])
    store.add_chunks(chunks, embeddings)

    return {"document": source, "pages": len(pages), "chunks": len(chunks)}


# ---------------------------------------------------------------- RETRIEVE
def retrieve(question: str, top_k: int | None = None, sources: list[str] | None = None) -> list[dict]:
    """Return relevant chunks, dropping ones below the similarity threshold."""
    hits = get_store().search(embed_query(question), top_k or config.TOP_K, sources)
    return [h for h in hits if h["similarity"] >= config.MIN_SIMILARITY]


def build_prompt(question: str, hits: list[dict]) -> str:
    """Put the retrieved chunks into the prompt as numbered sources."""
    blocks = [
        f"[{i}] (from {h['source']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    ]
    return "SOURCES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}\n\nANSWER:"


# ---------------------------------------------------------------- ASK
def answer_question(question: str, top_k: int | None = None, sources: list[str] | None = None) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty.")

    hits = retrieve(question, top_k, sources)

    # Nothing relevant found -> don't call the LLM at all (prevents made-up answers)
    if not hits:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "found": False}

    answer = generate(SYSTEM_PROMPT, build_prompt(question, hits))

    return {
        "answer": answer,
        "found": NOT_FOUND_MESSAGE not in answer,
        "sources": [
            {
                "number": i,
                "document": h["source"],
                "page": h["page"],
                "similarity": h["similarity"],
                "excerpt": h["text"][:300] + ("..." if len(h["text"]) > 300 else ""),
            }
            for i, h in enumerate(hits, start=1)
        ],
    }

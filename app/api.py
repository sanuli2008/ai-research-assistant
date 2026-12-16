"""
api.py - REST API with FastAPI.

The frontend (or any other app) talks to the RAG system through these URLs:

    GET    /health                 -> is the server running?
    POST   /documents              -> upload a document
    GET    /documents              -> list uploaded documents
    DELETE /documents/{name}       -> remove a document
    POST   /ask                    -> ask a question

Run:  uvicorn app.api:app --reload
Docs: open http://localhost:8000/docs in your browser (auto-generated!)
"""
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config, rag
from app.document_loader import SUPPORTED_EXTENSIONS
from app.llm import LLMError

app = FastAPI(
    title="AI Research Assistant API",
    description="Upload documents and ask questions answered with citations (RAG).",
    version="1.0.0",
)


# ---- Request / response shapes (Pydantic checks the data for us) ----
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What dataset did the authors use?"])
    top_k: int | None = Field(None, ge=1, le=10)
    documents: list[str] | None = None  # limit search to these documents


class Source(BaseModel):
    number: int
    document: str
    page: int
    similarity: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[Source]


# ---- Endpoints ----
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name  # strip any folder path for safety
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, "Only PDF, TXT and MD files are supported.")

    save_path = config.UPLOAD_DIR / filename
    with save_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        return rag.ingest_document(save_path, filename)
    except ValueError as exc:
        save_path.unlink(missing_ok=True)
        raise HTTPException(400, str(exc))


@app.get("/documents")
def list_documents():
    return rag.get_store().list_sources()


@app.delete("/documents/{name}")
def delete_document(name: str):
    rag.get_store().delete_source(name)
    (config.UPLOAD_DIR / Path(name).name).unlink(missing_ok=True)
    return {"deleted": name}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return rag.answer_question(req.question, req.top_k, req.documents)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except LLMError as exc:
        raise HTTPException(503, str(exc))

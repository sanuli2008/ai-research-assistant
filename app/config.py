"""
config.py - All settings in one place.

Values come from the .env file (see .env.example). If a value is missing,
the default written here is used. Keeping settings here means you can
experiment (e.g. change chunk size) without touching the rest of the code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads the .env file into environment variables

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"      # uploaded documents are saved here
CHROMA_DIR = DATA_DIR / "chroma_db"    # the vector database lives here

# ---- LLM (Groq, free tier) ----
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Model names change over time. Check https://console.groq.com/docs/models
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# ---- Embeddings (runs locally, free) ----
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ---- Chunking ----
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))        # words per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))   # words shared between neighbouring chunks

# ---- Retrieval ----
TOP_K = int(os.getenv("TOP_K", "4"))                    # how many chunks to give the LLM
# Chunks less similar than this are ignored. If nothing passes,
# the app says "not found" instead of letting the LLM guess.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.30"))

# ---- Frontend ----
API_URL = os.getenv("API_URL", "http://localhost:8000")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

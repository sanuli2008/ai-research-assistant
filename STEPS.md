# 🧭 Build Guide — AI Research Assistant (RAG)

This guide takes you from an empty folder to a finished project on GitHub,
**one small stage at a time**. Every stage has:

- 📖 **What it does**, in plain English
- 📁 **Which file(s)** to add from the zip
- ▶️ **Try it**, a small test so you *see* it working
- ✅ **Commit**, the exact git commands to run

> **Golden rule:** don't copy the whole zip into your repo at once.
> Add one stage, read the file, run the "Try it", then commit.
> If you can't explain a file in your own words, stop and ask before moving on.
> That's what makes this *your* project, and your commit history will
> honestly show how you built it.

---

## Stage 0: Set up your tools (≈30 min)

**Install (if you don't have them):**
- Python 3.10 or newer → `python --version`
- Git → `git --version`
- VS Code (or any editor)
- A GitHub account

**Create the GitHub repo**
1. On GitHub: **New repository** → name `ai-research-assistant` → Public → **don't** tick "Add README" → Create.
2. On your laptop:

```bash
mkdir ai-research-assistant
cd ai-research-assistant
git init
git branch -M main
git remote add origin https://github.com/<your-username>/ai-research-assistant.git
```

**Copy from the zip:** `.gitignore`, `.env.example`, `requirements.txt`, `pytest.ini`,
and the empty folders `app/`, `data/uploads/.gitkeep`. Create an empty `app/__init__.py`.

**Create a virtual environment and install packages**
```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```
(The first install takes a while because sentence-transformers brings in PyTorch.)

**Get your free Groq key**
1. Go to https://console.groq.com, sign up (no credit card).
2. **API Keys → Create API Key** → copy it.
3. `cp .env.example .env` (Windows: `copy .env.example .env`), open `.env`, paste your key.

> ⚠️ `.env` is in `.gitignore`, so your key will **never** be uploaded. Never paste
> your key into any other file.

📖 **Why a virtual environment?** It keeps this project's packages separate from
other projects, so versions don't clash.

✅ **Commit**
```bash
git add .
git commit -m "Initial project setup: dependencies, gitignore, env template"
git push -u origin main
```
Check on GitHub that `.env` is **not** there.

---

## Stage 1: Settings (`app/config.py`)

📖 One place for all settings (paths, model names, chunk size...). Values come from
`.env`; if missing, defaults are used. Later you'll change `CHUNK_SIZE` without
touching any other code.

📁 Add `app/config.py`.

▶️ **Try it**
```bash
python -c "from app import config; print(config.CHUNK_SIZE, config.GROQ_MODEL, bool(config.GROQ_API_KEY))"
```
You should see `300 openai/gpt-oss-120b True`. (`True` means your key was found.)

✅ `git add app/config.py && git commit -m "Add central configuration"`

---

## Stage 2: Read documents (`app/document_loader.py`)

📖 **The first step of RAG is getting text out of files.** `pypdf` reads each PDF
page. We keep the **page number** with the text so we can cite it later.
`clean_text` removes the messy line breaks PDFs contain.

📁 Add `app/document_loader.py`.

▶️ **Try it:** put any PDF (e.g. a lecture slide deck) in `data/uploads/`:
```bash
python -c "from app.document_loader import load_document; p = load_document('data/uploads/YOURFILE.pdf'); print(len(p), 'pages'); print(p[0]['text'][:500])"
```

❓ **Check yourself:** what happens with a scanned PDF? (Answer: pages come back
empty, because they're images, not text.)

✅ `git add app/document_loader.py && git commit -m "Add PDF/TXT document loader with page tracking"`

---

## Stage 3: Chunking (`app/chunker.py`) + tests

📖 A whole document is too long to send to an AI, and too broad to search well.
We cut it into **chunks** of ~300 words. Neighbouring chunks **overlap** by 50
words, so a sentence on the border isn't cut in half and lost.

```
chunk_size=5, overlap=2
words:   w1 w2 w3 w4 w5 w6 w7 w8
chunk 1: w1 w2 w3 w4 w5
chunk 2:          w4 w5 w6 w7 w8
```

📁 Add `app/chunker.py`, `tests/__init__.py`, `tests/test_chunker.py`, `tests/test_document_loader.py`.

▶️ **Try it**
```bash
python -c "from app.document_loader import load_document; from app.chunker import chunk_pages; c = chunk_pages(load_document('data/uploads/YOURFILE.pdf'), 'x', 300, 50); print(len(c), 'chunks'); print(c[0])"
pytest
```
All tests should pass. Open `tests/test_chunker.py` and read the tests.
They show exactly what the chunker should do.

❓ **Check yourself:** why do chunks never cross a page border? (So each chunk has
exactly one page number for its citation.)

✅ `git add app/chunker.py tests && git commit -m "Add overlapping text chunker with unit tests"`

---

## Stage 4: Embeddings (`app/embeddings.py`) ⭐ key concept

📖 An **embedding** turns text into a list of numbers (384 of them here) that
captures its *meaning*. Similar meanings → similar numbers, even with different
words. This is how we search by meaning instead of keywords.

We use `all-MiniLM-L6-v2`: free, runs on your laptop, no API key. It downloads
once (~90 MB).

📁 Add `app/embeddings.py`.

▶️ **Try it: see meaning-based similarity yourself:**
```python
# save as try_embeddings.py in the project root, run: python try_embeddings.py
from app.embeddings import embed_texts
import numpy as np

a, b, c = embed_texts([
    "The cat sat on the mat",
    "A kitten was resting on the rug",
    "Stock markets fell sharply today",
])
print("cat vs kitten :", round(float(np.dot(a, b)), 3))   # high
print("cat vs stocks :", round(float(np.dot(a, c)), 3))   # low
```
"Cat" and "kitten" score high even though they share almost no words. **This is
the magic of RAG.** (Delete `try_embeddings.py` afterwards, or keep it out of git.)

❓ **Check yourself:** why `normalize_embeddings=True`? (All vectors get length 1,
so cosine similarity = a simple dot product.)

✅ `git add app/embeddings.py && git commit -m "Add local sentence-transformer embeddings"`

---

## Stage 5: Vector database (`app/vector_store.py`)

📖 **ChromaDB** stores each chunk's vector, text, document name and page. Given a
question's vector, it quickly returns the closest chunks. It saves to
`data/chroma_db/`, so data survives restarts. Chroma gives a *distance*
(0 = identical); we convert it to *similarity* = 1 − distance (1 = identical).

📁 Add `app/vector_store.py` and `tests/test_vector_store.py`.

▶️ **Try it:** run `pytest`. The vector store test adds two fake chunks, searches, filters
by document and deletes. Read it to see how the store is used.

✅ `git add app/vector_store.py tests/test_vector_store.py && git commit -m "Add ChromaDB vector store with search, filter and delete"`

---

## Stage 6: The LLM (`app/llm.py`)

📖 Sends a **system prompt** (rules for the AI) and a **user prompt** (the
question + sources) to Groq and returns the reply. It's in its own file so you
could swap Groq for another provider by changing only this file.

Low `temperature` (0.2) = more factual, less creative.

📁 Add `app/llm.py`.

▶️ **Try it**
```bash
python -c "from app.llm import generate; print(generate('You are helpful.', 'Explain RAG in one sentence.'))"
```
If you get a model error, open https://console.groq.com/docs/models, pick a
current model and set `GROQ_MODEL=...` in `.env`.

✅ `git add app/llm.py && git commit -m "Add Groq LLM client"`

---

## Stage 7: The RAG pipeline (`app/rag.py`) ⭐ the heart of the project

📖 Connects everything:

```
UPLOAD:  file → load → chunk → embed → store
ASK:     question → embed → search → keep chunks above MIN_SIMILARITY
              ├─ none left → "not found" (the LLM is never called)
              └─ else → prompt with numbered sources [1] [2]... → LLM → answer + citations
```

Read `SYSTEM_PROMPT`. It tells the AI to use **only** the sources, cite them,
and say "not found" if the answer isn't there. **This is how we reduce
hallucination**, together with the similarity threshold.

📁 Add `app/rag.py`.

▶️ **Try it: your first real RAG answer:**
```bash
python -c "from app import rag; print(rag.ingest_document('data/uploads/YOURFILE.pdf'))"
python -c "from app import rag; r = rag.answer_question('ASK SOMETHING FROM YOUR PDF'); print(r['answer']); [print(s['page'], s['similarity']) for s in r['sources']]"
python -c "from app import rag; print(rag.answer_question('Who won the 2018 World Cup?')['answer'])"
```
The last one should say it couldn't find it, because it's not in your document. 🎉

❓ **Check yourself:** what are the *two* things stopping made-up answers?
(1: the similarity threshold, 2: the prompt rules.)

✅ `git add app/rag.py && git commit -m "Add RAG pipeline: ingestion, retrieval threshold and cited answers"`

---

## Stage 8: REST API (`app/api.py`)

📖 **FastAPI** turns your Python functions into web URLs that any app can call.
**Pydantic** models (`AskRequest`, `AskResponse`) automatically check the data.
This is how AI is used in real products: the model sits behind an API.

📁 Add `app/api.py`.

▶️ **Try it**
```bash
uvicorn app.api:app --reload
```
Open **http://localhost:8000/docs**. FastAPI generated an interactive page
for free. Try `POST /documents` (upload a PDF) and `POST /ask`. Take a screenshot
of the docs page for your README.

✅ `git add app/api.py && git commit -m "Add FastAPI REST endpoints for documents and questions"`

---

## Stage 9: User interface (`frontend/streamlit_app.py`)

📖 A chat web page built with **Streamlit**. It contains **no AI logic**: it only
calls your API and shows results. Frontend and backend are separate, like in
real products.

📁 Add `frontend/streamlit_app.py`.

▶️ **Try it:** keep the API running (terminal 1), then in terminal 2:
```bash
streamlit run frontend/streamlit_app.py
```
Upload a document, ask questions, open "Sources" under an answer.
📸 **Take screenshots** of a good answer with sources and of a "not found" answer.
Save them in a `docs/` folder.

✅
```bash
git add frontend docs
git commit -m "Add Streamlit chat interface with document management and source display"
git push
```

---

## Stage 10: Evaluation ⭐ what makes your project stand out

📖 Most student RAG projects never measure anything. You will.

**Retrieval evaluation:** for each test question you know which page has the
answer. The script checks if that page is in the top results:
- **Hit@3** = % of questions where the right page was in the top 3
- **MRR** = rewards finding it at rank 1 more than at rank 3

It tries 4 chunk sizes, so you can see which works best for *your* documents.

**Answer evaluation:**
- **Faithfulness:** an LLM "judge" checks whether each answer is fully
  supported by its sources
- **Refusal:** for questions *not* covered by the documents, did the app
  correctly say "not found"?

📁 Add `evaluation/` (all files).

▶️ **Do it**
1. Upload 2–5 documents you know well (lecture notes or research papers).
2. Edit `evaluation/questions.json`: write **~20 questions**, each with its
   `document` and `page`, plus **~5 questions** that are *not* in your documents
   (`"document": null, "page": null`). Delete the example entries.
3. Run:
```bash
python -m evaluation.evaluate_retrieval
python -m evaluation.evaluate_answers
```
4. Put the **best chunk size** in `.env` (`CHUNK_SIZE=...`), re-upload your
   documents, and copy your **real numbers** into the README results table.

✅ `git add evaluation README.md && git commit -m "Add retrieval and answer-quality evaluation; tune chunk size"`

---

## Stage 11: README and finish (≈1 hour)

1. Add `README.md` from the zip (if you haven't already).
2. Replace `<your-username>`, add your screenshots, fill in the results table.
3. Push:
```bash
git add .
git commit -m "Complete README with architecture, results and screenshots"
git push
```
4. On GitHub: add a short **description** and **topics** (`rag`, `llm`,
   `fastapi`, `chromadb`, `python`) on the repo page.

**Optional: free live demo.** Hugging Face Spaces or Streamlit Community Cloud can
host it. This needs some changes (the API and UI run as one app there), so ask
for help when you get to it.

---

## 🎤 Interview questions you should be able to answer

Practise answering these out loud. Short model answers are given, but use your
own words.

1. **What is RAG and why use it?** The LLM answers from retrieved parts of my documents instead of its memory, so answers are grounded in my data and can be cited.
2. **What is an embedding?** A list of numbers representing a text's meaning; similar meanings give similar vectors.
3. **Why chunk documents? Why overlap?** Embeddings work best on short passages and we only send relevant parts to the LLM. Overlap stops information being cut off at chunk borders.
4. **How did you choose the chunk size?** *(Your real answer from Stage 10: "I tested 150/300/500/800 words; X gave the best Hit@3 of Y%.")*
5. **How do you reduce hallucination?** A similarity threshold (no relevant chunks means no LLM call), a strict system prompt, citations, and measuring faithfulness.
6. **What is cosine similarity?** It measures the angle between two vectors: 1 = same direction (same meaning), 0 = unrelated.
7. **Why ChromaDB?** It's a simple, free vector database with persistence and metadata filtering. For millions of documents I'd consider FAISS, pgvector or a managed service.
8. **Why FastAPI?** It's fast, gives automatic validation with Pydantic and generates API docs. It's the standard way to serve ML models in Python.
9. **What's a weakness of your system?** Tables and scanned PDFs extract poorly; there's no keyword search, so exact terms like codes or names can be missed. Next step: hybrid search.
10. **What is MRR / Hit@k?** Hit@k: was the right chunk in the top k? MRR: average of 1/rank of the first correct result.

---

## 📝 CV entry (fill in YOUR real numbers after Stage 10)

**AI Research Assistant: RAG & LLM Application** · Python, FastAPI, ChromaDB, sentence-transformers, Groq, Streamlit · [GitHub link]

- Built an end-to-end RAG application for uploading documents and asking questions, with answers grounded in retrieved context and cited by document and page to reduce hallucination.
- Designed the document pipeline: PDF text extraction, overlapping chunking, local embedding generation and semantic search over a ChromaDB vector store, with a similarity threshold that returns "not found" instead of guessing.
- Developed a FastAPI REST backend (upload, list, delete, ask) with Pydantic validation, connected to a Streamlit chat interface.
- Evaluated retrieval on a __-question test set across 4 chunk sizes; selected __ words (Hit@3 __%, MRR __). Measured answer faithfulness (__%) and correct refusal on out-of-scope questions (__%) using LLM-as-a-judge.

> Only include a line if you built and ran that part. If you later add a React
> frontend, update the CV to say so.

---

## 🧯 Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY is missing` | Check `.env` exists in the project root and has your key, with no quotes or spaces |
| Model not found / decommissioned | Pick a current model at console.groq.com/docs/models → set `GROQ_MODEL` in `.env` |
| `429 Too Many Requests` | Free-tier rate limit: wait a minute, or ask fewer questions at once |
| `ModuleNotFoundError: app` | Run commands from the project root folder, with the venv activated |
| "No text found in this document" | It's a scanned PDF; try a different PDF |
| Streamlit can't reach API | Is `uvicorn app.api:app --reload` running in another terminal? |
| Changed `CHUNK_SIZE` but nothing changed | Delete and re-upload your documents (they were chunked with the old size) |
| Install fails on `torch` | Make sure you're on Python 3.10–3.12 (64-bit) |

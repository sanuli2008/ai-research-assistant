"""
evaluate_retrieval.py - Measure how good the RETRIEVAL step is.

Idea: you write questions where YOU know which page holds the answer
(evaluation/questions.json). For each question we check whether that page
appears in the top-k retrieved chunks.

Metrics
  * Hit@k : % of questions where the correct page was in the top k results
  * MRR   : Mean Reciprocal Rank. If the correct page is 1st -> 1, 2nd -> 0.5,
            3rd -> 0.33 ... averaged over questions. Higher = correct page ranks higher.

We test several chunk sizes so you can compare them and pick the best.
This does NOT touch your real database - it builds a temporary index in memory.

Run:  python -m evaluation.evaluate_retrieval
"""
import csv
import json
from pathlib import Path

import numpy as np

from app import config
from app.chunker import chunk_pages
from app.document_loader import load_document
from app.embeddings import embed_texts

HERE = Path(__file__).parent
QUESTIONS_FILE = HERE / "questions.json"
RESULTS_FILE = HERE / "retrieval_results.csv"

# (chunk_size, overlap) combinations to compare - edit freely
SETTINGS = [(150, 30), (300, 50), (500, 80), (800, 100)]
K_VALUES = [1, 3, 5]


def load_questions() -> list[dict]:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    # Only answerable questions are used for retrieval evaluation
    return [q for q in questions if q.get("document") and q.get("page")]


def build_index(chunk_size: int, overlap: int):
    """Chunk + embed every document in data/uploads with the given settings."""
    chunks = []
    for path in sorted(config.UPLOAD_DIR.iterdir()):
        if path.suffix.lower() in {".pdf", ".txt", ".md"}:
            chunks += chunk_pages(load_document(path), path.name, chunk_size, overlap)
    vectors = np.array(embed_texts([c["text"] for c in chunks]))
    return chunks, vectors


def rank_of_correct(question: dict, chunks, vectors, q_vec) -> int | None:
    """Position (1 = best) of the first chunk from the correct document+page."""
    scores = vectors @ q_vec  # vectors are normalised, so dot product = cosine similarity
    order = np.argsort(-scores)
    for rank, idx in enumerate(order, start=1):
        c = chunks[idx]
        if c["source"] == question["document"] and c["page"] == question["page"]:
            return rank
    return None


def main():
    questions = load_questions()
    if not questions:
        print(f"No answerable questions in {QUESTIONS_FILE}. Add some first.")
        return

    q_vecs = np.array(embed_texts([q["question"] for q in questions]))
    rows = []

    print(f"Evaluating {len(questions)} questions...\n")
    for chunk_size, overlap in SETTINGS:
        chunks, vectors = build_index(chunk_size, overlap)
        ranks = [rank_of_correct(q, chunks, vectors, qv) for q, qv in zip(questions, q_vecs)]

        row = {"chunk_size": chunk_size, "overlap": overlap, "num_chunks": len(chunks)}
        for k in K_VALUES:
            hits = sum(1 for r in ranks if r is not None and r <= k)
            row[f"hit@{k}"] = round(100 * hits / len(questions), 1)
        row["mrr"] = round(float(np.mean([1 / r if r else 0 for r in ranks])), 3)
        rows.append(row)

    # Print a table
    headers = list(rows[0].keys())
    print(" | ".join(f"{h:>10}" for h in headers))
    print("-" * (13 * len(headers)))
    for row in rows:
        print(" | ".join(f"{row[h]:>10}" for h in headers))

    with RESULTS_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    best = max(rows, key=lambda r: (r["hit@3"], r["mrr"]))
    print(f"\nBest setting: chunk_size={best['chunk_size']}, overlap={best['overlap']} "
          f"(hit@3 = {best['hit@3']}%, MRR = {best['mrr']})")
    print(f"Saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

"""
evaluate_answers.py - Measure the quality of the final ANSWERS.

Two checks:
  1. Faithfulness: is every claim in the answer supported by the retrieved
     sources? We ask the LLM to act as a strict "judge" (LLM-as-a-judge).
  2. Refusal: for questions whose answer is NOT in the documents
     (document = null in questions.json), does the app correctly say
     "not found" instead of making something up?

Uses the real database, so upload your documents first (through the app
or the API). Each question uses 1-2 LLM calls, so keep the list small
to stay within the free tier.

Run:  python -m evaluation.evaluate_answers
"""
import json
import time
from pathlib import Path

from app import rag
from app.llm import generate

HERE = Path(__file__).parent
QUESTIONS_FILE = HERE / "questions.json"
RESULTS_FILE = HERE / "answer_results.json"

JUDGE_PROMPT = """You are a strict fact-checker.
Given SOURCES and an ANSWER, decide if EVERY claim in the answer is supported by the sources.
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""


def judge(answer: str, sources: list[dict]) -> bool:
    source_text = "\n\n".join(f"[{s['number']}] {s['excerpt']}" for s in sources)
    verdict = generate(JUDGE_PROMPT, f"SOURCES:\n{source_text}\n\nANSWER:\n{answer}", temperature=0)
    return verdict.strip().upper().startswith("SUPPORTED")


def main():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    results = []
    faithful = answerable = refused_ok = unanswerable = 0

    for q in questions:
        res = rag.answer_question(q["question"])
        should_answer = bool(q.get("document"))
        entry = {"question": q["question"], "answer": res["answer"], "found": res["found"]}

        if should_answer:
            answerable += 1
            if res["found"] and res["sources"]:
                entry["faithful"] = judge(res["answer"], res["sources"])
                faithful += entry["faithful"]
            else:
                entry["faithful"] = False  # it should have answered but didn't
        else:
            unanswerable += 1
            entry["correctly_refused"] = not res["found"]
            refused_ok += entry["correctly_refused"]

        results.append(entry)
        print(f"- {q['question'][:60]:60} -> {'found' if res['found'] else 'not found'}")
        time.sleep(2)  # be gentle with the free-tier rate limit

    print()
    if answerable:
        print(f"Faithfulness: {faithful}/{answerable} answers fully supported "
              f"({100 * faithful / answerable:.0f}%)")
    if unanswerable:
        print(f"Refusal:      {refused_ok}/{unanswerable} unanswerable questions correctly refused "
              f"({100 * refused_ok / unanswerable:.0f}%)")

    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Details saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

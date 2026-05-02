import csv
import os
from dotenv import load_dotenv
from openai import OpenAI

from plain import load_chunks, index_data, collection, answer_question

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found.")

client = OpenAI(api_key=api_key)

JUDGE_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
QUESTIONS_CSV = "questions.csv"
RESULTS_CSV = "evaluation_results.csv"
CHUNKS_FILE = "chunks.jsonl"


def judge_answer(question: str, expected: str, generated: str) -> tuple[int, str]:
    prompt = f"""
You are grading a RAG system answer.

Question:
{question}

Expected answer:
{expected}

Generated answer:
{generated}

Task:
- Return 1 if the generated answer is factually correct and meaningfully matches the expected answer.
- Return 0 if it is incorrect, incomplete in an important way, or contains hallucinated facts.
- Be strict but fair.
- After the score, give a very short reason.

Output format:
score: 1 or 0
reason: <short reason>
"""

    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    text = response.choices[0].message.content.strip()

    score = 0
    reason = text

    for line in text.splitlines():
        lower = line.lower().strip()
        if lower.startswith("score:"):
            value = lower.replace("score:", "").strip()
            score = 1 if value == "1" else 0
        elif lower.startswith("reason:"):
            reason = line.split(":", 1)[1].strip()

    return score, reason


def score_retrieval(expected_source: str, retrieved: list) -> tuple[int, int, str]:
    """
    Returns:
    - retrieval_correct: 1/0
    - retrieval_rank: correct source kaçıncı sırada geldi (yoksa 0)
    - retrieved_sources_str: kaynakların string hali
    """
    sources = []
    for r in retrieved:
        meta = r.get("meta", {})
        source = str(meta.get("source_file", "")).strip()
        page = str(meta.get("page", "")).strip()
        label = f"{source}:p{page}" if page else source
        sources.append((source, label))

    retrieved_sources_str = " | ".join(label for _, label in sources)

    normalized_expected = expected_source.strip().lower()

    for idx, (source, _) in enumerate(sources, start=1):
        if source.strip().lower() == normalized_expected:
            return 1, idx, retrieved_sources_str

    return 0, 0, retrieved_sources_str


def main():
    chunks = load_chunks(CHUNKS_FILE)

    if collection.count() == 0:
        print("Indexing chunks into Chroma...")
        index_data(chunks)
        print("Indexed into Chroma.")

    total = 0
    answer_correct_total = 0
    retrieval_correct_total = 0

    rows_out = []

    with open(QUESTIONS_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            question = row["question"].strip()
            expected = row["expected_answer"].strip()
            source_document = row.get("source_document", "").strip()
            difficulty = row.get("difficulty", "").strip()

            print(f"\nEvaluating: {question}")

            generated_answer, retrieved = answer_question(question)

            # Answer scoring
            answer_score, judge_reason = judge_answer(
                question=question,
                expected=expected,
                generated=generated_answer
            )

            # Retrieval scoring
            retrieval_correct, retrieval_rank, retrieved_sources = score_retrieval(
                expected_source=source_document,
                retrieved=retrieved
            )

            total += 1
            answer_correct_total += answer_score
            retrieval_correct_total += retrieval_correct

            rows_out.append({
                "question": question,
                "expected_answer": expected,
                "generated_answer": generated_answer,
                "source_document": source_document,
                "difficulty": difficulty,
                "answer_score": answer_score,
                "judge_reason": judge_reason,
                "retrieval_correct": retrieval_correct,
                "retrieval_rank": retrieval_rank,
                "retrieved_sources": retrieved_sources
            })

            print(f"Answer Score: {answer_score} | Reason: {judge_reason}")
            print(f"Retrieval Correct: {retrieval_correct} | Rank: {retrieval_rank}")
            print(f"Retrieved Sources: {retrieved_sources}")

    answer_accuracy = (answer_correct_total / total * 100) if total > 0 else 0.0
    retrieval_accuracy = (retrieval_correct_total / total * 100) if total > 0 else 0.0

    with open(RESULTS_CSV, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "question",
            "expected_answer",
            "generated_answer",
            "source_document",
            "difficulty",
            "answer_score",
            "judge_reason",
            "retrieval_correct",
            "retrieval_rank",
            "retrieved_sources"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print("\n--- Final Result ---")
    print(f"Total questions: {total}")
    print(f"Answer correct: {answer_correct_total}")
    print(f"Answer Accuracy: {answer_accuracy:.2f}%")
    print(f"Retrieval correct: {retrieval_correct_total}")
    print(f"Retrieval Accuracy: {retrieval_accuracy:.2f}%")
    print(f"Saved to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
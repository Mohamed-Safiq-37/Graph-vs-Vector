"""Merge category metadata with batch evaluation results.

Reads:
  - data/evaluation/got_evaluation_questions.csv  (Category, These questions require:, #, Question)
  - data/evaluation/got_batch_results.csv          (index, question, vector_answer, graph_answer, ...)

Outputs:
  - data/evaluation/got_evaluation_results_sheet.csv
    with columns: Category | These questions require: | # | Question |
                  vector_answer | graph_answer | vector_rag_total | graph_rag_total | verdict

Usage:
    python src/merge_category_results.py
"""

from __future__ import annotations

import csv
from pathlib import Path

QUESTIONS_CSV = Path("data/evaluation/got_evaluation_questions.csv")
BATCH_RESULTS = Path("data/evaluation/got_batch_results.csv")
OUTPUT_FILE = Path("data/evaluation/got_evaluation_results_sheet.csv")

OUTPUT_COLUMNS = [
    "Category",
    "These questions require:",
    "#",
    "Question",
    "vector_answer",
    "graph_answer",
    "vector_rag_total",
    "graph_rag_total",
    "verdict",
]


def load_batch_results(path: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q = row["question"].strip()
            results[q] = row
    return results


def main() -> None:
    batch = load_batch_results(BATCH_RESULTS)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with (
        QUESTIONS_CSV.open(encoding="utf-8", newline="") as qf,
        OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as of,
    ):
        reader = csv.DictReader(qf)
        writer = csv.DictWriter(of, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        matched = 0
        missing = 0
        for row in reader:
            question = row["Question"].strip()
            eval_row = batch.get(question, {})
            if not eval_row:
                missing += 1

            writer.writerow({
                "Category": row["Category"],
                "These questions require:": row["These questions require:"],
                "#": row["#"],
                "Question": question,
                "vector_answer": eval_row.get("vector_answer", ""),
                "graph_answer": eval_row.get("graph_answer", ""),
                "vector_rag_total": eval_row.get("vector_rag_total", ""),
                "graph_rag_total": eval_row.get("graph_rag_total", ""),
                "verdict": eval_row.get("verdict", ""),
            })
            matched += 1

    print(f"Wrote {matched} rows to {OUTPUT_FILE}")
    if missing:
        print(f"Warning: {missing} questions had no matching evaluation result.")


if __name__ == "__main__":
    main()

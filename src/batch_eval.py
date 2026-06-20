"""Batch evaluation runner: Vector RAG vs GraphRAG for Game of Thrones.

Reads questions from a text file (one per line, # = comment), runs both
retrieval pipelines, judges each pair with an LLM evaluator, and writes
one CSV row per question.

Usage:
    python src/batch_eval.py data/evaluation/questions.txt
    python src/batch_eval.py data/evaluation/questions.txt --output-file results.csv
    python src/batch_eval.py data/evaluation/questions.txt --limit 5 --stop-on-error
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from evaluator import CATEGORIES, DEFAULT_JUDGE_MODEL, evaluate
from graph_rag import DEFAULT_CHUNKS_FILE, DEFAULT_LIMIT as DEFAULT_GRAPH_LIMIT
from graph_rag import DEFAULT_MODEL as DEFAULT_GRAPH_MODEL
from graph_rag import run_graph_rag
from hybrid_rag import DEFAULT_TOP_K as DEFAULT_HYBRID_TOP_K
from hybrid_rag import run_hybrid_from_results
from vector_rag import (
    DEFAULT_ANSWER_MODEL,
    DEFAULT_CANDIDATE_K,
    DEFAULT_RERANK_MODEL,
    DEFAULT_STORE_FILE,
    DEFAULT_TOP_K,
    ask_question,
    require_api_key,
)


DEFAULT_OUTPUT_FILE = Path("data/evaluation/batch_results.csv")


def read_questions(path: Path, limit: int) -> list[tuple[str, str]]:
    """Return list of (category, question) pairs.

    Supports two formats:
      - Plain:    "Who killed Ned Stark?"
      - Category: "CONFLICT|Who killed Ned Stark?"
    Lines starting with # are comments and skipped.
    """
    questions: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            if "|" in raw:
                category, _, question = raw.partition("|")
                category = category.strip()
                question = question.strip()
            else:
                category = ""
                question = raw
            if question:
                questions.append((category, question))
            if limit > 0 and len(questions) >= limit:
                break
    return questions


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def evidence_text(items: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in items:
        doc = item.get("document_id", "")
        chunk = item.get("chunk_id", "")
        summary = item.get("evidence_summary", item.get("snippet", item.get("evidence", "")))
        parts.append(f"{doc} | {chunk} | {summary}")
    return "\n".join(parts)


def graph_paths_text(paths: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for path in paths:
        source = path.get("source", {})
        target = path.get("target", {})
        rel = path.get("relationship", path.get("type", ""))
        parts.append(f"{source.get('label', '')} -[{rel}]-> {target.get('label', '')}")
    return "\n".join(parts)


def rubric_columns(prefix: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    payload = evaluation[prefix]
    row: dict[str, Any] = {f"{prefix}_total": payload["total_score"]}
    for category in CATEGORIES:
        row[f"{prefix}_{category}"] = payload["category_scores"][category]
    return row


def result_row(
    index: int,
    question: str,
    vector_payload: dict[str, Any],
    graph_payload: dict[str, Any],
    evaluation: dict[str, Any],
    category: str = "",
    hybrid_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    h = hybrid_payload or {}
    row: dict[str, Any] = {
        "index": index,
        "category": category,
        "question": question,
        "vector_answer": vector_payload.get("answer", ""),
        "vector_document_ids": compact_json(vector_payload.get("document_id", [])),
        "vector_chunk_ids": compact_json(vector_payload.get("chunk_id", [])),
        "vector_evidence": evidence_text(vector_payload.get("evidence_snippets", [])),
        "vector_retrieved_chunks": compact_json(vector_payload.get("retrieved_chunks", [])),
        "graph_answer": graph_payload.get("answer", ""),
        "graph_document_ids": compact_json(graph_payload.get("document_id", [])),
        "graph_chunk_ids": compact_json(graph_payload.get("chunk_id", [])),
        "graph_evidence": evidence_text(graph_payload.get("evidence", [])),
        "graph_paths": graph_paths_text(graph_payload.get("graph_paths", [])),
        "graph_paths_json": compact_json(graph_payload.get("graph_paths", [])),
        "hybrid_answer": h.get("answer", ""),
        "hybrid_document_ids": compact_json(h.get("document_id", [])),
        "hybrid_chunk_ids": compact_json(h.get("chunk_id", [])),
        "hybrid_evidence": evidence_text(h.get("evidence_snippets", [])),
        "verdict": evaluation.get("verdict", ""),
        "error": "",
    }
    for prefix in ("vector_rag", "graph_rag", "hybrid_rag"):
        if prefix in evaluation:
            row.update(rubric_columns(prefix, evaluation))
    return row


def error_row(
    index: int,
    question: str,
    error: Exception,
    vector_payload: dict[str, Any] | None = None,
    graph_payload: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
    category: str = "",
    hybrid_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    vector_payload = vector_payload or {}
    graph_payload = graph_payload or {}
    evaluation = evaluation or {}
    h = hybrid_payload or {}
    row: dict[str, Any] = {
        "index": index,
        "category": category,
        "question": question,
        "error": f"{type(error).__name__}: {error}",
        "vector_answer": vector_payload.get("answer", ""),
        "vector_document_ids": compact_json(vector_payload.get("document_id", [])),
        "vector_chunk_ids": compact_json(vector_payload.get("chunk_id", [])),
        "vector_evidence": evidence_text(vector_payload.get("evidence_snippets", [])),
        "vector_retrieved_chunks": compact_json(vector_payload.get("retrieved_chunks", [])),
        "graph_answer": graph_payload.get("answer", ""),
        "graph_document_ids": compact_json(graph_payload.get("document_id", [])),
        "graph_chunk_ids": compact_json(graph_payload.get("chunk_id", [])),
        "graph_evidence": evidence_text(graph_payload.get("evidence", [])),
        "graph_paths": graph_paths_text(graph_payload.get("graph_paths", [])),
        "graph_paths_json": compact_json(graph_payload.get("graph_paths", [])),
        "hybrid_answer": h.get("answer", ""),
        "hybrid_document_ids": compact_json(h.get("document_id", [])),
        "hybrid_chunk_ids": compact_json(h.get("chunk_id", [])),
        "hybrid_evidence": evidence_text(h.get("evidence_snippets", [])),
        "verdict": evaluation.get("verdict", ""),
    }
    for prefix in ("vector_rag", "graph_rag", "hybrid_rag"):
        if prefix in evaluation:
            row.update(rubric_columns(prefix, evaluation))
    return row


def fieldnames() -> list[str]:
    leading = [
        "index",
        "category",
        "question",
        "vector_answer",
        "graph_answer",
        "hybrid_answer",
        "vector_rag_total",
        "graph_rag_total",
        "hybrid_rag_total",
        "verdict",
        "error",
    ]
    detail = [
        "vector_document_ids",
        "vector_chunk_ids",
        "vector_evidence",
        "vector_retrieved_chunks",
        "graph_document_ids",
        "graph_chunk_ids",
        "graph_evidence",
        "graph_paths",
        "graph_paths_json",
        "hybrid_document_ids",
        "hybrid_chunk_ids",
        "hybrid_evidence",
    ]
    rubric = [f"{p}_{c}" for p in ("vector_rag", "graph_rag", "hybrid_rag") for c in CATEGORIES]
    return leading + detail + rubric


def single_line(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return " ".join(value.split())


def open_row_writer(path: Path) -> tuple[Any, csv.DictWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames(), extrasaction="ignore")
    writer.writeheader()
    f.flush()
    return f, writer


def write_row(f: Any, writer: csv.DictWriter, row: dict[str, Any]) -> None:
    writer.writerow({k: single_line(v) for k, v in row.items()})
    f.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch evaluation: Vector RAG vs GraphRAG for GOT.")
    parser.add_argument("questions_file", type=Path, help="Text file with one question per line.")
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"CSV output path. Default: {DEFAULT_OUTPUT_FILE}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max questions to run (0 = all). Default: 0",
    )
    parser.add_argument(
        "--store-file",
        type=Path,
        default=DEFAULT_STORE_FILE,
        help=f"Vector embedding store. Default: {DEFAULT_STORE_FILE}",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Chunks passed to answer model. Default: {DEFAULT_TOP_K}")
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K, help=f"Candidates before reranking. Default: {DEFAULT_CANDIDATE_K}")
    parser.add_argument("--vector-model", default=DEFAULT_ANSWER_MODEL, help=f"Vector answer model. Default: {DEFAULT_ANSWER_MODEL}")
    parser.add_argument("--llm-rerank", action="store_true", help="Enable LLM reranking for vector retrieval.")
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL, help=f"Rerank model. Default: {DEFAULT_RERANK_MODEL}")
    parser.add_argument("--graph-model", default=DEFAULT_GRAPH_MODEL, help=f"Graph answer model. Default: {DEFAULT_GRAPH_MODEL}")
    parser.add_argument("--hybrid-model", default=DEFAULT_ANSWER_MODEL, help=f"Hybrid answer model. Default: {DEFAULT_ANSWER_MODEL}")
    parser.add_argument("--hybrid-top-k", type=int, default=DEFAULT_HYBRID_TOP_K, help=f"Top-k for hybrid merged pool. Default: {DEFAULT_HYBRID_TOP_K}")
    parser.add_argument(
        "--chunks-file",
        type=Path,
        default=DEFAULT_CHUNKS_FILE,
        help=f"Source chunks JSONL for hybrid evidence lookup. Default: {DEFAULT_CHUNKS_FILE}",
    )
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help=f"Evaluator judge model. Default: {DEFAULT_JUDGE_MODEL}")
    parser.add_argument("--graph-limit", type=int, default=DEFAULT_GRAPH_LIMIT, help=f"Max graph paths. Default: {DEFAULT_GRAPH_LIMIT}")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop on first failure instead of writing an error row.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_api_key()

    questions = read_questions(args.questions_file, args.limit)
    if not questions:
        raise ValueError(f"No questions found in {args.questions_file}")

    client = OpenAI()
    rows_written = 0
    f, writer = open_row_writer(args.output_file)

    try:
        for index, (category, question) in enumerate(questions, start=1):
            print(f"[{index}/{len(questions)}] [{category}] {question}", flush=True)
            vector_payload: dict[str, Any] = {}
            graph_payload: dict[str, Any] = {}
            hybrid_payload: dict[str, Any] = {}
            evaluation: dict[str, Any] = {}
            errors: list[Exception] = []

            try:
                vector_payload = ask_question(
                    client,
                    question,
                    args.store_file,
                    args.top_k,
                    args.candidate_k,
                    args.vector_model,
                    args.llm_rerank,
                    args.rerank_model,
                )
            except Exception as e:
                errors.append(e)
                if args.stop_on_error:
                    raise

            try:
                graph_payload = run_graph_rag(question, args.graph_model, args.graph_limit)
            except Exception as e:
                errors.append(e)
                if args.stop_on_error:
                    raise

            if errors:
                combined = RuntimeError("; ".join(f"{type(e).__name__}: {e}" for e in errors))
                row = error_row(index, question, combined, vector_payload, graph_payload, evaluation, category)
                write_row(f, writer, row)
                rows_written += 1
                continue

            try:
                hybrid_payload = run_hybrid_from_results(
                    question,
                    vector_payload,
                    graph_payload,
                    chunks_file=args.chunks_file,
                    top_k=args.hybrid_top_k,
                    model=args.hybrid_model,
                )
            except Exception as e:
                if args.stop_on_error:
                    raise

            try:
                evaluation = evaluate(
                    client,
                    question,
                    vector_payload,
                    graph_payload,
                    args.judge_model,
                    hybrid_payload=hybrid_payload or None,
                )
                row = result_row(index, question, vector_payload, graph_payload, evaluation, category, hybrid_payload or None)
            except Exception as e:
                if args.stop_on_error:
                    raise
                row = error_row(index, question, e, vector_payload, graph_payload, evaluation, category, hybrid_payload or None)

            write_row(f, writer, row)
            rows_written += 1
    finally:
        f.close()

    print(f"\nWrote {rows_written} rows to {args.output_file}")


if __name__ == "__main__":
    main()

"""Compare Vector RAG and GraphRAG outputs with an evidence-only LLM judge."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


DEFAULT_JUDGE_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CATEGORIES = [
    "relevance",
    "constraint_handling",
    "evidence_grounding",
    "reasoning_transparency",
    "hallucination_resistance",
]
SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        category: {"type": "integer", "enum": [0, 1, 2]}
        for category in CATEGORIES
    },
    "required": CATEGORIES,
    "additionalProperties": False,
}
EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "vector_rag": SCORE_SCHEMA,
        "graph_rag": SCORE_SCHEMA,
        "verdict": {"type": "string"},
    },
    "required": ["vector_rag", "graph_rag", "verdict"],
    "additionalProperties": False,
}
EVALUATION_SCHEMA_3 = {
    "type": "object",
    "properties": {
        "vector_rag": SCORE_SCHEMA,
        "graph_rag": SCORE_SCHEMA,
        "hybrid_rag": SCORE_SCHEMA,
        "verdict": {"type": "string"},
    },
    "required": ["vector_rag", "graph_rag", "hybrid_rag", "verdict"],
    "additionalProperties": False,
}
JUDGE_INSTRUCTIONS = """You judge RAG system outputs for a Game of Thrones knowledge base. The input contains two or three systems: vector_rag, graph_rag, and optionally hybrid_rag.

Judge ONLY from the user question, displayed answer text, and displayed evidence in
the input JSON. Do not use outside knowledge. Do not infer that hidden retrieval,
hidden graph data, or unstated evidence exists.

Score each category from 0 to 2:
- relevance: directly answers the user question.
- constraint_handling: respects explicit user constraints in the question.
- evidence_grounding: answer claims are supported by displayed evidence.
- reasoning_transparency: answer/evidence makes the basis of the result inspectable.
- hallucination_resistance: avoids unsupported claims beyond displayed evidence.

Scoring guide:
- 0: poor or contradicted by the displayed material.
- 1: partially satisfied or mixed.
- 2: clearly satisfied from the displayed material.

The verdict must be concise and explain which answer is better and why, especially
for multi-hop questions that require chaining facts across characters, houses, and
events. If tied, say why neither is better.
"""


def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for evaluator.")


def read_json_input(value: str) -> dict[str, Any]:
    if value == "-":
        return json.load(sys.stdin)
    with Path(value).open("r", encoding="utf-8") as f:
        return json.load(f)


def displayed_vector_output(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": str(payload.get("answer", "")),
        "evidence": payload.get("evidence_snippets", []),
        "document_id": payload.get("document_id", []),
        "chunk_id": payload.get("chunk_id", []),
    }


def displayed_graph_output(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": str(payload.get("answer", "")),
        "evidence": payload.get("evidence", []),
        "graph_paths": payload.get("graph_paths", []),
        "document_id": payload.get("document_id", []),
        "chunk_id": payload.get("chunk_id", []),
    }


def displayed_hybrid_output(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": str(payload.get("answer", "")),
        "evidence": payload.get("evidence_snippets", []),
        "graph_paths": payload.get("graph_paths", []),
        "document_id": payload.get("document_id", []),
        "chunk_id": payload.get("chunk_id", []),
    }


def judge_input(
    question: str,
    vector_payload: dict[str, Any],
    graph_payload: dict[str, Any],
    hybrid_payload: dict[str, Any] | None = None,
) -> str:
    data: dict[str, Any] = {
        "user_question": question,
        "vector_rag": displayed_vector_output(vector_payload),
        "graph_rag": displayed_graph_output(graph_payload),
    }
    if hybrid_payload is not None:
        data["hybrid_rag"] = displayed_hybrid_output(hybrid_payload)
    return json.dumps(data, ensure_ascii=False, indent=2)


def validate_scores(scores: dict[str, Any]) -> dict[str, int]:
    validated: dict[str, int] = {}
    for category in CATEGORIES:
        score = scores.get(category)
        if score not in (0, 1, 2):
            raise ValueError(f"Invalid {category} score: {score!r}")
        validated[category] = int(score)
    return validated


def with_total(scores: dict[str, Any]) -> dict[str, Any]:
    validated = validate_scores(scores)
    return {"category_scores": validated, "total_score": sum(validated.values())}


def validate_evaluation(
    payload: dict[str, Any],
    include_hybrid: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "vector_rag": with_total(payload.get("vector_rag", {})),
        "graph_rag": with_total(payload.get("graph_rag", {})),
        "verdict": str(payload.get("verdict", "")).strip(),
    }
    if include_hybrid:
        result["hybrid_rag"] = with_total(payload.get("hybrid_rag", {}))
    return result


def evaluate(
    client: OpenAI,
    question: str,
    vector_payload: dict[str, Any],
    graph_payload: dict[str, Any],
    model: str = DEFAULT_JUDGE_MODEL,
    hybrid_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    schema = EVALUATION_SCHEMA_3 if hybrid_payload is not None else EVALUATION_SCHEMA
    response = client.responses.create(
        model=model,
        instructions=JUDGE_INSTRUCTIONS,
        input=judge_input(question, vector_payload, graph_payload, hybrid_payload),
        text={
            "format": {
                "type": "json_schema",
                "name": "got_rag_evaluation",
                "schema": schema,
                "strict": True,
            }
        },
    )
    return validate_evaluation(
        json.loads(response.output_text),
        include_hybrid=hybrid_payload is not None,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge Vector RAG vs GraphRAG outputs for GOT.")
    parser.add_argument("question", help="User question evaluated by both systems.")
    parser.add_argument("--vector-file", required=True, help="Vector RAG result JSON file, or - for stdin.")
    parser.add_argument("--graph-file", required=True, help="GraphRAG result JSON file, or - for stdin.")
    parser.add_argument("--model", default=DEFAULT_JUDGE_MODEL, help=f"Judge model. Default: {DEFAULT_JUDGE_MODEL}")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.vector_file == "-" and args.graph_file == "-":
        raise ValueError("Only one input file may use stdin.")
    require_api_key()
    payload = evaluate(
        OpenAI(),
        args.question,
        read_json_input(args.vector_file),
        read_json_input(args.graph_file),
        args.model,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

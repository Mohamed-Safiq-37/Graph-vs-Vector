"""Live pipeline wrappers for the Dynamic tab.

Thin adapters over the existing, unmodified `src/` code. Each stage mirrors the
order used by `src/batch_eval.py`: vector -> graph -> hybrid -> judge. The src
modules import each other by bare name and resolve a few data paths relative to
the project root, so we add `src/` to `sys.path` and run from ROOT.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from loaders import ROOT, normalize_paths
from constants import RUBRIC_DIMS, RUBRIC_PREFIX, METHODS

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# src code resolves default data paths (vector store, chunks) relative to cwd.
if Path.cwd() != ROOT:
    os.chdir(ROOT)

# Absolute defaults so we never depend on cwd for the files we pass explicitly.
STORE_FILE = ROOT / "data" / "vector" / "chunk_embeddings.json"
CHUNKS_FILE = ROOT / "data" / "chunks" / "chunks.jsonl"

NEO4J_ENV_VARS = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")


def check_env() -> tuple[bool, list[str]]:
    """Return (ready, missing) for the keys the live pipelines require."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    missing = [v for v in ("OPENAI_API_KEY", *NEO4J_ENV_VARS) if not os.getenv(v)]
    return (not missing, missing)


def get_client() -> Any:
    from openai import OpenAI

    return OpenAI()


def run_vector(client: Any, question: str) -> dict[str, Any]:
    import vector_rag as vrag

    return vrag.ask_question(
        client,
        question,
        STORE_FILE,
        vrag.DEFAULT_TOP_K,
        vrag.DEFAULT_CANDIDATE_K,
        vrag.DEFAULT_ANSWER_MODEL,
    )


def run_graph(question: str) -> dict[str, Any]:
    from graph_rag import run_graph_rag

    payload = run_graph_rag(question)
    if payload.get("error"):
        raise RuntimeError(payload["error"])
    return payload


def run_hybrid(question: str, vector_payload: dict[str, Any], graph_payload: dict[str, Any]) -> dict[str, Any]:
    from hybrid_rag import run_hybrid_from_results

    return run_hybrid_from_results(
        question,
        vector_payload,
        graph_payload,
        chunks_file=CHUNKS_FILE,
    )


def run_judge(
    client: Any,
    question: str,
    vector_payload: dict[str, Any],
    graph_payload: dict[str, Any],
    hybrid_payload: dict[str, Any],
) -> dict[str, Any]:
    from evaluator import evaluate

    return evaluate(client, question, vector_payload, graph_payload, hybrid_payload=hybrid_payload)


def _evidence_list(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in items or []:
        out.append(
            {
                "document_id": str(item.get("document_id", "")),
                "chunk_id": str(item.get("chunk_id", "")),
                "snippet": str(item.get("snippet", item.get("evidence_summary", ""))),
            }
        )
    return out


def normalize_result(
    index: int,
    category: str,
    question: str,
    vector_payload: dict[str, Any],
    graph_payload: dict[str, Any],
    hybrid_payload: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    """Map live payloads + judge output into the shared `result` shape."""
    methods: dict[str, Any] = {}

    methods["vector"] = {
        "answer": str(vector_payload.get("answer", "")),
        "evidence": _evidence_list(vector_payload.get("evidence_snippets", [])),
        "evidence_text": "",
        "document_ids": vector_payload.get("document_id", []),
        "chunk_ids": vector_payload.get("chunk_id", []),
        "graph_paths": [],
        "raw_paths": [],
        "query_embedding": vector_payload.get("query_embedding"),
    }
    methods["graph"] = {
        "answer": str(graph_payload.get("answer", "")),
        "evidence": _evidence_list(graph_payload.get("evidence", [])),
        "evidence_text": "",
        "document_ids": graph_payload.get("document_id", []),
        "chunk_ids": graph_payload.get("chunk_id", []),
        "graph_paths": normalize_paths(graph_payload.get("graph_paths", [])),
        "raw_paths": graph_payload.get("graph_paths", []),
        "query_embedding": None,
    }
    methods["hybrid"] = {
        "answer": str(hybrid_payload.get("answer", "")),
        "evidence": _evidence_list(hybrid_payload.get("evidence_snippets", [])),
        "evidence_text": "",
        "document_ids": hybrid_payload.get("document_id", []),
        "chunk_ids": hybrid_payload.get("chunk_id", []),
        "graph_paths": normalize_paths(hybrid_payload.get("graph_paths", [])),
    }

    for key, _, _, _ in METHODS:
        block = evaluation.get(RUBRIC_PREFIX[key], {})
        scores = block.get("category_scores", {})
        methods[key]["scores"] = {dim: scores.get(dim) for dim, _ in RUBRIC_DIMS}
        methods[key]["total"] = block.get("total_score")

    return {
        "index": index,
        "category": category,
        "question": question,
        "verdict": str(evaluation.get("verdict", "")),
        "error": "",
        "methods": methods,
    }

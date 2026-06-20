"""Hybrid RAG — parallel Vector RAG + Graph RAG with merged evidence synthesis.

Runs both retrieval systems concurrently, merges their chunk pools using a combined
score that boosts chunks appearing in both systems, then synthesises a single grounded
answer from the merged evidence and graph relationship paths.

Usage:
    python src/hybrid_rag.py ask "Who killed Eddard Stark and why?"
    python src/hybrid_rag.py ask "Why did House Stark fall?" \\
        --store data/vector/chunk_embeddings.json \\
        --chunks data/chunks/chunks.jsonl \\
        --top-k 12 --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

import vector_rag as vrag
import graph_rag as grag

load_dotenv()

LOGGER = logging.getLogger(__name__)

DEFAULT_TOP_K = 12
GRAPH_SCORE_CAP = 30.0  # graph path scores are integers; normalise to [0, 1]

# Scoring weights for merged chunk pool
VECTOR_WEIGHT = 0.60
GRAPH_WEIGHT = 0.40
OVERLAP_BOOST = 0.10  # extra credit for chunks confirmed by both systems

HYBRID_INSTRUCTIONS = """You are answering from two sources of evidence:
1. Text passages retrieved by semantic vector search
2. Knowledge-graph relationship paths from a structured entity graph

Use both to give a precise, well-supported answer. When graph evidence reveals
structural relationships (who killed whom, family ties, allegiances), reference those
directly. When text passages add narrative context or detail, incorporate them too.
Answer only from the evidence provided — do not use outside knowledge.
If the evidence is insufficient, say so clearly."""


# ── evidence merging ───────────────────────────────────────────────────────────

def _build_path_score_map(
    graph_paths: list[dict[str, Any]],
) -> dict[tuple[str, str], float]:
    """Return normalised (0–1) max path score keyed by (document_id, chunk_id)."""
    score_map: dict[tuple[str, str], float] = {}
    for path in graph_paths:
        for did_key, cid_key in [
            ("document_id", "chunk_id"),
            ("second_document_id", "second_chunk_id"),
        ]:
            doc_id = str(path.get(did_key, ""))
            chunk_id = str(path.get(cid_key, ""))
            if not doc_id or not chunk_id:
                continue
            key = (doc_id, chunk_id)
            norm = min(float(path.get("score", 0)) / GRAPH_SCORE_CAP, 1.0)
            score_map[key] = max(score_map.get(key, 0.0), norm)
    return score_map


def _merge_chunks(
    vector_chunks: list[dict[str, Any]],
    path_score_map: dict[tuple[str, str], float],
    all_graph_chunks: dict[tuple[str, str], dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Merge vector and graph chunk pools, score, deduplicate, and return top_k."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}

    # Vector-retrieved chunks (may overlap with graph)
    for chunk in vector_chunks:
        key = (str(chunk["document_id"]), str(chunk["chunk_id"]))
        vec_score = float(chunk.get("rerank_score", chunk.get("score", 0.0)))
        graph_score = path_score_map.get(key, 0.0)

        if graph_score > 0.0:
            # Chunk confirmed by both systems: apply overlap boost
            combined = (
                VECTOR_WEIGHT * vec_score
                + (GRAPH_WEIGHT - OVERLAP_BOOST) * graph_score
                + OVERLAP_BOOST
            )
            source = "both"
        else:
            combined = VECTOR_WEIGHT * vec_score
            source = "vector"

        merged[key] = {
            **chunk,
            "combined_score": round(combined, 6),
            "rerank_score": round(vec_score, 6),
            "graph_score": round(graph_score, 6),
            "source": source,
            "score": round(combined, 6),
        }

    # Graph-only chunks not already in vector results
    for key, graph_score in path_score_map.items():
        if key in merged:
            continue
        raw = all_graph_chunks.get(key)
        if raw is None:
            continue
        combined = GRAPH_WEIGHT * graph_score
        merged[key] = {
            "document_id": key[0],
            "chunk_id": key[1],
            "title": raw.get("title", ""),
            "text": raw.get("text", ""),
            "combined_score": round(combined, 6),
            "rerank_score": 0.0,
            "graph_score": round(graph_score, 6),
            "source": "graph",
            "score": round(combined, 6),
            "matched_terms": [],
        }

    ranked = sorted(merged.values(), key=lambda c: c["combined_score"], reverse=True)
    return ranked[:top_k]


# ── answer synthesis ───────────────────────────────────────────────────────────

def _synthesize_answer(
    client: OpenAI,
    question: str,
    merged_chunks: list[dict[str, Any]],
    graph_paths: list[dict[str, Any]],
    model: str,
) -> str:
    path_summaries = [
        {
            "path": p.get("path", ""),
            "evidence": p.get("evidence_summary", ""),
            "confidence": p.get("confidence", ""),
        }
        for p in graph_paths[:20]
    ]
    chunk_context = vrag.context_for_answer(merged_chunks)
    graph_context = json.dumps(path_summaries, ensure_ascii=False, indent=2)

    response = client.responses.create(
        model=model,
        instructions=HYBRID_INSTRUCTIONS,
        input=(
            f"Question:\n{question}\n\n"
            f"=== Graph Relationship Paths ===\n{graph_context}\n\n"
            f"=== Text Passages ===\n{chunk_context}"
        ),
    )
    return response.output_text.strip()


# ── public interface ───────────────────────────────────────────────────────────

def run_hybrid_rag(
    question: str,
    store_file: Path = vrag.DEFAULT_STORE_FILE,
    chunks_file: Path = grag.DEFAULT_CHUNKS_FILE,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = vrag.DEFAULT_CANDIDATE_K,
    model: str = vrag.DEFAULT_ANSWER_MODEL,
    use_llm_rerank: bool = False,
    rerank_model: str = vrag.DEFAULT_RERANK_MODEL,
) -> dict[str, Any]:
    """Run hybrid retrieval and return a structured result payload.

    Runs vector_rag and graph_rag concurrently, merges their evidence pools
    with a combined score, and synthesises a single grounded answer.
    """
    client = OpenAI()

    LOGGER.info("Starting parallel vector + graph retrieval …")
    with ThreadPoolExecutor(max_workers=2) as pool:
        vec_future = pool.submit(
            vrag.ask_question,
            client, question, store_file, top_k, candidate_k,
            model, use_llm_rerank, rerank_model,
        )
        graph_future = pool.submit(grag.run_graph_rag, question, model)

    vector_result = vec_future.result()
    graph_result = graph_future.result()
    LOGGER.info(
        "Retrieved %d vector chunks, %d graph paths",
        len(vector_result.get("retrieved_chunks", [])),
        len(graph_result.get("graph_paths", [])),
    )

    path_score_map = _build_path_score_map(graph_result.get("graph_paths", []))
    all_graph_chunks = grag.read_chunks(chunks_file)
    merged_chunks = _merge_chunks(
        vector_result.get("retrieved_chunks", []),
        path_score_map,
        all_graph_chunks,
        top_k,
    )

    source_counts = {"vector": 0, "graph": 0, "both": 0}
    for c in merged_chunks:
        source_counts[c["source"]] = source_counts.get(c["source"], 0) + 1
    LOGGER.info("Merged pool: %s", source_counts)

    graph_paths = graph_result.get("graph_paths", [])
    answer = _synthesize_answer(client, question, merged_chunks, graph_paths, model)

    doc_ids: list[str] = list(dict.fromkeys(c["document_id"] for c in merged_chunks))
    chunk_ids: list[str] = list(dict.fromkeys(c["chunk_id"] for c in merged_chunks))
    snippets = [
        {
            "document_id": c["document_id"],
            "chunk_id": c["chunk_id"],
            "snippet": vrag.evidence_snippet(c["text"], question),
            "source": c["source"],
            "matched_terms": c.get("matched_terms", []),
        }
        for c in merged_chunks
    ]

    return {
        "strategy": "hybrid",
        "answer": answer,
        "question_profile": vrag.classify_question(question),
        "intent": graph_result.get("intent", {}),
        "retrieval_config": {
            "top_k": top_k,
            "candidate_k": candidate_k,
            "vector_weight": VECTOR_WEIGHT,
            "graph_weight": GRAPH_WEIGHT,
            "overlap_boost": OVERLAP_BOOST,
            "llm_rerank_enabled": use_llm_rerank,
        },
        "retrieved_chunks": merged_chunks,
        "graph_paths": graph_paths,
        "evidence_snippets": snippets,
        "document_id": doc_ids,
        "chunk_id": chunk_ids,
    }


# ── batch-eval helper ─────────────────────────────────────────────────────────

def run_hybrid_from_results(
    question: str,
    vector_result: dict[str, Any],
    graph_result: dict[str, Any],
    chunks_file: Path = grag.DEFAULT_CHUNKS_FILE,
    top_k: int = DEFAULT_TOP_K,
    model: str = vrag.DEFAULT_ANSWER_MODEL,
) -> dict[str, Any]:
    """Produce a hybrid result from pre-computed vector and graph payloads.

    Use this in batch evaluation to avoid re-running retrieval that has
    already been performed for the other two systems.
    """
    client = OpenAI()

    path_score_map = _build_path_score_map(graph_result.get("graph_paths", []))
    all_graph_chunks = grag.read_chunks(chunks_file)
    merged_chunks = _merge_chunks(
        vector_result.get("retrieved_chunks", []),
        path_score_map,
        all_graph_chunks,
        top_k,
    )

    source_counts: dict[str, int] = {"vector": 0, "graph": 0, "both": 0}
    for c in merged_chunks:
        source_counts[c["source"]] = source_counts.get(c["source"], 0) + 1
    LOGGER.info("Hybrid merged pool: %s", source_counts)

    graph_paths = graph_result.get("graph_paths", [])
    answer = _synthesize_answer(client, question, merged_chunks, graph_paths, model)

    doc_ids: list[str] = list(dict.fromkeys(c["document_id"] for c in merged_chunks))
    chunk_ids: list[str] = list(dict.fromkeys(c["chunk_id"] for c in merged_chunks))
    snippets = [
        {
            "document_id": c["document_id"],
            "chunk_id": c["chunk_id"],
            "snippet": vrag.evidence_snippet(c["text"], question),
            "source": c["source"],
            "matched_terms": c.get("matched_terms", []),
        }
        for c in merged_chunks
    ]

    return {
        "strategy": "hybrid",
        "answer": answer,
        "question_profile": vrag.classify_question(question),
        "intent": graph_result.get("intent", {}),
        "retrieval_config": {
            "top_k": top_k,
            "vector_weight": VECTOR_WEIGHT,
            "graph_weight": GRAPH_WEIGHT,
            "overlap_boost": OVERLAP_BOOST,
        },
        "retrieved_chunks": merged_chunks,
        "graph_paths": graph_paths,
        "evidence_snippets": snippets,
        "document_id": doc_ids,
        "chunk_id": chunk_ids,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid RAG: parallel Vector + Graph retrieval over Game of Thrones."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask = subparsers.add_parser("ask", help="Ask a question using hybrid retrieval.")
    ask.add_argument("question", help="User question.")
    ask.add_argument(
        "--store",
        dest="store_file",
        type=Path,
        default=vrag.DEFAULT_STORE_FILE,
        help=f"Vector store JSON. Default: {vrag.DEFAULT_STORE_FILE}",
    )
    ask.add_argument(
        "--chunks",
        dest="chunks_file",
        type=Path,
        default=grag.DEFAULT_CHUNKS_FILE,
        help=f"Source chunks JSONL for graph evidence lookup. Default: {grag.DEFAULT_CHUNKS_FILE}",
    )
    ask.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Final merged chunks passed to the answer model. Default: {DEFAULT_TOP_K}",
    )
    ask.add_argument(
        "--candidate-k",
        type=int,
        default=vrag.DEFAULT_CANDIDATE_K,
        help=f"Vector candidates before reranking. Default: {vrag.DEFAULT_CANDIDATE_K}",
    )
    ask.add_argument(
        "--model",
        default=vrag.DEFAULT_ANSWER_MODEL,
        help=f"OpenAI answer model. Default: {vrag.DEFAULT_ANSWER_MODEL}",
    )
    ask.add_argument(
        "--llm-rerank",
        action="store_true",
        help="Enable the LLM reranking pass in the vector retrieval leg.",
    )
    ask.add_argument(
        "--rerank-model",
        default=vrag.DEFAULT_RERANK_MODEL,
        help=f"Model for optional LLM reranking. Default: {vrag.DEFAULT_RERANK_MODEL}",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    if args.command == "ask":
        result = run_hybrid_rag(
            question=args.question,
            store_file=args.store_file,
            chunks_file=args.chunks_file,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            model=args.model,
            use_llm_rerank=args.llm_rerank,
            rerank_model=args.rerank_model,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

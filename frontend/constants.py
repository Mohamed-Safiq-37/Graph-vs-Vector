"""Shared display constants for the KG-ADVANTAGE frontend."""

from __future__ import annotations

# Rubric dimensions scored 0-2 by the judge (src/evaluator.py CATEGORIES),
# paired with a short human label for the UI.
RUBRIC_DIMS: list[tuple[str, str]] = [
    ("relevance", "Relevance"),
    ("constraint_handling", "Constraint"),
    ("evidence_grounding", "Evidence"),
    ("reasoning_transparency", "Reasoning"),
    ("hallucination_resistance", "Hallucination"),
]

# (method key, display label, icon, accent color). The key maps to the CSV
# column prefixes (e.g. "vector_answer", rubric prefix "vector_rag").
METHODS: list[tuple[str, str, str, str]] = [
    ("vector", "Vector", "🔵", "#3B82F6"),
    ("graph", "Graph", "🟢", "#22C55E"),
    ("hybrid", "Hybrid", "🟣", "#A855F7"),
]

# method key -> rubric column prefix used in the CSV / evaluator output.
RUBRIC_PREFIX = {"vector": "vector_rag", "graph": "graph_rag", "hybrid": "hybrid_rag"}

MAX_TOTAL = len(RUBRIC_DIMS) * 2  # 10

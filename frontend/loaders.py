"""Data loading & normalization for the KG-ADVANTAGE frontend.

Reads the batch-evaluation CSVs and the questions file produced/used by the
existing `src/` pipeline, and normalizes every row into one shared `result`
dict that both the Static and Dynamic tabs render. Nothing here imports the
model pipelines, so the Static tab works with no API keys or Neo4j.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

# Project root = parent of this frontend/ folder (the KG-ADVANTAGE dir).
ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "data" / "evaluation"
QUESTIONS_FILE = EVAL_DIR / "kg_advantage_questions.txt"

# Allow generous CSV field sizes (evidence/path columns are large).
csv.field_size_limit(min(sys.maxsize, 2_000_000_000))

from constants import METHODS, RUBRIC_DIMS, RUBRIC_PREFIX  # noqa: E402


def list_csv_runs() -> list[Path]:
    """Return batch-result CSVs, newest first."""
    if not EVAL_DIR.exists():
        return []
    runs = sorted(EVAL_DIR.glob("batch_results*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return runs


def _parse_json(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return fallback


def _parse_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def normalize_paths(raw_paths: list[Any]) -> list[dict[str, str]]:
    """Flatten graph-path dicts into {source, rel, target} for display.

    Handles both the live `run_graph_rag` shape and the `graph_paths_json`
    CSV column, where source/target are dicts carrying a `label`.
    """
    out: list[dict[str, str]] = []
    for p in raw_paths or []:
        if not isinstance(p, dict):
            continue
        source = p.get("source", {})
        target = p.get("target", {})
        src_label = source.get("label", "") if isinstance(source, dict) else str(source)
        tgt_label = target.get("label", "") if isinstance(target, dict) else str(target)
        rel = p.get("relationship") or p.get("type") or ""
        if src_label or tgt_label:
            out.append({"source": src_label, "rel": str(rel), "target": tgt_label})
    return out


def _empty_method() -> dict[str, Any]:
    return {
        "answer": "",
        "evidence": [],
        "evidence_text": "",
        "document_ids": [],
        "chunk_ids": [],
        "graph_paths": [],
        "raw_paths": [],
        "query_embedding": None,
        "scores": {dim: None for dim, _ in RUBRIC_DIMS},
        "total": None,
    }


def _method_from_csv_row(row: dict[str, str], key: str) -> dict[str, Any]:
    method = _empty_method()
    method["answer"] = (row.get(f"{key}_answer") or "").strip()
    method["evidence_text"] = (row.get(f"{key}_evidence") or "").strip()
    method["document_ids"] = _parse_json(row.get(f"{key}_document_ids"), [])
    method["chunk_ids"] = _parse_json(row.get(f"{key}_chunk_ids"), [])
    if key == "graph":
        raw = _parse_json(row.get("graph_paths_json"), [])
        method["graph_paths"] = normalize_paths(raw)
        method["raw_paths"] = raw

    prefix = RUBRIC_PREFIX[key]
    method["total"] = _parse_int(row.get(f"{prefix}_total"))
    method["scores"] = {dim: _parse_int(row.get(f"{prefix}_{dim}")) for dim, _ in RUBRIC_DIMS}
    return method


def result_from_csv_row(row: dict[str, str]) -> dict[str, Any]:
    return {
        "index": _parse_int(row.get("index")) or 0,
        "category": (row.get("category") or "").strip(),
        "question": (row.get("question") or "").strip(),
        "verdict": (row.get("verdict") or "").strip(),
        "error": (row.get("error") or "").strip(),
        "methods": {key: _method_from_csv_row(row, key) for key, _, _, _ in METHODS},
    }


def load_results_from_csv(path: Path) -> list[dict[str, Any]]:
    """Parse a batch-results CSV (UTF-8 with BOM) into normalized results."""
    results: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            results.append(result_from_csv_row(row))
    return results


def load_questions() -> list[tuple[str, str]]:
    """Return (category, question) pairs from the questions file."""
    pairs: list[tuple[str, str]] = []
    if not QUESTIONS_FILE.exists():
        return pairs
    with QUESTIONS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            category, _, question = raw.partition("|") if "|" in raw else ("", "", raw)
            question = question.strip()
            if question:
                pairs.append((category.strip(), question))
    return pairs

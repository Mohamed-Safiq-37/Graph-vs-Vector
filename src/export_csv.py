"""Export normalized GOT graph JSON files as Neo4j-compatible CSV files.

Also writes graph_schema.json and a documents.csv listing source files.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from extract_graph import ENTITY_TYPES, RELATIONSHIP_TYPES


DEFAULT_INPUT_DIR = Path("data/graph")
DEFAULT_OUTPUT_DIR = Path("data/graph")
LOGGER = logging.getLogger(__name__)

GRAPH_SCHEMA = {
    "node_label": "GraphNode",
    "node_fields": [
        "id",
        "label",
        "types",
        "aliases",
        "category",
        "description",
        "search_text",
    ],
    "allowed_entity_types": ENTITY_TYPES,
    "allowed_relationship_types": RELATIONSHIP_TYPES,
    "relationship_fields": [
        "document_id",
        "chunk_id",
        "evidence_summary",
        "confidence",
        "certainty",
        "polarity",
        "severity",
        "scope",
    ],
    "source_of_truth": "data/chunks/chunks.jsonl",
}


def read_json(path: Path) -> Any:
    LOGGER.info("Reading %s", path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    LOGGER.info("Wrote %s", path)


def join_list(values: Any) -> str:
    if isinstance(values, list):
        return ";".join(str(v) for v in values if v)
    return str(values or "")


def write_csv(
    rows: list[dict[str, Any]], path: Path, fieldnames: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    LOGGER.info("Wrote %d row(s) to %s", len(rows), path)


def nodes_for_csv(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id:ID": node["id"],
            "label": node.get("label", ""),
            "types:string[]": join_list(node.get("types", [])),
            "aliases:string[]": join_list(node.get("aliases", [])),
            "category": node.get("category", ""),
            "description": node.get("description", ""),
            "search_text": node.get("search_text", ""),
            ":LABEL": "GraphNode",
        }
        for node in nodes
    ]


def edges_for_csv(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            ":START_ID": edge["source"],
            ":END_ID": edge["target"],
            ":TYPE": edge["type"],
            "document_id": edge["document_id"],
            "chunk_id": edge["chunk_id"],
            "evidence_summary": edge["evidence_summary"],
            "confidence": edge["confidence"],
            "certainty": edge["certainty"],
            "polarity": edge["polarity"],
            "severity": edge["severity"],
            "scope": edge["scope"],
        }
        for edge in edges
    ]


def documents_for_csv(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    doc_ids: set[str] = set()
    for edge in edges:
        if edge.get("document_id"):
            doc_ids.add(edge["document_id"])
    return [{"document_id": did} for did in sorted(doc_ids)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export GOT graph JSON to Neo4j CSV files."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    nodes = read_json(args.input_dir / "normalized_nodes.json")
    edges = read_json(args.input_dir / "normalized_edges.json")

    write_csv(
        nodes_for_csv(nodes),
        args.output_dir / "nodes.csv",
        [
            "id:ID",
            "label",
            "types:string[]",
            "aliases:string[]",
            "category",
            "description",
            "search_text",
            ":LABEL",
        ],
    )
    write_csv(
        edges_for_csv(edges),
        args.output_dir / "edges.csv",
        [
            ":START_ID",
            ":END_ID",
            ":TYPE",
            "document_id",
            "chunk_id",
            "evidence_summary",
            "confidence",
            "certainty",
            "polarity",
            "severity",
            "scope",
        ],
    )
    write_csv(
        documents_for_csv(nodes, edges),
        args.output_dir / "documents.csv",
        ["document_id"],
    )
    write_json(GRAPH_SCHEMA, args.output_dir / "graph_schema.json")


if __name__ == "__main__":
    main()

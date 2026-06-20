"""Normalize chunk-level GOT raw graph records into clean JSON files.

Merges duplicate nodes across chunks, computes search_text, corrects
relationship directions, and filters out any edge missing evidence anchors.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from extract_graph import (
    CERTAINTY_VALUES,
    CONFIDENCE_VALUES,
    ENTITY_TYPES,
    POLARITY_VALUES,
    RELATIONSHIP_TYPES,
    SEVERITY_VALUES,
)


DEFAULT_INPUT_FILE = Path("data/graph/raw_graph.jsonl")
DEFAULT_OUTPUT_DIR = Path("data/graph")
LOGGER = logging.getLogger(__name__)

ALLOWED_TYPES = set(ENTITY_TYPES)
ALLOWED_RELATIONSHIPS = set(RELATIONSHIP_TYPES)

# For direction correction: these relationships must go Character → House.
CHARACTER_TO_HOUSE_RELS = {"ALLEGIANT_TO", "MEMBER_OF"}
# House → Place direction.
HOUSE_TO_PLACE_RELS = {"RULES"}


def read_jsonl(input_file: Path) -> list[dict[str, Any]]:
    LOGGER.info("Reading raw graph from %s", input_file)
    with input_file.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(payload: Any, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def normalize_id(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def append_unique(lst: list[str], value: Any) -> None:
    item = clean_text(value)
    if item and item not in lst:
        lst.append(item)


def list_values(value: Any) -> list[str]:
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    return [clean_text(value)] if clean_text(value) else []


def enum_value(value: Any, allowed: list[str], default: str) -> str:
    item = clean_text(value).lower()
    return item if item in allowed else default


def search_text(node: dict[str, Any]) -> str:
    parts = [node["label"], *node["aliases"], node["description"]]
    return " ".join(p for p in parts if p)


def merge_node(existing: dict[str, Any], raw: dict[str, Any]) -> None:
    if not existing["label"]:
        existing["label"] = clean_text(raw.get("label"))
    if not existing["category"]:
        existing["category"] = clean_text(raw.get("category"))
    # Keep the longer description as it is likely more informative.
    if len(clean_text(raw.get("description"))) > len(existing["description"]):
        existing["description"] = clean_text(raw.get("description"))
    for node_type in list_values(raw.get("types")):
        if node_type in ALLOWED_TYPES:
            append_unique(existing["types"], node_type)
    for alias in list_values(raw.get("aliases")):
        append_unique(existing["aliases"], alias)


def build_relationship(raw: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": normalize_id(raw.get("source")),
        "target": normalize_id(raw.get("target")),
        "type": clean_text(raw.get("type")),
        "document_id": clean_text(record.get("document_id")),
        "chunk_id": clean_text(record.get("chunk_id")),
        "evidence_summary": clean_text(raw.get("evidence_summary")),
        "confidence": enum_value(raw.get("confidence"), CONFIDENCE_VALUES, "low"),
        "certainty": enum_value(raw.get("certainty"), CERTAINTY_VALUES, "is"),
        "polarity": enum_value(raw.get("polarity"), POLARITY_VALUES, "neutral"),
        "severity": enum_value(raw.get("severity"), SEVERITY_VALUES, "not_stated"),
        "scope": clean_text(raw.get("scope")),
    }


def correct_direction(rel: dict[str, Any], nodes_by_id: dict[str, dict[str, Any]]) -> None:
    """Flip relationships whose direction was emitted backwards by the LLM."""
    rel_type = rel["type"]
    src_types = set(nodes_by_id.get(rel["source"], {}).get("types", []))
    tgt_types = set(nodes_by_id.get(rel["target"], {}).get("types", []))

    # ALLEGIANT_TO / MEMBER_OF must be Character → House.
    if rel_type in CHARACTER_TO_HOUSE_RELS:
        if "House" in src_types and "Character" in tgt_types:
            rel["source"], rel["target"] = rel["target"], rel["source"]

    # RULES must be House → Place.
    if rel_type in HOUSE_TO_PLACE_RELS:
        if "Place" in src_types and "House" in tgt_types:
            rel["source"], rel["target"] = rel["target"], rel["source"]

    # HOLDS_TITLE must be Character → Title.
    if rel_type == "HOLDS_TITLE":
        if "Title" in src_types and "Character" in tgt_types:
            rel["source"], rel["target"] = rel["target"], rel["source"]

    # KILLED / BETRAYED / RAISED / PARENT_OF: both ends should be Character.
    # No structural flip needed; trust the LLM here.


def collect_graph(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes_by_id: dict[str, dict[str, Any]] = {}
    relationships: list[dict[str, Any]] = []

    for record in records:
        for raw_node in record.get("nodes", []):
            node_id = normalize_id(raw_node.get("id"))
            if not node_id:
                continue
            node = nodes_by_id.setdefault(
                node_id,
                {
                    "id": node_id,
                    "label": "",
                    "types": [],
                    "aliases": [],
                    "category": "",
                    "description": "",
                    "search_text": "",
                },
            )
            merge_node(node, raw_node)

        for raw_rel in record.get("relationships", []):
            rel = build_relationship(raw_rel, record)
            if rel["type"] in ALLOWED_RELATIONSHIPS:
                relationships.append(rel)

    nodes = [nodes_by_id[nid] for nid in sorted(nodes_by_id)]
    for node in nodes:
        node["search_text"] = search_text(node)

    node_ids = set(nodes_by_id)
    for rel in relationships:
        correct_direction(rel, nodes_by_id)

    # Only keep edges that are fully anchored (both endpoints exist + evidence).
    edges = [
        rel
        for rel in relationships
        if rel["source"] in node_ids
        and rel["target"] in node_ids
        and rel["document_id"]
        and rel["chunk_id"]
        and rel["evidence_summary"]
    ]
    return nodes, edges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize GOT raw graph JSONL into clean node/edge JSON."
    )
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    nodes, edges = collect_graph(read_jsonl(args.input_file))
    write_json(nodes, args.output_dir / "normalized_nodes.json")
    write_json(edges, args.output_dir / "normalized_edges.json")
    LOGGER.info("Wrote %d node(s)", len(nodes))
    LOGGER.info("Wrote %d edge(s)", len(edges))


if __name__ == "__main__":
    main()

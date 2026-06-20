"""Extract a GOT knowledge graph from chunk JSONL using OpenAI structured output.

Node properties mirror the SleepGraph pattern:
  id, label, types[], aliases[], category, description

Relationship properties:
  source, target, type, evidence_summary, confidence, certainty,
  polarity, severity, scope

Every edge carries document_id + chunk_id so it can always be traced back to source text.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


DEFAULT_INPUT_FILE = Path("data/chunks/chunks.jsonl")
DEFAULT_OUTPUT_FILE = Path("data/graph/raw_graph.jsonl")
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LOGGER = logging.getLogger(__name__)

ENTITY_TYPES = ["Character", "House", "Place", "Title", "Event"]
RELATIONSHIP_TYPES = [
    "MARRIED",
    "BETROTHED_TO",
    "PARENT_OF",
    "SIBLING_OF",
    "KILLED",
    "BETRAYED",
    "CONSPIRED_WITH",
    "RAISED",
    "ALLEGIANT_TO",
    "MEMBER_OF",
    "HOLDS_TITLE",
    "FRIENDS_WITH",
    "RULES",
    "LOCATED_AT",
]
CONFIDENCE_VALUES = ["high", "medium", "low"]
CERTAINTY_VALUES = ["may", "can", "is"]
POLARITY_VALUES = ["positive", "negative", "neutral"]
SEVERITY_VALUES = ["mild", "moderate", "serious", "not_stated"]

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "types": {
                        "type": "array",
                        "items": {"type": "string", "enum": ENTITY_TYPES},
                    },
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "category": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["id", "label", "types", "aliases", "category", "description"],
                "additionalProperties": False,
            },
        },
        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": RELATIONSHIP_TYPES,
                    },
                    "evidence_summary": {"type": "string"},
                    "confidence": {"type": "string", "enum": CONFIDENCE_VALUES},
                    "certainty": {"type": "string", "enum": CERTAINTY_VALUES},
                    "polarity": {"type": "string", "enum": POLARITY_VALUES},
                    "severity": {"type": "string", "enum": SEVERITY_VALUES},
                    "scope": {"type": "string"},
                },
                "required": [
                    "source",
                    "target",
                    "type",
                    "evidence_summary",
                    "confidence",
                    "certainty",
                    "polarity",
                    "severity",
                    "scope",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["nodes", "relationships"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = f"""Extract a Game of Thrones knowledge graph from one chunk only.

Return JSON only and follow the schema exactly.
Use only facts directly stated in this chunk. Do not infer from general knowledge, other chunks, or outside information.
Do not create a relationship unless the chunk text directly supports it.

Use only these node types: {", ".join(ENTITY_TYPES)}.
Use only these relationship types: {", ".join(RELATIONSHIP_TYPES)}.

Node guidance:
- id: stable lowercase snake_case (e.g., eddard_stark, house_stark, winterfell).
- label: human display name (e.g., "Eddard Stark", "House Stark", "Winterfell").
- types: one or more matching types from the allowed list.
- aliases: alternative names and nicknames mentioned or clearly implied in the chunk
  (e.g., ["Ned", "Lord Stark"] for Eddard Stark).
- category: compact practical grouping such as "stark_family", "lannister_family",
  "targaryen_family", "kingsguard", "small_council", "north", "westerlands",
  "dragonstone", "politics"; use empty string if none fits.
- description: one short sentence grounded in this chunk only.

Relationship direction rules — follow exactly:
- MARRIED:      (Character) → (Character)   e.g. Ned MARRIED Catelyn
- BETROTHED_TO: (Character) → (Character)   use only when the betrothal did NOT result in marriage (broken or never consummated).
                e.g. "Lyanna was betrothed to Robert" → source: lyanna_stark, target: robert_baratheon
- PARENT_OF:    parent → child              e.g. Eddard PARENT_OF Robb
- SIBLING_OF:   (Character) → (Character)   either direction is fine
- KILLED:       killer → victim             CRITICAL: source=the one who does the killing, target=the one who dies.
                e.g. "Jaime killed the Mad King" → source: jaime_lannister, target: aerys_ii_targaryen
                e.g. "Joffrey had Ned executed" → source: king_joffrey_baratheon, target: eddard_stark
                e.g. "Walder Frey killed Robb" → source: walder_frey, target: robb_stark
                NEVER put the victim as source. The killer acts on the victim.
- BETRAYED:     betrayer → betrayed         source=the one who betrays, target=the one who is betrayed.
                e.g. "Theon betrayed Robb" → source: theon_greyjoy, target: robb_stark
- CONSPIRED_WITH: (Character) → (Character)   use when the chunk states two or more people planned or schemed together.
                e.g. "Tywin, Frey, and Bolton planned the Red Wedding together" →
                     tywin_lannister CONSPIRED_WITH walder_frey,
                     tywin_lannister CONSPIRED_WITH roose_bolton,
                     walder_frey CONSPIRED_WITH roose_bolton
                Emit one edge per pair of conspirators. Either direction is fine.
- RAISED:       foster_parent → fostered_child
- ALLEGIANT_TO: (Character) → (House)
- MEMBER_OF:    (Character) → (House)
- HOLDS_TITLE:  (Character) → (Title)
- FRIENDS_WITH: (Character) → (Character)   either direction
- RULES:        (House) → (Place)
- LOCATED_AT:   (Character) → (Place)

Relationship metadata:
- evidence_summary: short quote-like phrase from the chunk supporting this relationship.
- certainty: "is" for direct stated facts, "can" for capability/possible, "may" for uncertain claims.
- polarity: "positive" for alliance/beneficial (MARRIED, BETROTHED_TO, FRIENDS_WITH, ALLEGIANT_TO, MEMBER_OF,
  HOLDS_TITLE, RULES, LOCATED_AT, RAISED); "negative" for harmful/antagonistic (KILLED, BETRAYED, CONSPIRED_WITH);
  "neutral" for structural/familial (PARENT_OF, SIBLING_OF).
- severity: "not_stated" for almost all GOT relationships; use "serious" only for KILLED.
- scope: temporal or contextual qualifier from the chunk (e.g., "during Robert's Rebellion",
  "at the Red Wedding"); empty string if not stated.
"""


def read_jsonl(input_file: Path) -> list[dict[str, Any]]:
    LOGGER.info("Reading chunks from %s", input_file)
    with input_file.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(records: list[dict[str, Any]], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_user_prompt(chunk: dict[str, Any]) -> str:
    return (
        "Extract graph facts from this one chunk only.\n"
        f"document_id: {chunk.get('document_id', '')}\n"
        f"chunk_id: {chunk.get('chunk_id', '')}\n"
        f"text:\n{chunk.get('text', '')}"
    )


def extract_graph_for_chunk(client: OpenAI, model: str, chunk: dict[str, Any]) -> dict[str, Any]:
    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=build_user_prompt(chunk),
        text={
            "format": {
                "type": "json_schema",
                "name": "got_chunk_extraction",
                "schema": EXTRACTION_SCHEMA,
                "strict": True,
            }
        },
    )
    graph = json.loads(response.output_text)
    return {
        "document_id": chunk.get("document_id", ""),
        "chunk_id": chunk.get("chunk_id", ""),
        "nodes": graph.get("nodes", []),
        "relationships": graph.get("relationships", []),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract GOT knowledge graph from chunk JSONL."
    )
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional chunk count for smoke testing.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for graph extraction.")

    chunks = read_jsonl(args.input_file)
    if args.limit is not None:
        chunks = chunks[: args.limit]

    client = OpenAI()
    records: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        LOGGER.info("Processing chunk %d/%d: %s", idx, len(chunks), chunk["chunk_id"])
        records.append(extract_graph_for_chunk(client, args.model, chunk))

    write_jsonl(records, args.output_file)
    LOGGER.info("Wrote %d record(s) to %s", len(records), args.output_file)


if __name__ == "__main__":
    main()

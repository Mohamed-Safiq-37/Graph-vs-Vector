"""Import normalized GOT graph into Neo4j using the Python driver.

Reads data/graph/normalized_nodes.json and normalized_edges.json.
No cypher-shell or CSV file copying needed — just run:

    python src/import_graph.py

Credentials and database name are loaded from .env.
Use --clear to wipe the database before importing.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

DEFAULT_NODES_FILE = Path("data/graph/normalized_nodes.json")
DEFAULT_EDGES_FILE = Path("data/graph/normalized_edges.json")
LOGGER = logging.getLogger(__name__)

ALLOWED_RELATIONSHIP_TYPES = {
    "MARRIED", "BETROTHED_TO", "PARENT_OF", "SIBLING_OF", "KILLED", "BETRAYED",
    "CONSPIRED_WITH", "RAISED", "ALLEGIANT_TO", "MEMBER_OF", "HOLDS_TITLE",
    "FRIENDS_WITH", "RULES", "LOCATED_AT",
}

NODE_BATCH_SIZE = 100
EDGE_BATCH_SIZE = 100


def neo4j_config() -> dict[str, str]:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    database = os.getenv("NEO4J_DB_NAME", "neo4j")
    if not password:
        raise RuntimeError("NEO4J_PASSWORD is required in .env")
    return {"uri": uri, "username": username, "password": password, "database": database}


def read_json(path: Path) -> list[dict[str, Any]]:
    LOGGER.info("Reading %s", path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def create_constraint(session: Any) -> None:
    session.run(
        "CREATE CONSTRAINT graph_node_id IF NOT EXISTS "
        "FOR (n:GraphNode) REQUIRE n.id IS UNIQUE"
    )
    LOGGER.info("Constraint ensured: GraphNode.id is unique")


def import_nodes(session: Any, nodes: list[dict[str, Any]]) -> None:
    total = 0
    for start in range(0, len(nodes), NODE_BATCH_SIZE):
        batch = nodes[start : start + NODE_BATCH_SIZE]
        session.run(
            """
            UNWIND $batch AS row
            MERGE (n:GraphNode {id: row.id})
            SET
              n.label       = row.label,
              n.types       = row.types,
              n.aliases     = row.aliases,
              n.category    = CASE row.category WHEN '' THEN null ELSE row.category END,
              n.description = row.description,
              n.search_text = row.search_text
            """,
            batch=batch,
        )
        total += len(batch)
        LOGGER.info("Nodes: %d / %d", total, len(nodes))


def import_edges(session: Any, edges: list[dict[str, Any]]) -> None:
    # Relationship type cannot be a Cypher parameter, so group by type and
    # build one validated query per type to prevent injection.
    by_type: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        rel_type = edge.get("type", "")
        if rel_type not in ALLOWED_RELATIONSHIP_TYPES:
            LOGGER.warning("Skipping unknown relationship type %r", rel_type)
            continue
        by_type.setdefault(rel_type, []).append(edge)

    total = 0
    for rel_type, rel_edges in by_type.items():
        query = f"""
            UNWIND $batch AS row
            MATCH (source:GraphNode {{id: row.source}})
            MATCH (target:GraphNode {{id: row.target}})
            MERGE (source)-[r:{rel_type} {{
                document_id:      row.document_id,
                chunk_id:         row.chunk_id,
                evidence_summary: row.evidence_summary
            }}]->(target)
            SET
              r.confidence = row.confidence,
              r.certainty  = row.certainty,
              r.polarity   = row.polarity,
              r.severity   = row.severity,
              r.scope      = CASE row.scope WHEN '' THEN null ELSE row.scope END
        """
        for start in range(0, len(rel_edges), EDGE_BATCH_SIZE):
            session.run(query, batch=rel_edges[start : start + EDGE_BATCH_SIZE])
        total += len(rel_edges)
        LOGGER.info("  [%s] %d edge(s)", rel_type, len(rel_edges))

    LOGGER.info("Total edges: %d", total)


def print_summary(session: Any) -> None:
    node_count = session.run("MATCH (n:GraphNode) RETURN count(n) AS c").single()["c"]
    edge_count = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"\nImport complete")
    print(f"  Nodes : {node_count}")
    print(f"  Edges : {edge_count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import normalized GOT graph into Neo4j via Python driver."
    )
    parser.add_argument("--nodes-file", type=Path, default=DEFAULT_NODES_FILE)
    parser.add_argument("--edges-file", type=Path, default=DEFAULT_EDGES_FILE)
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all existing nodes and edges before importing.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    cfg = neo4j_config()
    LOGGER.info("Connecting  uri=%s  database=%s", cfg["uri"], cfg["database"])

    nodes = read_json(args.nodes_file)
    edges = read_json(args.edges_file)

    with GraphDatabase.driver(cfg["uri"], auth=(cfg["username"], cfg["password"])) as driver:
        driver.verify_connectivity()
        LOGGER.info("Connection OK")

        with driver.session(database=cfg["database"]) as session:
            if args.clear:
                session.run("MATCH (n) DETACH DELETE n")
                LOGGER.info("Cleared existing graph")

            create_constraint(session)
            import_nodes(session, nodes)
            import_edges(session, edges)
            print_summary(session)


if __name__ == "__main__":
    main()

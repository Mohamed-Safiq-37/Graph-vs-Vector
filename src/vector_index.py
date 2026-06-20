"""Build and inspect a local vector embedding store over GOT chunks.

Embeds title + text for each chunk using text-embedding-3-small.
Output is a flat JSON file at data/vector/chunk_embeddings.json.

Usage:
  python src/vector_index.py index
  python src/vector_index.py show
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Neo4j connection defaults — shared by any script that opens a driver.
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_DB_NAME = os.getenv("NEO4J_DB_NAME", "neo4j")

DEFAULT_CHUNKS_FILE = Path("data/chunks/chunks.jsonl")
DEFAULT_STORE_FILE = Path("data/vector/chunk_embeddings.json")
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64
LOGGER = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_store(store: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(store, fh, ensure_ascii=False)
        fh.write("\n")


def read_store(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def compact(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def embed_texts(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        embeddings.extend(item.embedding for item in response.data)
        LOGGER.info(
            "Embedded %d / %d",
            min(start + len(batch), len(texts)),
            len(texts),
        )
    return embeddings


def build_store(
    client: OpenAI,
    chunks_file: Path,
    store_file: Path,
    model: str,
) -> None:
    chunks = [c for c in read_jsonl(chunks_file) if c.get("text", "").strip()]
    # Embedding title + text gives better semantic coverage when titles name key entities.
    inputs = [compact(f"{c.get('title', '')}\n{c['text']}") for c in chunks]
    embeddings = embed_texts(client, inputs, model)

    records = [
        {
            "document_id": c.get("document_id", ""),
            "chunk_id": c.get("chunk_id", ""),
            "title": c.get("title", ""),
            "text": c["text"],
            "text_hash": hashlib.sha1(compact(c["text"]).encode()).hexdigest(),
            "embedding": emb,
        }
        for c, emb in zip(chunks, embeddings)
    ]
    write_store({"embedding_model": model, "chunks": records}, store_file)
    LOGGER.info("Wrote %d embedding(s) to %s", len(records), store_file)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def show_store(store_file: Path) -> None:
    store = read_store(store_file)
    chunks = store.get("chunks", [])
    print(f"Embedding model : {store.get('embedding_model', 'unknown')}")
    print(f"Total chunks    : {len(chunks)}")
    print()
    for idx, chunk in enumerate(chunks, start=1):
        vec = chunk.get("embedding", [])
        print(
            f"[{idx:02d}] {chunk['chunk_id']}"
            f"  dim={len(vec)}"
            f"  text={repr(chunk['text'][:80])}..."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or inspect the GOT vector embedding store."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    idx = subparsers.add_parser("index", help="Embed all chunks and write the store.")
    idx.add_argument(
        "--chunks-file",
        type=Path,
        default=DEFAULT_CHUNKS_FILE,
        help=f"Chunk JSONL. Default: {DEFAULT_CHUNKS_FILE}",
    )
    idx.add_argument(
        "--store-file",
        type=Path,
        default=DEFAULT_STORE_FILE,
        help=f"Output embedding JSON. Default: {DEFAULT_STORE_FILE}",
    )
    idx.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"OpenAI embedding model. Default: {DEFAULT_EMBEDDING_MODEL}",
    )

    show = subparsers.add_parser("show", help="Print a summary of the stored embeddings.")
    show.add_argument(
        "--store-file",
        type=Path,
        default=DEFAULT_STORE_FILE,
        help=f"Embedding JSON. Default: {DEFAULT_STORE_FILE}",
    )

    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required.")

    if args.command == "index":
        build_store(OpenAI(), args.chunks_file, args.store_file, args.embedding_model)
    elif args.command == "show":
        show_store(args.store_file)


if __name__ == "__main__":
    main()

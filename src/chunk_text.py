"""Chunk Game of Thrones passage txt files into JSONL records.

Uses sentence-aware chunking with character overlap so short paragraphs
retain context across chunk boundaries.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = Path("passages")
DEFAULT_OUTPUT_FILE = Path("data/chunks/chunks.jsonl")
DEFAULT_CHUNK_SIZE = 150
DEFAULT_OVERLAP = 40
LOGGER = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into sentence-aligned chunks with character-level overlap."""
    text = normalize_text(text)
    if not text:
        return []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(sentences):
        # Greedily fill up to chunk_size characters.
        end = start
        length = 0
        while end < len(sentences):
            sep = 1 if end > start else 0
            addition = sep + len(sentences[end])
            if length + addition > chunk_size and end > start:
                break
            length += addition
            end += 1

        chunks.append(" ".join(sentences[start:end]))

        if end >= len(sentences):
            break

        # Walk back from 'end' to find where the overlap region starts.
        # The next chunk will begin there so consecutive chunks share ~overlap chars.
        back_chars = 0
        next_start = end
        for k in range(end - 1, start, -1):
            back_chars += len(sentences[k]) + 1
            if back_chars >= overlap:
                next_start = k
                break

        # Always advance by at least one sentence to prevent infinite loops.
        start = max(start + 1, next_start)

    return [c for c in chunks if c]


def document_id_for(path: Path) -> str:
    return path.stem


def title_for(document_id: str) -> str:
    """Human-readable title derived from the filename stem."""
    name = re.sub(r"^\d+-", "", document_id)
    return " ".join(word.capitalize() for word in name.split("-"))


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def build_chunk_records(
    txt_paths: list[Path], chunk_size: int, overlap: int
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in txt_paths:
        document_id = document_id_for(path)
        title = title_for(document_id)
        text = read_txt(path)
        text_chunks = chunk_text_with_overlap(text, chunk_size, overlap)
        LOGGER.info(
            "document_id=%s  title=%r  chunks=%d",
            document_id,
            title,
            len(text_chunks),
        )
        for idx, chunk_text in enumerate(text_chunks, start=1):
            records.append(
                {
                    "document_id": document_id,
                    "chunk_id": f"{document_id}_{idx:04d}",
                    "title": title,
                    "text": chunk_text,
                }
            )
    return records


def write_jsonl(records: list[dict[str, Any]], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chunk GOT passage txt files into JSONL with overlap."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing *.txt passage files. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Chunk JSONL output file. Default: {DEFAULT_OUTPUT_FILE}",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Max characters per chunk. Default: {DEFAULT_CHUNK_SIZE}",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"Overlap characters between consecutive chunks. Default: {DEFAULT_OVERLAP}",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    txt_paths = sorted(args.input_dir.glob("*.txt"))
    if not txt_paths:
        LOGGER.warning("No *.txt files found in %s", args.input_dir)
        write_jsonl([], args.output_file)
        return

    records = build_chunk_records(txt_paths, args.chunk_size, args.overlap)
    write_jsonl(records, args.output_file)
    LOGGER.info("Wrote %d chunk(s) to %s", len(records), args.output_file)


if __name__ == "__main__":
    main()

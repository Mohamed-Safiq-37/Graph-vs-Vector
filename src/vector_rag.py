"""Vector RAG CLI over Game of Thrones text chunks.

Retrieval pipeline:
- Query expansion for common GOT character/house name variations.
- Larger candidate retrieval followed by hybrid reranking.
- Optional LLM reranking for stricter experiments.
- Deduplication before answer synthesis.

Usage:
    python src/vector_rag.py index
    python src/vector_rag.py ask "Who are the members of House Stark?"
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


DEFAULT_CHUNKS_FILE = Path("data/chunks/chunks.jsonl")
DEFAULT_STORE_FILE = Path("data/vector/chunk_embeddings.json")
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_ANSWER_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_RERANK_MODEL = os.getenv("OPENAI_RERANK_MODEL", DEFAULT_ANSWER_MODEL)
DEFAULT_TOP_K = 10
DEFAULT_CANDIDATE_K = 30
EMBEDDING_BATCH_SIZE = 64
LOGGER = logging.getLogger(__name__)

STOP_WORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "can",
    "did",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "into",
    "not",
    "that",
    "the",
    "this",
    "was",
    "what",
    "when",
    "which",
    "who",
    "with",
    "would",
}

EVIDENCE_CUE_TERMS = {
    "allegiance",
    "ally",
    "ancestor",
    "battle",
    "betray",
    "betrayal",
    "betrothal",
    "betrothed",
    "claim",
    "commander",
    "conflict",
    "conspiracy",
    "conspired",
    "crown",
    "death",
    "enemy",
    "family",
    "fight",
    "fostered",
    "grandson",
    "grandfather",
    "hierarchy",
    "house",
    "kill",
    "killing",
    "king",
    "knight",
    "lady",
    "lineage",
    "lord",
    "loyal",
    "loyalty",
    "marriage",
    "marry",
    "member",
    "murder",
    "noble",
    "orchestrated",
    "pledge",
    "plotted",
    "poison",
    "poisoned",
    "power",
    "queen",
    "rank",
    "rebel",
    "reign",
    "rule",
    "ruling",
    "schemed",
    "steward",
    "sworn",
    "throne",
    "title",
    "traitor",
    "ward",
    "war",
    "wed",
    "wedding",
}

CONFLICT_TERMS = {
    "assassin",
    "battle",
    "betray",
    "betrayal",
    "blood",
    "conspiracy",
    "conspired",
    "dead",
    "death",
    "enemy",
    "execute",
    "kill",
    "killed",
    "murder",
    "orchestrated",
    "plotted",
    "poison",
    "poisoned",
    "rebel",
    "rebellion",
    "revenge",
    "schemed",
    "slain",
    "traitor",
    "treachery",
    "war",
    "wound",
}

ALLIANCE_TERMS = {
    "allegiance",
    "ally",
    "banner",
    "betrothed",
    "betrothal",
    "fostered",
    "friend",
    "honor",
    "house",
    "knight",
    "lord",
    "loyal",
    "loyalty",
    "married",
    "oath",
    "protect",
    "raised",
    "sworn",
    "vassal",
    "ward",
    "wed",
}

# GOT-specific synonym expansions to overcome vocabulary mismatch.
QUERY_EXPANSIONS: dict[str, list[str]] = {
    # ── existing characters ───────────────────────────────────────────────
    "ned": ["eddard stark", "lord stark", "stark"],
    "eddard": ["ned stark", "lord stark"],
    "jon": ["jon snow", "bastard", "snow", "aegon targaryen"],
    "cersei": ["queen cersei", "lannister"],
    "tywin": ["lord tywin", "lannister", "warden"],
    "daenerys": ["dany", "khaleesi", "targaryen", "mother of dragons", "stormborn"],
    "dany": ["daenerys", "khaleesi", "targaryen"],
    "robb": ["robb stark", "king in the north"],
    "sansa": ["sansa stark", "stark"],
    "arya": ["arya stark", "stark"],
    "bran": ["brandon stark", "stark"],
    "catelyn": ["lady stark", "tully", "cat"],
    "jamie": ["kingslayer", "lannister"],
    "jaime": ["kingslayer", "lannister"],
    "tyrion": ["imp", "lannister"],
    # ── new characters from passages 09-13 ───────────────────────────────
    "rickard": ["rickard stark", "lord stark", "stark"],
    "lyanna": ["lyanna stark", "stark", "tower of joy"],
    "benjen": ["benjen stark", "first ranger", "stark"],
    "hoster": ["hoster tully", "lord tully", "tully", "riverrun"],
    "lysa": ["lysa tully", "lysa arryn", "tully", "arryn"],
    "edmure": ["edmure tully", "tully", "riverrun"],
    "rhaella": ["rhaella targaryen", "targaryen"],
    "rhaegar": ["rhaegar targaryen", "prince of dragonstone", "targaryen"],
    "viserys": ["viserys targaryen", "targaryen"],
    "elia": ["elia martell", "princess", "martell"],
    "oberyn": ["red viper", "oberyn martell", "martell"],
    "margaery": ["margaery tyrell", "tyrell", "queen"],
    "tommen": ["tommen baratheon", "baratheon", "king"],
    "renly": ["renly baratheon", "baratheon"],
    "mormont": ["jeor mormont", "old bear", "lord commander"],
    "jeor": ["jeor mormont", "lord commander"],
    "alliser": ["alliser thorne", "master at arms"],
    "thorne": ["alliser thorne"],
    "janos": ["janos slynt", "city watch"],
    "slynt": ["janos slynt", "city watch"],
    "petyr": ["petyr baelish", "littlefinger"],
    "littlefinger": ["petyr baelish", "lord baelish"],
    "baelish": ["petyr baelish", "littlefinger"],
    "walder": ["walder frey", "frey"],
    "roose": ["roose bolton", "bolton"],
    # ── houses / places ───────────────────────────────────────────────────
    "lannister": ["house lannister", "casterly rock", "lion", "westerlands"],
    "stark": ["house stark", "winterfell", "wolf", "north"],
    "targaryen": ["house targaryen", "dragonstone", "dragon"],
    "baratheon": ["house baratheon", "storms end"],
    "tully": ["house tully", "riverrun", "riverlands"],
    "arryn": ["house arryn", "eyrie", "vale"],
    "martell": ["house martell", "dorne", "sunspear"],
    "tyrell": ["house tyrell", "highgarden", "reach"],
    "frey": ["house frey", "twins"],
    "bolton": ["house bolton", "dreadfort"],
    "greyjoy": ["house greyjoy", "pyke", "iron islands"],
    "winterfell": ["stark seat", "north"],
    "eyrie": ["house arryn", "vale of arryn"],
    # ── concept expansions ────────────────────────────────────────────────
    "throne": ["iron throne", "king", "ruler", "rule"],
    "kill": ["killed", "murder", "death", "slain"],
    "killed": ["murder", "death", "slain", "executed"],
    "betray": ["betrayal", "traitor", "treachery", "turncloak"],
    "conspire": ["conspiracy", "plotted", "schemed", "planned"],
    "conspired": ["conspiracy", "plot", "scheme", "orchestrated"],
    "married": ["wife", "husband", "wedding", "spouse"],
    "betrothed": ["betrothal", "promised", "engaged"],
    "allegiance": ["loyal", "sworn", "banner", "vassal"],
    "member": ["member of", "belonging to", "part of"],
    "rules": ["lord of", "controls", "governs"],
    "grandfather": ["father", "parent", "ancestor"],
    "grandmother": ["mother", "parent", "ancestor"],
    "ward": ["raised", "fostered", "wardship"],
    "hierarchy": ["rank", "command", "order", "structure"],
    "commander": ["lord commander", "mormont", "jon snow"],
}

ANSWER_INSTRUCTIONS = """You answer questions about Game of Thrones characters, houses, places, and events.

You have NO prior knowledge of this domain. Answer strictly and only from the retrieved context provided. If the context does not contain enough information, say "I cannot answer from the provided context."

Rules:
- Answer only from the retrieved chunks in the user message.
- Do not use outside knowledge or general GOT lore not present in the retrieved text.
- If the chunks do not contain enough information, say that clearly.
- Keep the answer concise and grounded in the retrieved text.

For conflict, political, or relationship questions:
- Compare allegiances, family ties, conflicts, and betrayals when the retrieved chunks support them.
- Do not treat absence of evidence as proof of innocence or alliance.
- If the user asks about exclusions or negations, identify what the retrieved text does and does not support.
- If evidence is mixed or incomplete, say so clearly.
- Prefer a direct answer first, then a short evidence-based explanation.
"""

LLM_RERANK_INSTRUCTIONS = """You are reranking retrieved chunks for a grounded VectorRAG answer about Game of Thrones.

Score each chunk for usefulness to answer the question using only the chunk text.
Return JSON only with this shape:
{"scores": [{"index": 1, "score": 0-5, "reason": "short reason"}]}

Scoring guidance:
5 = directly answers the question or contains strong character/house/event evidence.
4 = highly relevant supporting evidence.
3 = relevant background but incomplete.
2 = weakly relevant.
1 = barely related.
0 = irrelevant.
"""


def read_jsonl(input_file: Path) -> list[dict[str, Any]]:
    LOGGER.info("Reading chunks from %s", input_file)
    with input_file.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def read_store(store_file: Path) -> dict[str, Any]:
    with store_file.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_store(store: dict[str, Any], store_file: Path) -> None:
    store_file.parent.mkdir(parents=True, exist_ok=True)
    with store_file.open("w", encoding="utf-8") as file:
        json.dump(store, file, ensure_ascii=False)
        file.write("\n")


def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for vector RAG.")


def compact_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def word_terms(text: str) -> set[str]:
    terms = set()
    for term in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower()):
        if len(term) <= 2:
            continue
        terms.add(term)
        if term.endswith("s") and len(term) > 4:
            terms.add(term[:-1])
    return terms


def question_terms(question: str) -> set[str]:
    return word_terms(question) - STOP_WORDS


def expanded_query_terms(question: str) -> set[str]:
    terms = set(question_terms(question))
    lowered = question.lower()
    for key, expansions in QUERY_EXPANSIONS.items():
        if key in terms or key in lowered:
            for expansion in expansions:
                terms.update(word_terms(expansion))
    return terms - STOP_WORDS


def expanded_query_text(question: str) -> str:
    expansions = sorted(expanded_query_terms(
        question) - question_terms(question))
    if not expansions:
        return question
    return question + "\nRelevant alternate wording: " + ", ".join(expansions[:40])


def classify_question(question: str) -> dict[str, Any]:
    terms = expanded_query_terms(question)
    lowered = question.lower()
    asks_conflict = bool(terms & CONFLICT_TERMS) or any(
        phrase in lowered for phrase in ("killed by", "betrayed", "without", "avoid", "enemy of", "against")
    )
    asks_conspiracy = any(
        phrase in lowered for phrase in (
            "conspired", "conspiracy", "planned", "plotted", "schemed", "orchestrated",
            "who planned", "red wedding", "poisoned", "who poisoned",
        )
    )
    asks_political = any(
        phrase in lowered for phrase in ("who rules", "allegiance", "more powerful", "loyal to", "sworn to", "compare")
    )
    asks_explanation = lowered.startswith(
        "why") or "explain" in lowered or "trace" in lowered
    asks_family = any(
        phrase in lowered for phrase in (
            "grandfather", "grandmother", "ancestor", "descended", "lineage",
            "related to", "blood relation", "family tree", "grandchild", "nephew", "aunt", "uncle",
            "betrothed", "betrothal", "through marriage", "connected through",
        )
    )
    asks_hierarchy = any(
        phrase in lowered for phrase in (
            "chain of command", "rank", "served under", "hierarchy",
            "lord commander", "first ranger", "steward", "ranger", "builder",
            "who served", "who held",
        )
    )
    return {
        "expanded_terms": sorted(terms),
        "asks_conflict": asks_conflict,
        "asks_conspiracy": asks_conspiracy,
        "asks_political": asks_political,
        "asks_explanation": asks_explanation,
        "asks_family": asks_family,
        "asks_hierarchy": asks_hierarchy,
    }


def embed_texts(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start: start + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        embeddings.extend(item.embedding for item in response.data)
        LOGGER.info("Embedded %d/%d text(s)",
                    min(start + len(batch), len(texts)), len(texts))
    return embeddings


def build_store(client: OpenAI, chunks_file: Path, store_file: Path, model: str) -> None:
    chunks = [chunk for chunk in read_jsonl(
        chunks_file) if chunk.get("text", "").strip()]
    embedding_inputs = [compact_text(
        f"{chunk.get('title', '')}\n{chunk['text']}") for chunk in chunks]
    embeddings = embed_texts(client, embedding_inputs, model)
    records = [
        {
            "document_id": chunk.get("document_id", ""),
            "chunk_id": chunk.get("chunk_id", ""),
            "title": chunk.get("title", ""),
            "text": chunk["text"],
            "text_hash": hashlib.sha1(compact_text(chunk["text"]).encode("utf-8")).hexdigest(),
            "embedding": embedding,
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]
    write_store({"embedding_model": model, "chunks": records}, store_file)
    LOGGER.info("Wrote %d chunk embedding(s) to %s", len(records), store_file)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(lv * rv for lv, rv in zip(left, right))
    left_norm = math.sqrt(sum(v * v for v in left))
    right_norm = math.sqrt(sum(v * v for v in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def lexical_score(text: str, terms: set[str]) -> float:
    text_terms = word_terms(text)
    if not terms:
        return 0.0
    direct_hits = len(terms & text_terms)
    coverage = direct_hits / max(len(terms), 1)
    phrase_bonus = 0.0
    lowered = text.lower()
    for phrase in (
        "house stark", "house lannister", "house targaryen", "house baratheon",
        "house tully", "house arryn", "house martell", "house tyrell",
        "house bolton", "house frey", "house greyjoy",
        "king in the north", "iron throne", "red wedding",
        "lord commander", "first ranger", "night's watch", "nights watch",
        "tower of joy", "hand of the king", "vale of arryn",
        "red viper", "mad king", "war of five kings",
    ):
        if phrase in lowered:
            phrase_bonus += 0.04
    return min(1.0, coverage + phrase_bonus)


def cue_score(text: str, profile: dict[str, Any]) -> float:
    terms = word_terms(text)
    score = 0.0
    if profile["asks_conflict"]:
        score += 0.08 * len(terms & CONFLICT_TERMS)
    if profile.get("asks_conspiracy"):
        score += 0.08 * len(terms & {"conspired", "conspiracy", "plotted", "schemed",
                                     "orchestrated", "poisoned", "planned", "traitor"})
    if profile["asks_political"]:
        score += 0.08 * len(terms & {"rule", "throne", "lord",
                            "king", "queen", "allegiance", "sworn", "crown"})
    if profile["asks_explanation"]:
        score += 0.08 * \
            len(terms & {"because", "reason",
                "cause", "result", "led", "leading"})
    if profile.get("asks_family"):
        score += 0.08 * len(terms & {"parent", "father", "mother", "sibling", "brother",
                                     "sister", "married", "betrothed", "ancestor", "lineage",
                                     "grandson", "grandfather", "nephew", "aunt", "uncle"})
    if profile.get("asks_hierarchy"):
        score += 0.08 * len(terms & {"commander", "ranger", "steward", "builder",
                                     "rank", "order", "sworn", "lord", "master"})
    score += 0.03 * len(terms & EVIDENCE_CUE_TERMS)
    score += 0.03 * len(terms & ALLIANCE_TERMS)
    return min(score, 1.0)


def rerank_score(chunk: dict[str, Any], question: str, profile: dict[str, Any]) -> float:
    text = compact_text(f"{chunk.get('title', '')} {chunk.get('text', '')}")
    terms = set(profile["expanded_terms"])
    embedding_component = float(
        chunk.get("embedding_score", chunk.get("score", 0.0)))
    lexical_component = lexical_score(text, terms)
    cue_component = cue_score(text, profile)
    return (0.62 * embedding_component) + (0.25 * lexical_component) + (0.13 * cue_component)


def retrieve_candidate_chunks(
    client: OpenAI, question: str, store: dict[str, Any], candidate_k: int
) -> tuple[list[dict[str, Any]], list[float]]:
    query = expanded_query_text(question)
    query_embedding = embed_texts(client, [query], store["embedding_model"])[0]
    scored_chunks = []
    for chunk in store.get("chunks", []):
        embedding_score = cosine_similarity(
            query_embedding, chunk["embedding"])
        scored_chunks.append(
            {**chunk, "embedding_score": embedding_score, "score": embedding_score})
    scored_chunks.sort(
        key=lambda chunk: chunk["embedding_score"], reverse=True)
    return scored_chunks[:candidate_k], query_embedding


def dedupe_chunks(chunks: list[dict[str, Any]], max_chunks: int) -> list[dict[str, Any]]:
    deduped = []
    seen_keys: set[tuple[str, str] | str] = set()
    for chunk in chunks:
        key: tuple[str, str] | str = (
            str(chunk.get("document_id", "")),
            str(chunk.get("chunk_id", "")),
        )
        if not any(key):
            key = chunk.get("text_hash") or hashlib.sha1(
                compact_text(chunk.get("text", "")).encode("utf-8")).hexdigest()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(chunk)
        if len(deduped) >= max_chunks:
            break
    return deduped


def hybrid_rerank(question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    profile = classify_question(question)
    reranked = []
    for chunk in candidates:
        text = compact_text(
            f"{chunk.get('title', '')} {chunk.get('text', '')}")
        hybrid = rerank_score(chunk, question, profile)
        matched_terms = sorted(
            set(profile["expanded_terms"]) & word_terms(text))
        reranked.append(
            {
                **chunk,
                "score": hybrid,
                "rerank_score": hybrid,
                "matched_terms": matched_terms,
                "rerank_reason": "hybrid embedding + lexical + GOT cue score",
            }
        )
    reranked.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
    return dedupe_chunks(reranked, top_k)


def extract_json_object(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def llm_rerank(
    client: OpenAI,
    question: str,
    candidates: list[dict[str, Any]],
    top_k: int,
    model: str,
) -> list[dict[str, Any]]:
    items = []
    for index, chunk in enumerate(candidates, start=1):
        items.append(
            {
                "index": index,
                "document_id": chunk.get("document_id", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "title": chunk.get("title", ""),
                "snippet": chunk_snippet(chunk.get("text", ""), max_length=800),
                "embedding_score": round(float(chunk.get("embedding_score", 0.0)), 6),
                "hybrid_score": round(float(chunk.get("rerank_score", chunk.get("score", 0.0))), 6),
            }
        )

    response = client.responses.create(
        model=model,
        instructions=LLM_RERANK_INSTRUCTIONS,
        input=json.dumps({"question": question, "chunks": items},
                         ensure_ascii=False, indent=2),
    )
    parsed = extract_json_object(response.output_text)
    if not parsed or not isinstance(parsed.get("scores"), list):
        LOGGER.warning(
            "LLM rerank returned invalid JSON; falling back to hybrid rerank.")
        return dedupe_chunks(candidates, top_k)

    by_index = {idx: chunk for idx, chunk in enumerate(candidates, start=1)}
    scored = []
    for item in parsed["scores"]:
        try:
            index = int(item.get("index"))
            llm_score = float(item.get("score", 0))
        except (TypeError, ValueError):
            continue
        if index not in by_index:
            continue
        chunk = by_index[index]
        existing = float(chunk.get("rerank_score", chunk.get("score", 0.0)))
        blended = (0.65 * (llm_score / 5.0)) + (0.35 * existing)
        scored.append(
            {
                **chunk,
                "llm_rerank_score": llm_score,
                "score": blended,
                "rerank_score": blended,
                "rerank_reason": str(item.get("reason", "LLM relevance score"))[:240],
            }
        )
    scored.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
    if not scored:
        return dedupe_chunks(candidates, top_k)
    return dedupe_chunks(scored, top_k)


def retrieve_chunks(
    client: OpenAI,
    question: str,
    store: dict[str, Any],
    top_k: int,
    candidate_k: int,
    use_llm_rerank: bool = False,
    rerank_model: str = DEFAULT_RERANK_MODEL,
) -> tuple[list[dict[str, Any]], list[float]]:
    candidates, query_embedding = retrieve_candidate_chunks(
        client, question, store, max(candidate_k, top_k))
    hybrid = hybrid_rerank(question, candidates, max(candidate_k // 2, top_k))
    if use_llm_rerank:
        return llm_rerank(client, question, hybrid, top_k, rerank_model), query_embedding
    return dedupe_chunks(hybrid, top_k), query_embedding


def sentence_windows(text: str) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", compact_text(text))
        if sentence.strip()
    ]
    windows = list(sentences)
    for first, second in zip(sentences, sentences[1:]):
        if len(first) < 220:
            windows.append(f"{first} {second}")
    return windows


def snippet_score(snippet: str, terms: set[str]) -> int:
    snippet_terms = word_terms(snippet)
    score = 4 * len(terms & snippet_terms)
    score += len(EVIDENCE_CUE_TERMS & snippet_terms)
    score += 2 * len(CONFLICT_TERMS & snippet_terms)
    score += 2 * len(ALLIANCE_TERMS & snippet_terms)
    return score


def chunk_snippet(text: str, max_length: int = 420) -> str:
    compact = compact_text(text)
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3].rstrip() + "..."


def evidence_snippet(text: str, question: str, max_length: int = 320) -> str:
    terms = expanded_query_terms(question)
    best_snippet = max(sentence_windows(text) or [
                       text], key=lambda snippet: snippet_score(snippet, terms))
    if len(best_snippet) <= max_length:
        return best_snippet
    return best_snippet[: max_length - 3].rstrip() + "..."


def context_for_answer(chunks: list[dict[str, Any]]) -> str:
    sections = []
    for index, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[Chunk {index}]\n"
            f"document_id: {chunk['document_id']}\n"
            f"chunk_id: {chunk['chunk_id']}\n"
            f"title: {chunk['title']}\n"
            f"retrieval_score: {round(float(chunk.get('score', 0.0)), 6)}\n"
            f"matched_terms: {', '.join(chunk.get('matched_terms', []))}\n"
            f"text: {chunk['text']}"
        )
    return "\n\n".join(sections)


def synthesize_answer(
    client: OpenAI, question: str, chunks: list[dict[str, Any]], model: str
) -> str:
    profile = classify_question(question)
    response = client.responses.create(
        model=model,
        instructions=ANSWER_INSTRUCTIONS,
        input=(
            f"Question:\n{question}\n\n"
            f"Question profile:\n{json.dumps(profile, ensure_ascii=False, indent=2)}\n\n"
            f"Retrieved chunks:\n{context_for_answer(chunks)}"
        ),
    )
    return response.output_text.strip()


def result_payload(
    answer: str,
    question: str,
    chunks: list[dict[str, Any]],
    candidate_k: int,
    use_llm_rerank: bool,
    query_embedding: list[float] | None = None,
) -> dict[str, Any]:
    retrieved_chunks = [
        {
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "embedding_score": round(float(chunk.get("embedding_score", 0.0)), 6),
            "rerank_score": round(float(chunk.get("rerank_score", chunk.get("score", 0.0))), 6),
            "score": round(float(chunk.get("score", 0.0)), 6),
            "matched_terms": chunk.get("matched_terms", []),
            "rerank_reason": chunk.get("rerank_reason", ""),
            **({"llm_rerank_score": chunk.get("llm_rerank_score")} if "llm_rerank_score" in chunk else {}),
        }
        for chunk in chunks
    ]
    snippets = [
        {
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "snippet": evidence_snippet(chunk["text"], question),
            "matched_terms": chunk.get("matched_terms", []),
        }
        for chunk in chunks
    ]
    return {
        "answer": answer,
        "question_profile": classify_question(question),
        "retrieval_config": {
            "top_k": len(chunks),
            "candidate_k": candidate_k,
            "query_expansion_enabled": True,
            "hybrid_rerank_enabled": True,
            "llm_rerank_enabled": use_llm_rerank,
        },
        "retrieved_chunks": retrieved_chunks,
        "document_id": [chunk["document_id"] for chunk in chunks],
        "chunk_id": [chunk["chunk_id"] for chunk in chunks],
        "evidence_snippets": snippets,
        "query_embedding": query_embedding,
    }


def ask_question(
    client: OpenAI,
    question: str,
    store_file: Path,
    top_k: int,
    candidate_k: int,
    model: str,
    use_llm_rerank: bool = False,
    rerank_model: str = DEFAULT_RERANK_MODEL,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top-k must be greater than 0")
    if candidate_k < top_k:
        raise ValueError("candidate-k must be greater than or equal to top-k")
    if not store_file.exists():
        raise FileNotFoundError(
            f"Vector store not found: {store_file}. Run the index command first."
        )

    chunks, query_embedding = retrieve_chunks(
        client,
        question,
        read_store(store_file),
        top_k=top_k,
        candidate_k=candidate_k,
        use_llm_rerank=use_llm_rerank,
        rerank_model=rerank_model,
    )
    if not chunks:
        raise RuntimeError(f"Vector store contains no chunks: {store_file}")
    answer = synthesize_answer(client, question, chunks, model)
    return result_payload(answer, question, chunks, candidate_k, use_llm_rerank, query_embedding)


def add_common_store_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--store-file",
        type=Path,
        default=DEFAULT_STORE_FILE,
        help=f"Local vector store JSON file. Default: {DEFAULT_STORE_FILE}",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vector RAG over Game of Thrones chunks.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser(
        "index", help="Embed chunks into a local store.")
    index_parser.add_argument(
        "--chunks-file",
        type=Path,
        default=DEFAULT_CHUNKS_FILE,
        help=f"Chunk JSONL input file. Default: {DEFAULT_CHUNKS_FILE}",
    )
    index_parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"OpenAI embedding model. Default: {DEFAULT_EMBEDDING_MODEL}",
    )
    add_common_store_args(index_parser)

    ask_parser = subparsers.add_parser(
        "ask", help="Ask a question using retrieved chunks.")
    ask_parser.add_argument("question", help="User question.")
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to pass to the answer model. Default: {DEFAULT_TOP_K}",
    )
    ask_parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help=f"Candidates retrieved before reranking. Default: {DEFAULT_CANDIDATE_K}",
    )
    ask_parser.add_argument(
        "--answer-model",
        default=DEFAULT_ANSWER_MODEL,
        help=f"OpenAI answer model. Default: {DEFAULT_ANSWER_MODEL}",
    )
    ask_parser.add_argument(
        "--llm-rerank",
        action="store_true",
        help="Use an additional LLM reranking pass after hybrid reranking.",
    )
    ask_parser.add_argument(
        "--rerank-model",
        default=DEFAULT_RERANK_MODEL,
        help=f"OpenAI model for optional LLM reranking. Default: {DEFAULT_RERANK_MODEL}",
    )
    add_common_store_args(ask_parser)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s: %(message)s")
    args = parse_args()
    require_api_key()
    client = OpenAI()

    if args.command == "index":
        build_store(client, args.chunks_file,
                    args.store_file, args.embedding_model)
        return

    payload = ask_question(
        client,
        args.question,
        args.store_file,
        args.top_k,
        args.candidate_k,
        args.answer_model,
        args.llm_rerank,
        args.rerank_model,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

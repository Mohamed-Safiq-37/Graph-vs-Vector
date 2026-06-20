"""Evidence-pack GraphRAG CLI for the Game of Thrones knowledge graph.

Follows the same architecture as vector_vs_graph/src/graph_rag.py:

- The LLM extracts question intent only. It never writes Cypher.
- Retrieval is broad and deterministic: seed nodes, one-hop evidence,
  member-expansion (House → Character members → their relationships),
  two-hop conflict chains, and an allegiance/political sweep.
- Python ranks the evidence pack; the LLM synthesizes from that pack only.

Why multi-hop matters for GOT:
Questions like "Why was House Stark betrayed?" rarely map to one direct edge.
The useful evidence is usually:
  Stark members → KILLED_BY / BETRAYED edges
  House Stark → member characters → their allegiance or conflict paths
  Characters → HOLDS_TITLE / RULES paths that explain political context.

Credentials and database are loaded from .env (NEO4J_DB_NAME=gameofthrones).

Usage:
    python src/graph_rag.py "Who are the members of House Stark?"
    python src/graph_rag.py "Which characters were killed and by whom?"
    python src/graph_rag.py "Why did the Starks lose power?"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
from neo4j import GraphDatabase, RoutingControl
from openai import OpenAI

load_dotenv()


LOGGER = logging.getLogger(__name__)

DEFAULT_LIMIT = 50
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_CHUNKS_FILE = Path("data/chunks/chunks.jsonl")

SEED_LIMIT = 60
ONE_HOP_LIMIT = 200
MEMBER_EXPANSION_LIMIT = 150
TWO_HOP_LIMIT = 200
ALLEGIANCE_LIMIT = 150
FINAL_PATH_LIMIT = 100
FINAL_CHUNK_LIMIT = 25

CHARACTER_TYPES = ["Character"]
HOUSE_TYPES = ["House"]
PLACE_TYPES = ["Place"]
TITLE_TYPES = ["Title"]
EVENT_TYPES = ["Event"]

CONFLICT_RELS = ["KILLED", "BETRAYED", "CONSPIRED_WITH"]
FAMILY_RELS = ["PARENT_OF", "SIBLING_OF", "MARRIED", "BETROTHED_TO", "RAISED"]
POSITIVE_REL_HINTS = {
    "MARRIED", "BETROTHED_TO", "FRIENDS_WITH", "ALLEGIANT_TO", "MEMBER_OF",
    "HOLDS_TITLE", "RULES", "LOCATED_AT", "RAISED",
}
NEGATIVE_REL_HINTS = {"KILLED", "BETRAYED", "CONSPIRED_WITH"}
STRUCTURAL_REL_HINTS = {"PARENT_OF", "SIBLING_OF"}

TWO_HOP_FAMILY_LIMIT = 200

STOP_TERMS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do",
    "does", "for", "from", "has", "have", "how", "i", "in", "is", "it", "of",
    "or", "that", "the", "these", "this", "to", "was", "what", "which", "who",
    "why", "with", "were", "their",
}

DOMAIN_SYNONYMS: dict[str, list[str]] = {
    # ── existing characters ───────────────────────────────────────────────
    "ned": ["eddard stark", "lord stark", "stark"],
    "eddard": ["ned stark", "lord stark", "stark"],
    "jon": ["jon snow", "snow", "aegon targaryen"],
    "cersei": ["queen cersei", "lannister"],
    "tywin": ["lord tywin", "lannister"],
    "daenerys": ["dany", "khaleesi", "targaryen", "stormborn"],
    "dany": ["daenerys targaryen", "khaleesi", "targaryen"],
    "robb": ["robb stark", "king in the north", "stark"],
    "catelyn": ["lady stark", "tully", "cat"],
    "sansa": ["sansa stark", "stark"],
    "arya": ["arya stark", "stark"],
    "bran": ["brandon stark", "stark"],
    "jaime": ["kingslayer", "lannister"],
    "jamie": ["kingslayer", "lannister"],
    "tyrion": ["imp", "lannister"],
    "joffrey": ["king joffrey", "baratheon", "lannister"],
    # ── new characters from passages 09-13 ───────────────────────────────
    "rickard": ["rickard stark", "stark"],
    "lyanna": ["lyanna stark", "stark"],
    "benjen": ["benjen stark", "first ranger", "stark"],
    "hoster": ["hoster tully", "tully", "riverrun"],
    "lysa": ["lysa tully", "lysa arryn", "tully", "arryn"],
    "edmure": ["edmure tully", "tully", "riverrun"],
    "rhaella": ["rhaella targaryen", "targaryen"],
    "rhaegar": ["rhaegar targaryen", "prince of dragonstone", "targaryen"],
    "viserys": ["viserys targaryen", "targaryen"],
    "elia": ["elia martell", "princess of dragonstone", "martell"],
    "oberyn": ["red viper", "oberyn martell", "martell"],
    "margaery": ["margaery tyrell", "tyrell"],
    "tommen": ["tommen baratheon", "baratheon"],
    "renly": ["renly baratheon", "baratheon"],
    "mormont": ["jeor mormont", "old bear", "lord commander"],
    "jeor": ["jeor mormont", "lord commander", "old bear"],
    "alliser": ["alliser thorne", "master at arms", "thorne"],
    "thorne": ["alliser thorne", "master at arms"],
    "janos": ["janos slynt", "slynt", "city watch"],
    "slynt": ["janos slynt", "city watch"],
    "littlefinger": ["petyr baelish", "lord baelish"],
    "petyr": ["petyr baelish", "littlefinger", "lord baelish"],
    "baelish": ["petyr baelish", "littlefinger"],
    "walder": ["walder frey", "frey", "twins"],
    "roose": ["roose bolton", "bolton"],
    # ── house / place synonyms ────────────────────────────────────────────
    "lannister": ["house lannister", "casterly rock", "westerlands"],
    "stark": ["house stark", "winterfell", "north"],
    "targaryen": ["house targaryen", "dragonstone"],
    "baratheon": ["house baratheon", "storm's end", "dragonstone"],
    "tully": ["house tully", "riverrun", "riverlands"],
    "arryn": ["house arryn", "eyrie", "vale", "vale of arryn"],
    "martell": ["house martell", "dorne", "sunspear"],
    "tyrell": ["house tyrell", "highgarden", "reach"],
    "frey": ["house frey", "twins", "crossing"],
    "bolton": ["house bolton", "dreadfort", "north"],
    "greyjoy": ["house greyjoy", "pyke", "iron islands"],
    "winterfell": ["house stark", "stark", "north"],
    "eyrie": ["house arryn", "arryn", "vale"],
    "dragonstone": ["house targaryen", "targaryen"],
    "riverrun": ["house tully", "tully", "riverlands"],
    # ── relationship / concept synonyms ──────────────────────────────────
    "killed": ["murder", "death", "slain", "executed", "died"],
    "betrayed": ["traitor", "betrayal", "turncloak", "treachery"],
    "married": ["wife", "husband", "wedding", "spouse", "wed"],
    "betrothed": ["betrothal", "promised", "engaged", "betroth"],
    "conspired": ["conspiracy", "plotted", "planned", "schemed", "orchestrated"],
    "allegiance": ["loyal", "sworn", "banner", "vassal"],
    "member": ["member of", "belonging to"],
    "rules": ["lord of", "controls", "governs"],
    "grandfather": ["parent of", "father of", "ancestor"],
    "grandmother": ["parent of", "mother of", "ancestor"],
    "uncle": ["sibling of", "brother of", "family"],
    "aunt": ["sibling of", "sister of", "family"],
    "ward": ["raised", "fostered", "wardship"],
    "fostered": ["raised", "ward"],
    "hierarchy": ["rank", "command", "order", "structure"],
    "commander": ["lord commander", "mormont", "jon snow"],
    "ranger": ["first ranger", "benjen stark", "rangers"],
    "steward": ["jon snow", "samwell tarly", "stewards"],
    "night's watch": ["nights watch", "the watch", "castle black", "wall"],
}

DEFAULT_INTENT: dict[str, Any] = {
    "character_terms": [],
    "house_terms": [],
    "place_terms": [],
    "conflict_terms": [],
    "alliance_terms": [],
    "focus_entities": [],
    "question_type": "relationship",
}

INTENT_INSTRUCTIONS = """Extract retrieval intent for a Game of Thrones question.

Return JSON only with this exact shape:
{
  "character_terms": [],
  "house_terms": [],
  "place_terms": [],
  "conflict_terms": [],
  "alliance_terms": [],
  "focus_entities": [],
  "question_type": "relationship | conflict | conspiracy | allegiance | family | hierarchy | explanation | comparison"
}

Rules:
- Include name variations so retrieval can match aliases:
    "Ned" -> ["ned stark", "eddard stark", "lord stark"]
    "Jon" -> ["jon snow", "snow", "aegon targaryen"]
    "Dany" -> ["daenerys", "targaryen", "khaleesi", "stormborn"]
    "Littlefinger" -> ["petyr baelish", "lord baelish"]
    "Benjen" -> ["benjen stark", "first ranger"]
    "Lysa" -> ["lysa tully", "lysa arryn"]
    "Rickard" -> ["rickard stark"]
    "Mormont" -> ["jeor mormont", "lord commander", "old bear"]
- For house names include the full form: "Stark" -> ["stark", "house stark"]
- conflict_terms: kill, betray, murder, war, battle, death, revenge, traitor, conspired, conspiracy, plotted, schemed, orchestrated
- alliance_terms: allegiance, member, married, betrothed, betrothal, sworn, loyal, banner, friend, raised, ward, fostered
- place_terms: places and regions mentioned in the question
- focus_entities: titles, events, ranks, or any other key entities (e.g. "lord commander", "first ranger", "hand of the king")
- question_type:
    "explanation"  for why/how questions
    "conflict"     for who killed/betrayed/fought
    "conspiracy"   for who planned/conspired/schemed together (Red Wedding, Jon Arryn's death, etc.)
    "allegiance"   for loyalty/membership/sworn service
    "family"       for parent/sibling/married/betrothed/ancestor/grandparent/uncle/aunt/cousin
    "hierarchy"    for rank/command structure/who served under whom/organizational order (Night's Watch, Kingsguard)
    "comparison"   for compare/vs/difference between two entities
    "relationship" as general fallback
"""

ANSWER_INSTRUCTIONS = """Answer the user's Game of Thrones question using only the supplied evidence pack.

You have NO prior knowledge of this domain. Answer strictly and only from the retrieved context provided. If the context does not contain enough information, say "I cannot answer from the provided context."

Do not use outside GOT lore. Use only evidence in the retrieved paths and chunks.

Important reasoning rules:
- Treat one-hop, member-expansion, two-hop conflict, and two-hop family paths as valid evidence.
- If the question asks "why" or "how", explain the chain using the retrieved paths step by step.
- If a direct edge is missing between two entities, say so and use related paths instead.
- For conflict questions: highlight KILLED and BETRAYED paths and their evidence summaries.
- For conspiracy questions: highlight CONSPIRED_WITH paths and trace who planned what with whom.
- For family/ancestry questions: highlight PARENT_OF, SIBLING_OF, MARRIED, BETROTHED_TO, RAISED paths;
  chain them to answer grandparent, uncle/aunt, or marriage-chain questions.
- For hierarchy/rank questions: highlight MEMBER_OF, HOLDS_TITLE paths; order them by rank (Lord Commander > First Ranger > Steward/Ranger/Builder).
- For allegiance questions: highlight ALLEGIANT_TO, MEMBER_OF, RULES paths.
- For comparisons: compare evidence for each entity side by side.
- Always show relationship paths in plain English: source -> RELATIONSHIP -> target.

Keep the answer concise and evidence-grounded.
"""

NODE_TEXT = """
toLower(
  coalesce(node.id, '') + ' ' +
  coalesce(node.label, '') + ' ' +
  coalesce(node.category, '') + ' ' +
  coalesce(node.description, '') + ' ' +
  coalesce(node.search_text, '') + ' ' +
  reduce(alias_text = '', alias IN coalesce(node.aliases, []) | alias_text + ' ' + alias) + ' ' +
  reduce(type_text = '', node_type IN coalesce(node.types, []) | type_text + ' ' + node_type)
)
"""

SEED_QUERY = f"""
MATCH (node:GraphNode)
WITH node, {NODE_TEXT} AS node_text
WITH node, node_text,
     [term IN $terms WHERE node_text CONTAINS term] AS term_matches,
     any(t IN coalesce(node.types, []) WHERE t IN $character_types) AS is_character,
     any(t IN coalesce(node.types, []) WHERE t IN $house_types) AS is_house
WHERE size(term_matches) > 0
RETURN node.id AS id,
       node.label AS label,
       node.types AS types,
       node.aliases AS aliases,
       node.category AS category,
       node.description AS description,
       node.search_text AS search_text,
       is_character AS is_character,
       is_house AS is_house,
       size(term_matches) AS lexical_score
ORDER BY lexical_score DESC, is_character DESC, is_house DESC,
         size(coalesce(node.label, '')), node.label
LIMIT $limit
"""

ONE_HOP_QUERY = """
UNWIND range(0, size($seed_ids) - 1) AS seed_rank
WITH $seed_ids[seed_rank] AS seed_id, seed_rank
MATCH (seed:GraphNode {id: seed_id})-[rel]-(neighbor:GraphNode)
RETURN 'one_hop' AS retrieval_pattern,
       seed_rank AS seed_rank,
       seed.id AS seed_id, seed.label AS seed_label, seed.types AS seed_types, seed.category AS seed_category,
       startNode(rel).id AS source_id, startNode(rel).label AS source_label,
       startNode(rel).types AS source_types, startNode(rel).category AS source_category,
       type(rel) AS relationship_type,
       endNode(rel).id AS target_id, endNode(rel).label AS target_label,
       endNode(rel).types AS target_types, endNode(rel).category AS target_category,
       NULL AS mid_id, NULL AS mid_label, NULL AS mid_types, NULL AS mid_category,
       NULL AS second_relationship_type, NULL AS far_id, NULL AS far_label,
       NULL AS far_types, NULL AS far_category,
       rel.document_id AS document_id, rel.chunk_id AS chunk_id,
       rel.evidence_summary AS evidence_summary,
       NULL AS second_document_id, NULL AS second_chunk_id, NULL AS second_evidence_summary,
       rel.confidence AS confidence, rel.certainty AS certainty, rel.polarity AS polarity,
       rel.severity AS severity, rel.scope AS scope
ORDER BY seed_rank, seed.label, relationship_type, neighbor.label
LIMIT $limit
"""

# Expand House seed nodes to their Character members, then retrieve each member's relationships.
MEMBER_EXPANSION_QUERY = """
UNWIND range(0, size($seed_ids) - 1) AS seed_rank
WITH $seed_ids[seed_rank] AS seed_id, seed_rank
MATCH (seed:GraphNode {id: seed_id})
WHERE any(t IN coalesce(seed.types, []) WHERE t IN $house_types)
MATCH (member:GraphNode)-[member_rel]->(seed)
WHERE type(member_rel) IN ['MEMBER_OF', 'ALLEGIANT_TO']
  AND any(t IN coalesce(member.types, []) WHERE t IN $character_types)
MATCH (member)-[rel]-(neighbor:GraphNode)
WHERE NOT type(rel) IN ['MEMBER_OF', 'ALLEGIANT_TO']
RETURN 'member_expansion' AS retrieval_pattern,
       seed_rank AS seed_rank,
       seed.id AS seed_id, seed.label AS seed_label, seed.types AS seed_types, seed.category AS seed_category,
       member.id AS source_id, member.label AS source_label,
       member.types AS source_types, member.category AS source_category,
       type(rel) AS relationship_type,
       CASE WHEN startNode(rel).id = member.id THEN endNode(rel).id ELSE startNode(rel).id END AS target_id,
       CASE WHEN startNode(rel).id = member.id THEN endNode(rel).label ELSE startNode(rel).label END AS target_label,
       CASE WHEN startNode(rel).id = member.id THEN endNode(rel).types ELSE startNode(rel).types END AS target_types,
       CASE WHEN startNode(rel).id = member.id THEN endNode(rel).category ELSE startNode(rel).category END AS target_category,
       member.id AS mid_id, member.label AS mid_label, member.types AS mid_types, member.category AS mid_category,
       type(member_rel) AS second_relationship_type,
       seed.id AS far_id, seed.label AS far_label, seed.types AS far_types, seed.category AS far_category,
       rel.document_id AS document_id, rel.chunk_id AS chunk_id,
       rel.evidence_summary AS evidence_summary,
       member_rel.document_id AS second_document_id, member_rel.chunk_id AS second_chunk_id,
       member_rel.evidence_summary AS second_evidence_summary,
       rel.confidence AS confidence, rel.certainty AS certainty, rel.polarity AS polarity,
       rel.severity AS severity, rel.scope AS scope
ORDER BY seed_rank, seed.label, member.label, relationship_type, target_label
LIMIT $limit
"""

# Two-hop paths that pass through a conflict (KILLED / BETRAYED) edge.
TWO_HOP_CONFLICT_QUERY = """
UNWIND range(0, size($seed_ids) - 1) AS seed_rank
WITH $seed_ids[seed_rank] AS seed_id, seed_rank
MATCH (seed:GraphNode {id: seed_id})-[rel1]-(mid:GraphNode)-[rel2]-(far:GraphNode)
WHERE seed.id <> far.id
  AND (type(rel1) IN $conflict_rels OR type(rel2) IN $conflict_rels)
RETURN 'two_hop_conflict' AS retrieval_pattern,
       seed_rank AS seed_rank,
       seed.id AS seed_id, seed.label AS seed_label, seed.types AS seed_types, seed.category AS seed_category,
       seed.id AS source_id, seed.label AS source_label, seed.types AS source_types, seed.category AS source_category,
       type(rel1) AS relationship_type,
       mid.id AS target_id, mid.label AS target_label, mid.types AS target_types, mid.category AS target_category,
       mid.id AS mid_id, mid.label AS mid_label, mid.types AS mid_types, mid.category AS mid_category,
       type(rel2) AS second_relationship_type,
       far.id AS far_id, far.label AS far_label, far.types AS far_types, far.category AS far_category,
       startNode(rel1).label AS hop1_source_label, endNode(rel1).label AS hop1_target_label,
       startNode(rel2).label AS hop2_source_label, endNode(rel2).label AS hop2_target_label,
       rel1.document_id AS document_id, rel1.chunk_id AS chunk_id,
       rel1.evidence_summary AS evidence_summary,
       rel2.document_id AS second_document_id, rel2.chunk_id AS second_chunk_id,
       rel2.evidence_summary AS second_evidence_summary,
       rel1.confidence AS confidence, rel1.certainty AS certainty, rel1.polarity AS polarity,
       rel1.severity AS severity, rel1.scope AS scope
ORDER BY seed_rank, seed.label, relationship_type, mid.label, second_relationship_type, far.label
LIMIT $limit
"""

# Two-hop paths through family / marriage edges (PARENT_OF, SIBLING_OF, MARRIED,
# BETROTHED_TO, RAISED). Needed for grandparent queries, marriage-chain questions,
# and sibling/cousin connections that span two hops.
TWO_HOP_FAMILY_QUERY = """
UNWIND range(0, size($seed_ids) - 1) AS seed_rank
WITH $seed_ids[seed_rank] AS seed_id, seed_rank
MATCH (seed:GraphNode {id: seed_id})-[rel1]-(mid:GraphNode)-[rel2]-(far:GraphNode)
WHERE seed.id <> far.id
  AND (type(rel1) IN $family_rels OR type(rel2) IN $family_rels)
RETURN 'two_hop_family' AS retrieval_pattern,
       seed_rank AS seed_rank,
       seed.id AS seed_id, seed.label AS seed_label, seed.types AS seed_types, seed.category AS seed_category,
       seed.id AS source_id, seed.label AS source_label, seed.types AS source_types, seed.category AS source_category,
       type(rel1) AS relationship_type,
       mid.id AS target_id, mid.label AS target_label, mid.types AS target_types, mid.category AS target_category,
       mid.id AS mid_id, mid.label AS mid_label, mid.types AS mid_types, mid.category AS mid_category,
       type(rel2) AS second_relationship_type,
       far.id AS far_id, far.label AS far_label, far.types AS far_types, far.category AS far_category,
       startNode(rel1).label AS hop1_source_label, endNode(rel1).label AS hop1_target_label,
       startNode(rel2).label AS hop2_source_label, endNode(rel2).label AS hop2_target_label,
       rel1.document_id AS document_id, rel1.chunk_id AS chunk_id,
       rel1.evidence_summary AS evidence_summary,
       rel2.document_id AS second_document_id, rel2.chunk_id AS second_chunk_id,
       rel2.evidence_summary AS second_evidence_summary,
       rel1.confidence AS confidence, rel1.certainty AS certainty, rel1.polarity AS polarity,
       rel1.severity AS severity, rel1.scope AS scope
ORDER BY seed_rank, seed.label, relationship_type, mid.label, second_relationship_type, far.label
LIMIT $limit
"""

# Sweep of all allegiance / membership / political / marriage relationships for houses
# or characters mentioned in the question — ensures political and marriage structure is
# captured even if the seed lookup didn't directly surface every relevant edge.
ALLEGIANCE_QUERY = """
MATCH (source:GraphNode)-[rel]->(target:GraphNode)
WITH source, rel, target,
     toLower(
       coalesce(source.id, '') + ' ' + coalesce(source.label, '') + ' ' +
       coalesce(source.search_text, '') + ' ' +
       reduce(a = '', alias IN coalesce(source.aliases, []) | a + ' ' + alias)
     ) AS source_text,
     toLower(
       coalesce(target.id, '') + ' ' + coalesce(target.label, '') + ' ' +
       coalesce(target.search_text, '') + ' ' +
       reduce(a = '', alias IN coalesce(target.aliases, []) | a + ' ' + alias)
     ) AS target_text
WHERE type(rel) IN ['ALLEGIANT_TO', 'MEMBER_OF', 'RULES', 'HOLDS_TITLE', 'MARRIED', 'BETROTHED_TO']
  AND any(term IN $house_terms WHERE source_text CONTAINS term OR target_text CONTAINS term)
RETURN 'allegiance_sweep' AS retrieval_pattern,
       999 AS seed_rank,
       target.id AS seed_id, target.label AS seed_label, target.types AS seed_types, target.category AS seed_category,
       source.id AS source_id, source.label AS source_label, source.types AS source_types, source.category AS source_category,
       type(rel) AS relationship_type,
       target.id AS target_id, target.label AS target_label, target.types AS target_types, target.category AS target_category,
       NULL AS mid_id, NULL AS mid_label, NULL AS mid_types, NULL AS mid_category,
       NULL AS second_relationship_type, NULL AS far_id, NULL AS far_label, NULL AS far_types, NULL AS far_category,
       rel.document_id AS document_id, rel.chunk_id AS chunk_id,
       rel.evidence_summary AS evidence_summary,
       NULL AS second_document_id, NULL AS second_chunk_id, NULL AS second_evidence_summary,
       rel.confidence AS confidence, rel.certainty AS certainty, rel.polarity AS polarity,
       rel.severity AS severity, rel.scope AS scope
ORDER BY target.label, relationship_type, source.label
LIMIT $limit
"""


@dataclass
class Intent:
    character_terms: list[str] = field(default_factory=list)
    house_terms: list[str] = field(default_factory=list)
    place_terms: list[str] = field(default_factory=list)
    conflict_terms: list[str] = field(default_factory=list)
    alliance_terms: list[str] = field(default_factory=list)
    focus_entities: list[str] = field(default_factory=list)
    question_type: str = "relationship"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Intent":
        merged = {**DEFAULT_INTENT, **(data or {})}
        return cls(
            character_terms=expand_terms(clean_terms(merged.get("character_terms") or [])),
            house_terms=expand_terms(clean_terms(merged.get("house_terms") or [])),
            place_terms=expand_terms(clean_terms(merged.get("place_terms") or [])),
            conflict_terms=expand_terms(clean_terms(merged.get("conflict_terms") or [])),
            alliance_terms=expand_terms(clean_terms(merged.get("alliance_terms") or [])),
            focus_entities=expand_terms(clean_terms(merged.get("focus_entities") or [])),
            question_type=str(merged.get("question_type") or "relationship"),
        )

    def all_terms(self, question: str) -> list[str]:
        return unique_preserve_order(
            term.lower()
            for term in (
                question_terms(question)
                + self.character_terms
                + self.house_terms
                + self.place_terms
                + self.conflict_terms
                + self.alliance_terms
                + self.focus_entities
            )
            if term
        )

    def effective_house_terms(self, question: str) -> list[str]:
        terms = self.house_terms + self.character_terms + self.focus_entities + question_terms(question)
        return unique_preserve_order(t.lower() for t in terms if t)


def require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for GraphRAG.")


def neo4j_config() -> dict[str, str]:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    database = os.getenv("NEO4J_DB_NAME", "neo4j")
    if not password:
        raise RuntimeError("NEO4J_PASSWORD is required in .env")
    return {"uri": uri, "username": username, "password": password, "database": database}


def open_driver(cfg: dict[str, str]):
    return GraphDatabase.driver(cfg["uri"], auth=(cfg["username"], cfg["password"]))


def query_rows(driver: Any, database: str, query: str, **params: Any) -> list[dict[str, Any]]:
    records, _, _ = driver.execute_query(
        query, routing_=RoutingControl.READ, database_=database, **params
    )
    return [dict(record) for record in records]


def clean_terms(values: Iterable[Any]) -> list[str]:
    output: list[str] = []
    for value in values:
        text = str(value).strip().lower()
        if text and text not in output:
            output.append(text)
    return output


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        value = str(value).strip().lower()
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


def expand_terms(terms: Iterable[str]) -> list[str]:
    expanded: list[str] = []
    for term in terms:
        t = str(term).strip().lower()
        if not t:
            continue
        expanded.append(t)
        expanded.extend(DOMAIN_SYNONYMS.get(t, []))
        for token in re.findall(r"[a-z0-9][a-z0-9\-]*", t):
            expanded.extend(DOMAIN_SYNONYMS.get(token, []))
    return unique_preserve_order(expanded)


def question_terms(question: str) -> list[str]:
    raw_terms = [
        term for term in re.findall(r"[a-z0-9][a-z0-9\-]*", question.lower())
        if len(term) > 1 and term not in STOP_TERMS
    ]
    phrase_terms: list[str] = []
    q = question.lower()
    for phrase in [
        "house stark", "house lannister", "house targaryen", "house baratheon",
        "house tully", "house arryn", "house martell", "house tyrell",
        "house greyjoy", "house bolton", "house frey",
        "king in the north", "iron throne", "red wedding",
        "night's watch", "nights watch", "lord commander", "first ranger",
        "hand of the king", "tower of joy", "vale of arryn",
        "red viper", "mad king", "war of five kings",
        "petyr baelish", "jeor mormont", "alliser thorne",
        "rickard stark", "lyanna stark", "rhaella targaryen",
        "elia martell", "oberyn martell", "margaery tyrell",
    ]:
        if phrase in q:
            phrase_terms.append(phrase)
    return expand_terms(phrase_terms + raw_terms) or [question.lower().strip()]


def parse_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def extract_intent(client: OpenAI, question: str, model: str) -> Intent:
    try:
        response = client.responses.create(
            model=model, instructions=INTENT_INSTRUCTIONS, input=question, temperature=0
        )
        return Intent.from_dict(parse_json_object(response.output_text))
    except TypeError:
        response = client.responses.create(
            model=model, instructions=INTENT_INSTRUCTIONS, input=question
        )
        return Intent.from_dict(parse_json_object(response.output_text))
    except Exception as error:
        LOGGER.warning("Intent extraction failed; using fallback intent: %s", error)
        return Intent.from_dict(DEFAULT_INTENT)


def dedupe_by_key(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        value = str(row.get(key, ""))
        if value and value not in seen:
            seen.add(value)
            out.append(row)
    return out


def path_identity(row: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(row.get("retrieval_pattern", "")),
        str(row.get("source_id", "")),
        str(row.get("relationship_type", "")),
        str(row.get("target_id", "")),
        str(row.get("second_relationship_type", "")),
        str(row.get("far_id", "")),
        str(row.get("document_id", "")),
        str(row.get("chunk_id", "")),
        str(row.get("second_document_id", "")),
        str(row.get("second_chunk_id", "")),
    )


def dedupe_paths(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, ...]] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        ident = path_identity(row)
        if ident not in seen:
            seen.add(ident)
            out.append(row)
    return out


def retrieve_seed_entities(
    driver: Any, database: str, question: str, intent: Intent, limit: int = SEED_LIMIT
) -> list[dict[str, Any]]:
    rows = query_rows(
        driver,
        database,
        SEED_QUERY,
        terms=intent.all_terms(question),
        character_types=CHARACTER_TYPES,
        house_types=HOUSE_TYPES,
        limit=limit,
    )
    return dedupe_by_key(rows, "id")


def retrieve_evidence_paths(
    driver: Any,
    database: str,
    seeds: list[dict[str, Any]],
    intent: Intent,
    question: str = "",
) -> list[dict[str, Any]]:
    seed_ids = [str(seed.get("id")) for seed in seeds if seed.get("id")]
    rows: list[dict[str, Any]] = []

    if seed_ids:
        rows.extend(
            query_rows(driver, database, ONE_HOP_QUERY, seed_ids=seed_ids, limit=ONE_HOP_LIMIT)
        )
        rows.extend(
            query_rows(
                driver, database, MEMBER_EXPANSION_QUERY,
                seed_ids=seed_ids,
                house_types=HOUSE_TYPES,
                character_types=CHARACTER_TYPES,
                limit=MEMBER_EXPANSION_LIMIT,
            )
        )
        if intent.question_type in {"conflict", "conspiracy", "explanation"} or intent.conflict_terms:
            rows.extend(
                query_rows(
                    driver, database, TWO_HOP_CONFLICT_QUERY,
                    seed_ids=seed_ids,
                    conflict_rels=CONFLICT_RELS,
                    limit=TWO_HOP_LIMIT,
                )
            )
        if intent.question_type in {"family", "hierarchy", "relationship", "comparison"} or intent.alliance_terms:
            rows.extend(
                query_rows(
                    driver, database, TWO_HOP_FAMILY_QUERY,
                    seed_ids=seed_ids,
                    family_rels=FAMILY_RELS,
                    limit=TWO_HOP_FAMILY_LIMIT,
                )
            )

    house_terms = intent.effective_house_terms(question)
    if house_terms:
        rows.extend(
            query_rows(
                driver, database, ALLEGIANCE_QUERY,
                house_terms=house_terms,
                limit=ALLEGIANCE_LIMIT,
            )
        )

    return dedupe_paths(rows)


def row_text(row: dict[str, Any]) -> str:
    fields = [
        "retrieval_pattern", "seed_label", "seed_types", "seed_category",
        "source_label", "source_types", "source_category", "relationship_type",
        "target_label", "target_types", "target_category", "mid_label", "mid_types",
        "second_relationship_type", "far_label", "far_types", "far_category",
        "evidence_summary", "second_evidence_summary", "polarity", "severity", "scope",
    ]
    return " ".join(str(row.get(f, "")) for f in fields).lower()


def relationship_bucket(rel_type: str) -> str:
    rel = str(rel_type).upper()
    if rel in POSITIVE_REL_HINTS:
        return "positive"
    if rel in NEGATIVE_REL_HINTS:
        return "negative"
    if rel in STRUCTURAL_REL_HINTS:
        return "structural"
    return "context"


def has_any(text: str, terms: Iterable[str]) -> bool:
    return any(term and term in text for term in terms)


def score_path(row: dict[str, Any], intent: Intent, question: str) -> int:
    text = row_text(row)
    pattern = str(row.get("retrieval_pattern", ""))
    bucket1 = relationship_bucket(str(row.get("relationship_type", "")))
    bucket2 = relationship_bucket(str(row.get("second_relationship_type", "")))
    score = 0

    if bucket1 == "positive":
        score += 5
    if bucket1 == "negative":
        score += 7
    if bucket2 == "positive":
        score += 3
    if bucket2 == "negative":
        score += 5
    if bucket1 == "structural":
        score += 3
    if bucket1 == "context":
        score += 1

    if pattern == "member_expansion":
        score += 5
    elif pattern == "two_hop_conflict":
        score += 6
    elif pattern == "two_hop_family":
        score += 6
    elif pattern == "allegiance_sweep":
        score += 4

    if has_any(text, intent.character_terms):
        score += 4
    if has_any(text, intent.house_terms):
        score += 4
    if has_any(text, intent.place_terms):
        score += 3
    if has_any(text, intent.conflict_terms):
        score += 7 if (bucket1 == "negative" or bucket2 == "negative") else 3
    if has_any(text, intent.alliance_terms):
        score += 5 if (bucket1 == "positive" or bucket2 == "positive") else 2
    if has_any(text, intent.focus_entities):
        score += 6
    if has_any(text, question_terms(question)):
        score += 3

    q = question.lower()
    if any(w in q for w in ["why", "reason", "how", "explain", "connect", "trace", "chain"]):
        if pattern in {"two_hop_conflict", "two_hop_family", "member_expansion", "one_hop"}:
            score += 4
        if bucket1 == "negative" or bucket2 == "negative":
            score += 4

    qt = intent.question_type
    if qt == "hierarchy":
        rel1 = str(row.get("relationship_type", "")).upper()
        rel2 = str(row.get("second_relationship_type", "")).upper()
        if rel1 in {"MEMBER_OF", "HOLDS_TITLE"} or rel2 in {"MEMBER_OF", "HOLDS_TITLE"}:
            score += 6
    if qt == "conspiracy":
        rel1 = str(row.get("relationship_type", "")).upper()
        rel2 = str(row.get("second_relationship_type", "")).upper()
        if rel1 == "CONSPIRED_WITH" or rel2 == "CONSPIRED_WITH":
            score += 6
    if qt == "family":
        rel1 = str(row.get("relationship_type", "")).upper()
        if rel1 in {"PARENT_OF", "SIBLING_OF", "MARRIED", "BETROTHED_TO", "RAISED"}:
            score += 4
        if pattern == "two_hop_family":
            score += 3

    severity = str(row.get("severity", "")).lower()
    if severity == "serious":
        score += 4
    elif severity == "moderate":
        score += 2

    if row.get("document_id") and row.get("chunk_id"):
        score += 2
    if row.get("second_document_id") and row.get("second_chunk_id"):
        score += 1
    if row.get("evidence_summary"):
        score += 2
    if row.get("second_evidence_summary"):
        score += 1

    return score


def path_string(row: dict[str, Any]) -> str:
    # Two-hop rows (conflict / family) carry the TRUE start/end of each edge so
    # the rendered path matches the real direction. Without this, a seed-anchored
    # render would invert KILLED/BETRAYED (e.g. "Eddard -KILLED-> Joffrey" when the
    # real edge is Joffrey -KILLED-> Eddard), which corrupts the evidence pack.
    if row.get("second_relationship_type") and row.get("hop1_source_label") is not None:
        hop1 = f"{row.get('hop1_source_label')} -> {row.get('relationship_type')} -> {row.get('hop1_target_label')}"
        hop2 = f"{row.get('hop2_source_label')} -> {row.get('second_relationship_type')} -> {row.get('hop2_target_label')}"
        return f"{hop1} ; {hop2}"
    first = f"{row.get('source_label')} -> {row.get('relationship_type')} -> {row.get('target_label')}"
    if row.get("second_relationship_type") and row.get("far_label"):
        return first + f" -> {row.get('second_relationship_type')} -> {row.get('far_label')}"
    return first


def graph_path(row: dict[str, Any], score: int) -> dict[str, Any]:
    return {
        "retrieval_pattern": row.get("retrieval_pattern", ""),
        "seed": {
            "id": row.get("seed_id", ""),
            "label": row.get("seed_label", ""),
            "types": row.get("seed_types", []),
            "category": row.get("seed_category"),
        },
        "path": path_string(row),
        "source": {
            "id": row.get("source_id", ""),
            "label": row.get("source_label", ""),
            "types": row.get("source_types", []),
            "category": row.get("source_category"),
        },
        "relationship": row.get("relationship_type", ""),
        "relationship_bucket": relationship_bucket(str(row.get("relationship_type", ""))),
        "target": {
            "id": row.get("target_id", ""),
            "label": row.get("target_label", ""),
            "types": row.get("target_types", []),
            "category": row.get("target_category"),
        },
        "intermediate": {
            "id": row.get("mid_id", ""),
            "label": row.get("mid_label", ""),
            "types": row.get("mid_types", []),
            "category": row.get("mid_category"),
        },
        "second_relationship": row.get("second_relationship_type", ""),
        "far": {
            "id": row.get("far_id", ""),
            "label": row.get("far_label", ""),
            "types": row.get("far_types", []),
            "category": row.get("far_category"),
        },
        "document_id": row.get("document_id", ""),
        "chunk_id": row.get("chunk_id", ""),
        "evidence_summary": row.get("evidence_summary", ""),
        "second_document_id": row.get("second_document_id", ""),
        "second_chunk_id": row.get("second_chunk_id", ""),
        "second_evidence_summary": row.get("second_evidence_summary", ""),
        "confidence": row.get("confidence", ""),
        "certainty": row.get("certainty", ""),
        "polarity": row.get("polarity", ""),
        "severity": row.get("severity", ""),
        "scope": row.get("scope", ""),
        "score": score,
    }


def rank_and_group_paths(
    rows: list[dict[str, Any]], intent: Intent, question: str, limit: int = FINAL_PATH_LIMIT
) -> list[dict[str, Any]]:
    scored = [(score_path(row, intent, question), row) for row in rows]
    scored.sort(key=lambda item: item[0], reverse=True)
    per_seed_count: dict[str, int] = defaultdict(int)
    per_pattern_count: dict[str, int] = defaultdict(int)
    selected: list[dict[str, Any]] = []
    for score, row in scored:
        seed_label = str(row.get("seed_label") or row.get("source_label") or "unknown")
        pattern = str(row.get("retrieval_pattern") or "unknown")
        if per_seed_count[seed_label] >= 15:
            continue
        if per_pattern_count[pattern] >= 40:
            continue
        selected.append(graph_path(row, score))
        per_seed_count[seed_label] += 1
        per_pattern_count[pattern] += 1
        if len(selected) >= limit:
            break
    return selected


def read_chunks(chunks_file: Path = DEFAULT_CHUNKS_FILE) -> dict[tuple[str, str], dict[str, Any]]:
    chunks: dict[tuple[str, str], dict[str, Any]] = {}
    if not chunks_file.exists():
        LOGGER.warning("Chunks file not found: %s", chunks_file)
        return chunks
    with chunks_file.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            chunk = json.loads(line)
            key = (str(chunk.get("document_id", "")), str(chunk.get("chunk_id", "")))
            chunks[key] = chunk
    return chunks


def chunk_snippet(text: str, max_length: int = 420) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= max_length else compact[: max_length - 3].rstrip() + "..."


def chunks_for_paths(
    paths: list[dict[str, Any]],
    chunks_file: Path = DEFAULT_CHUNKS_FILE,
    limit: int = FINAL_CHUNK_LIMIT,
) -> list[dict[str, Any]]:
    chunks_by_key = read_chunks(chunks_file)
    chunks: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        for did_key, cid_key in [("document_id", "chunk_id"), ("second_document_id", "second_chunk_id")]:
            key = (str(path.get(did_key, "")), str(path.get(cid_key, "")))
            if not all(key) or key in seen or key not in chunks_by_key:
                continue
            chunk = chunks_by_key[key]
            chunks.append({
                "document_id": key[0],
                "chunk_id": key[1],
                "title": chunk.get("title", ""),
                "text": chunk.get("text", ""),
                "snippet": chunk_snippet(chunk.get("text", "")),
            })
            seen.add(key)
            if len(chunks) >= limit:
                return chunks
    return chunks


def evidence_rows(paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "retrieval_pattern": p.get("retrieval_pattern"),
            "path": p.get("path"),
            "document_id": p.get("document_id"),
            "chunk_id": p.get("chunk_id"),
            "evidence_summary": p.get("evidence_summary"),
            "second_document_id": p.get("second_document_id"),
            "second_chunk_id": p.get("second_chunk_id"),
            "second_evidence_summary": p.get("second_evidence_summary"),
            "severity": p.get("severity", ""),
            "score": p.get("score", 0),
        }
        for p in paths
    ]


def grouped_evidence_pack(
    question: str, intent: Intent, paths: list[dict[str, Any]], chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    grouped: dict[str, dict[str, Any]] = {}
    for path in paths:
        seed_label = str(
            path.get("seed", {}).get("label")
            or path.get("source", {}).get("label")
            or "Unknown"
        )
        item = grouped.setdefault(
            seed_label,
            {
                "candidate": seed_label,
                "types": path.get("seed", {}).get("types") or [],
                "positive_evidence": [],
                "conflict_evidence": [],
                "structural_evidence": [],
                "multi_hop_evidence": [],
                "context_evidence": [],
            },
        )
        record = {
            "retrieval_pattern": path.get("retrieval_pattern"),
            "path": path.get("path"),
            "evidence_summary": path.get("evidence_summary", ""),
            "second_evidence_summary": path.get("second_evidence_summary", ""),
            "document_id": path.get("document_id", ""),
            "chunk_id": path.get("chunk_id", ""),
            "second_document_id": path.get("second_document_id", ""),
            "second_chunk_id": path.get("second_chunk_id", ""),
            "severity": path.get("severity", ""),
            "score": path.get("score", 0),
        }
        if path.get("retrieval_pattern") in {"two_hop_conflict", "two_hop_family", "member_expansion"}:
            item["multi_hop_evidence"].append(record)
        elif path.get("relationship_bucket") == "negative":
            item["conflict_evidence"].append(record)
        elif path.get("relationship_bucket") == "positive":
            item["positive_evidence"].append(record)
        elif path.get("relationship_bucket") == "structural":
            item["structural_evidence"].append(record)
        else:
            item["context_evidence"].append(record)

    return {
        "question": question,
        "intent": intent.__dict__,
        "retrieval_note": (
            "Evidence includes: one-hop paths (direct neighbours of seed entities); "
            "member-expansion paths (House → member Characters → their relationships); "
            "two-hop conflict chains (paths through KILLED, BETRAYED, CONSPIRED_WITH edges); "
            "two-hop family chains (paths through PARENT_OF, SIBLING_OF, MARRIED, BETROTHED_TO, RAISED edges); "
            "and an allegiance/marriage sweep (ALLEGIANT_TO, MEMBER_OF, RULES, HOLDS_TITLE, MARRIED, BETROTHED_TO). "
            "Direct edges between two entities may be absent — do not fabricate them."
        ),
        "candidate_evidence": list(grouped.values()),
        "retrieved_chunks": [
            {
                "document_id": c["document_id"],
                "chunk_id": c["chunk_id"],
                "title": c.get("title", ""),
                "text": c["text"],
            }
            for c in chunks
        ],
    }


def synthesize_answer(
    client: OpenAI,
    question: str,
    intent: Intent,
    paths: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    model: str,
) -> str:
    if not paths:
        return "The graph retrieval returned no evidence-backed relationship paths for this question."
    pack = grouped_evidence_pack(question, intent, paths, chunks)
    response = client.responses.create(
        model=model,
        instructions=ANSWER_INSTRUCTIONS,
        input=json.dumps(pack, ensure_ascii=False, indent=2),
        temperature=0,
    )
    return response.output_text.strip()


def failure_result(question: str, error: str, seeds: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    answer = f"GraphRAG failed gracefully: {error}"
    return {
        "retrieval_strategy": (
            "fixed evidence-pack Cypher templates: one-hop, member-expansion, "
            "two-hop conflict chains, two-hop family chains, allegiance/marriage sweep; no LLM-generated Cypher"
        ),
        "matched_entities": seeds or [],
        "answer": answer,
        "graph_answer": answer,
        "graph_paths": [],
        "document_id": [],
        "chunk_id": [],
        "evidence_summary": [],
        "evidence": [],
        "retrieved_chunk_snippets": [],
        "error": error,
    }


def run_graph_rag(question: str, model: str = DEFAULT_MODEL, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    require_api_key()
    cfg = neo4j_config()
    client = OpenAI()
    seeds: list[dict[str, Any]] = []
    try:
        intent = extract_intent(client, question, model)
        LOGGER.info("Intent: %s", json.dumps(intent.__dict__, ensure_ascii=False))
        with open_driver(cfg) as driver:
            database = cfg["database"]
            seeds = retrieve_seed_entities(driver, database, question, intent, limit=max(SEED_LIMIT, limit))
            LOGGER.info("Seeds: %d entity/entities found", len(seeds))
            raw_paths = retrieve_evidence_paths(driver, database, seeds, intent, question)
        LOGGER.info("Raw paths before ranking: %d", len(raw_paths))
        ranked_paths = rank_and_group_paths(raw_paths, intent, question, limit=max(FINAL_PATH_LIMIT, limit))
        chunks = chunks_for_paths(ranked_paths)
        answer = synthesize_answer(client, question, intent, ranked_paths, chunks, model)
        return {
            "retrieval_strategy": (
                "fixed evidence-pack Cypher templates: one-hop, member-expansion, "
                "two-hop conflict chains, allegiance sweep; no LLM-generated Cypher"
            ),
            "intent": intent.__dict__,
            "matched_entities": seeds,
            "graph_paths": ranked_paths,
            "document_id": [p.get("document_id", "") for p in ranked_paths]
                + [p.get("second_document_id", "") for p in ranked_paths if p.get("second_document_id")],
            "chunk_id": [p.get("chunk_id", "") for p in ranked_paths]
                + [p.get("second_chunk_id", "") for p in ranked_paths if p.get("second_chunk_id")],
            "evidence_summary": [p.get("evidence_summary", "") for p in ranked_paths]
                + [p.get("second_evidence_summary", "") for p in ranked_paths if p.get("second_evidence_summary")],
            "evidence": evidence_rows(ranked_paths),
            "retrieved_chunk_snippets": [
                {"document_id": c["document_id"], "chunk_id": c["chunk_id"], "snippet": c["snippet"]}
                for c in chunks
            ],
            "error": "",
            "answer": answer,
            "graph_answer": answer,
        }
    except Exception as error:
        LOGGER.exception("GraphRAG failed.")
        return failure_result(question, str(error), seeds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evidence-pack GraphRAG over the Game of Thrones knowledge graph."
    )
    parser.add_argument("question", help="Question to answer from the graph and source chunks.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI model. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Final path floor (retained for CLI compatibility).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print(json.dumps(run_graph_rag(args.question, args.model, args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

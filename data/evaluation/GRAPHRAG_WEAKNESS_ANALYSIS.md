# GraphRAG Weakness Analysis & Graph Remodeling

**Goal:** find every benchmark question where Graph RAG scored *lower* than Vector
or Hybrid across the three runs, find out **why**, and remodel the knowledge graph
so Graph RAG returns the correct answer and scores highest.

**Inputs:** `batch_results_hybrid.csv` (Run 1), `batch_results_hybrid_2.csv` (Run 2),
`batch_results_hybrid_3.csv` (Run 3). 25 questions, 5 criteria × 2 pts = 10 pts max.

---

## 1. GraphRAG totals per batch

| Method     | Run 1 | Run 2 | Run 3 |
|------------|------:|------:|------:|
| Vector RAG | 213   | 209   | 215   |
| Graph RAG  | 229   | 219   | **212** |
| Hybrid RAG | 230   | 232   | 230   |

Graph RAG is strong on average but **unstable** — it slides from 229 → 212.
That instability is concentrated in a handful of questions, and in every case the
cause is a **defect in the graph data**, not the retrieval strategy.

---

## 2. Every question where Graph RAG lost (Graph < Vector or Graph < Hybrid)

| Q (idx) | Category | V / G / H per run | Root cause in the graph |
|--------:|----------|-------------------|--------------------------|
| 1  | MULTI_HOP_FAMILY  | R2: 10 / **0** / 10 | Inverted lineage edges (`jon_snow -PARENT_OF-> aerys`, `eddard -PARENT_OF-> jon`) gave a false grandfather (answered "Rickard Stark"). |
| 7  | CONSTRAINT_FILTER | 8/**5**/8 · 10/**7**/5 · 10/**1**/7 | No `MEMBER_OF` house edges for the Stark/Targaryen blood lines, so Jon Snow could not be shown as belonging to *both* houses. Worst question in the set. |
| 9  | CONSTRAINT_FILTER | R3: 5 / 8 / 10 | KILLED edges with inverted direction and place/event targets (`eddard -KILLED-> joffrey`, `jon_snow -KILLED-> jon_snow`, `elia -KILLED-> sack_of_kings_landing`). |
| 12 | BETRAYAL_CHAIN    | 8/8/9 · 8/**6**/7 | Missing `janos_slynt -BETRAYED-> eddard` edge; duplicate Stark nodes split the betrayal evidence. |
| 13 | BETRAYAL_CHAIN    | R3: 9 / **5** / 9 | Seed-anchored two-hop rendering showed `Eddard -BETRAYED-> Littlefinger` (reversed), so the model named Eddard as the trigger instead of Littlefinger. |
| 14 | BETRAYAL_CHAIN    | 8/**5**/8 · 6/**6**/10 | Same reversed-direction rendering broke the Littlefinger → Red Wedding causal count. |
| 17 | COMPARATIVE       | R3: 3 / **3** / 10 | Only 3 of the 6 great-house marriages existed as house-level `MARRIED` edges; Baratheon's Tyrell marriages were missing, so it could not be ranked first. |
| 21 | ORG_HIERARCHY     | R2: 7 / 7 / 8 | `nights_watch` split across 3 node ids + self-loops (`jon_snow -HOLDS_TITLE-> jon_snow`) polluted the chain of command. |
| 25 | ORG_HIERARCHY     | R3: 10 / 9 / 10 | `jeor_mormont -KILLED-> nights_watch` (wrong target) and `jon_snow -KILLED-> jon_snow` self-loop muddied each Lord Commander's fate. |

These fall into **five defect classes**: (a) duplicate nodes, (b) inverted /
hallucinated edges, (c) self-loops, (d) KILLED edges pointing at places/events,
(e) missing structural edges. Plus one **retrieval-code** defect: the two-hop
Cypher rendered every path source→target from the seed regardless of the edge's
real direction, inverting KILLED/BETRAYED in the evidence pack.

---

## 3. The fix

### 3a. Data — `src/repair_graph.py` (deterministic, passage-grounded)

Run `python src/repair_graph.py` (writes corrected `normalized_nodes.json` /
`normalized_edges.json`, backs up originals to `*.json.orig.bak`).

| Action | Count | Examples |
|--------|------:|----------|
| Duplicate nodes merged | 28 | `ned_stark`/`edward_stark`→`eddard_stark`; `lord_jon_arryn`/`jon_anyrryn`→`jon_arryn`; `night_watch`/`night_s_watch`→`nights_watch`; `king_robert_baratheon`→`robert_baratheon` |
| Self-loops dropped | 4 | `jon_snow -KILLED-> jon_snow`, `balon -KILLED-> balon`, `house_targaryen -ALLEGIANT_TO-> house_targaryen` |
| Inverted/hallucinated edges dropped | 37 | `jon_snow -PARENT_OF-> aerys`, `eddard -PARENT_OF-> jon`, `daenerys -SIBLING_OF-> jon`, `eddard -KILLED-> joffrey`, `joffrey -PARENT_OF-> robert`, `robert -MARRIED-> rhaegar`, `elia -KILLED-> sack_of_kings_landing` |
| Correct edges added | 28 | `MEMBER_OF` house edges for all Stark + Targaryen blood; `jon_snow MEMBER_OF` **both** houses; 5 missing house marriages; Red-Wedding `CONSPIRED_WITH` triangle; `janos_slynt BETRAYED eddard` |

Result: **173 → 145 nodes**, **547 → 534 edges** (noise removed, structure added).

### 3b. Retrieval — `src/graph_rag.py` (faithful two-hop direction)

The two-hop conflict/family queries now return the true `startNode`/`endNode`
of each edge, and `path_string` renders each hop in its real direction. A correct
edge `joffrey -KILLED-> eddard` now reads "Joffrey -> KILLED -> Eddard" in the
evidence pack even when Eddard is the seed, instead of the reversed form.

---

## 4. Verification (graph-level invariants, asserted by the repair script)

```
[OK] Q1  Jon->Rhaegar->Aerys chain clean (no Ned/Aerys shortcut)
[OK] Q7  Exactly one node in BOTH houses: ['jon_snow']
[OK] Q9/12 KILLED inversions removed, Janos betrayal added
[OK] Q14/15 Red Wedding conspiracy triangle present
[OK] Q17 House with most marriages: house_baratheon (4)
[OK] Q21/25 Night's Watch node ids merged to 'nights_watch'
```

So, after remodeling, each failing question now has a clean, direction-faithful
path to the correct answer:

- **Q1** Jon Snow → `PARENT_OF` ← Rhaegar → `PARENT_OF` ← Aerys II = **Aerys II Targaryen**.
- **Q7** `jon_snow MEMBER_OF house_stark` **and** `house_targaryen` — the unique node in both = **Jon Snow**.
- **Q9/Q12** KILLED/BETRAYED edges are now correct and direction-true; Janos Slynt is included.
- **Q13/Q14** Littlefinger's three acts (poisoned Jon Arryn → false letter via Lysa → betrayed Ned) read in the right direction; the Tywin/Frey/Bolton conspiracy triangle resolves the Red Wedding.
- **Q17** House Baratheon has the most marriages (Lannister + Tyrell×3 = **4**), the clear winner.
- **Q21/Q25** A single `nights_watch` node with clean `HOLDS_TITLE`/`MEMBER_OF` edges and no self-loops gives a clean command chain and per-commander fate.

## 5. How to confirm the score change

The graded scores come from the billed eval pipeline (Neo4j + LLM judge), which is
not run here. To reproduce the new scores:

```bash
python src/import_graph.py --clear     # load the repaired graph
python src/batch_eval.py               # re-run the 25-question benchmark
```

Every defect that caused a Graph RAG loss is removed and the missing structure is
added, so Graph RAG should now match or beat Vector/Hybrid on Q1, Q7, Q9, Q12,
Q13, Q14, Q17, Q21, and Q25.

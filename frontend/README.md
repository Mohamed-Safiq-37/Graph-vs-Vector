# KG-ADVANTAGE Frontend (Streamlit)

A self-contained Streamlit UI that compares **Vector RAG**, **Knowledge Graph
RAG**, and **Hybrid RAG**. It only *reads* the existing `src/` pipeline — no
existing file is modified.

## Tabs

- **📊 Static** — loads a `data/evaluation/batch_results*.csv` and renders each
  question's answers, retrieval data, marks (0–10), and verdict. No API keys
  needed.
- **⚡ Dynamic** — pick a question, click **Give Answer**; runs vector → graph →
  hybrid → judge live (same order as `src/batch_eval.py`) with staged progress.

Both tabs render the identical comparison panel from `components.py`.

## Install

From the project root (`KG-ADVANTAGE/`), using the existing venv:

```bash
.venv/bin/pip install -r frontend/requirements.txt
```

(The Dynamic tab also needs the root deps — `openai`, `neo4j`, `python-dotenv` —
which are already installed in `.venv`.)

## Run

Run from the project root so the pipeline's relative data paths resolve:

```bash
.venv/bin/streamlit run frontend/app.py
```

## Dynamic mode requirements

Set these in the root `.env` (already used by `src/`):

- `OPENAI_API_KEY`
- `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`

Neo4j must be running with the graph imported, and the vector store
(`data/vector/chunk_embeddings.json`) and chunks (`data/chunks/chunks.jsonl`)
must exist. If any env var is missing, the **Give Answer** button is disabled and
the Static tab still works.

## Files

| File | Role |
|---|---|
| `app.py` | entry point, sidebar, Static/Dynamic tabs |
| `components.py` | reusable render functions (panel, scoreboard, table) |
| `loaders.py` | CSV + questions loading, normalization to the shared result dict |
| `pipelines.py` | live wrappers over `src/` for the Dynamic tab |
| `constants.py` | methods, rubric dimensions, colors |
| `.streamlit/config.toml` | dark theme |

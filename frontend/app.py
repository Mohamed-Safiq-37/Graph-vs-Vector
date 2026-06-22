"""KG-ADVANTAGE — Streamlit frontend.

Compares Vector RAG, Knowledge Graph RAG, and Hybrid RAG on a Game of Thrones
knowledge base. Two tabs:

  • Static  — load pre-computed results from a batch-results CSV.
  • Dynamic — pick a question, run all three pipelines + the judge live.

This app only reads the existing `src/` code; it does not modify it.
Run from the project root:  streamlit run frontend/app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import components as ui
import viz
from loaders import list_csv_runs, load_questions, load_results_from_csv

st.set_page_config(page_title="KG-ADVANTAGE", page_icon="⚔️", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_results(path_str: str, mtime: float):
    # mtime is part of the cache key so edited CSVs reload automatically.
    return load_results_from_csv(Path(path_str))


@st.cache_data(show_spinner=False)
def _cached_questions():
    return load_questions()


# ──────────────────────────────────────────────────────────────────────────
# Static tab
# ──────────────────────────────────────────────────────────────────────────
def _static_tab() -> None:
    runs = list_csv_runs()
    if not runs:
        st.warning("No `batch_results*.csv` files found in `data/evaluation/`.")
        return

    top = st.columns([2, 2])
    run_path = top[0].selectbox(
        "CSV run", runs, format_func=lambda p: p.name, key="static_run"
    )
    results = _cached_results(str(run_path), run_path.stat().st_mtime)
    if not results:
        st.warning("That CSV produced no rows.")
        return

    categories = sorted({r["category"] for r in results if r["category"]})
    chosen = top[1].multiselect("Filter categories", categories, key="static_cats")
    filtered = [r for r in results if not chosen or r["category"] in chosen]

    st.markdown("#### Scoreboard")
    ui.render_scoreboard(filtered)
    st.divider()

    st.markdown("#### Questions")
    ui.render_overview_table(filtered)

    labels = [f"{r['index']:>2} · [{r['category']}] {r['question']}" for r in filtered]
    idx = st.selectbox(
        "Inspect a question",
        range(len(filtered)),
        format_func=lambda i: labels[i],
        key="static_pick",
    )
    st.divider()
    ui.render_result(filtered[idx])


# ──────────────────────────────────────────────────────────────────────────
# Dynamic tab
# ──────────────────────────────────────────────────────────────────────────
def _run_live(category: str, question: str) -> dict | None:
    """Run vector → graph → hybrid → judge with staged progress."""
    import pipelines as pl

    cache = st.session_state.setdefault("dynamic_cache", {})
    if question in cache:
        return cache[question]

    try:
        client = pl.get_client()
        with st.status("Running pipelines…", expanded=True) as status:
            st.write("⏳ Vector RAG …")
            vector_payload = pl.run_vector(client, question)
            st.write(f"✓ Vector RAG — {len(vector_payload.get('chunk_id', []))} chunks")

            st.write("⏳ Graph RAG …")
            graph_payload = pl.run_graph(question)
            st.write(f"✓ Graph RAG — {len(graph_payload.get('graph_paths', []))} paths")

            st.write("⏳ Hybrid RAG …")
            hybrid_payload = pl.run_hybrid(question, vector_payload, graph_payload)
            st.write("✓ Hybrid RAG")

            st.write("⏳ Judging …")
            evaluation = pl.run_judge(client, question, vector_payload, graph_payload, hybrid_payload)
            st.write("✓ Judged")

            result = pl.normalize_result(
                0, category, question, vector_payload, graph_payload, hybrid_payload, evaluation
            )
            status.update(label="Done", state="complete", expanded=False)
    except Exception as exc:  # surface pipeline failures in the UI
        st.error(f"Pipeline failed: {type(exc).__name__}: {exc}")
        return None

    cache[question] = result
    return result


_DYNAMIC_CSS = """<style>
/* ── page reset ──────────────────────────────────────────── */
section.main > div.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ── outer column wrapper ────────────────────────────────── */
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"],
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] {
    align-items: flex-start !important;
    gap: 0 !important;
}

/* ── LEFT sidebar: fixed, independent scroll ─────────────── */
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
    position: fixed !important;
    top: 3.5rem !important;
    left: 0 !important;
    width: 26rem !important;
    height: calc(100vh - 3.5rem) !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    background: #111520 !important;
    border-right: 1px solid #1d2235 !important;
    padding: 1.1rem 0.7rem !important;
    z-index: 999 !important;
}

/* expanders: strip all box chrome */
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child [data-testid="stExpander"],
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child [data-testid="stExpander"] {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    margin-bottom: 2px !important;
}
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child details,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child details {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
}
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child summary,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child summary {
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    color: #8892a4 !important;
    padding: 0.38rem 0.5rem !important;
    border-radius: 5px !important;
}
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child summary:hover,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child summary:hover {
    background: #1a2038 !important;
    color: #cbd5e1 !important;
}

/* question nav buttons */
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.22rem 0.65rem !important;
    min-height: 0 !important;
    height: auto !important;
    border-radius: 4px !important;
    margin-bottom: 1px !important;
    overflow: visible !important;
}
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button:hover,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button:hover {
    background: #1a2038 !important;
}
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button > div,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button > div {
    height: auto !important;
    overflow: visible !important;
}
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button p,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child button p {
    font-size: 0.71rem !important;
    color: #7c89a0 !important;
    line-height: 1.4 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    -webkit-line-clamp: unset !important;
    display: block !important;
}

/* ── RIGHT content panel: offset to clear fixed sidebar ─── */
div.block-container > div > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child,
div.block-container > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
    margin-left: 26rem !important;
    padding: 1.4rem 2.5rem 3rem !important;
    width: calc(100% - 26rem) !important;
    min-height: calc(100vh - 3.5rem) !important;
}

/* ── text helpers ────────────────────────────────────────── */
.kg-title { font-size: 1rem; font-weight: 700; color: #f1f5f9; margin: 0 0 1.3rem; }
.kg-micro { font-size: 0.6rem; font-weight: 700; letter-spacing: 0.12em;
            color: #3d4a5c; text-transform: uppercase; margin-bottom: 0.35rem; }
.kg-sidebar-head { font-size: 0.6rem; font-weight: 700; letter-spacing: 0.12em;
                   color: #3d4a5c; text-transform: uppercase;
                   margin: 0 0 0.65rem; padding: 0 0.3rem; }
</style>"""


def _dynamic_tab() -> None:
    import pipelines as pl

    questions = _cached_questions()
    if not questions:
        st.warning("No questions found in `data/evaluation/kg_advantage_questions.txt`.")
        return

    st.markdown(_DYNAMIC_CSS, unsafe_allow_html=True)

    # Pre-fill textarea before widgets render this run.
    if "_q_pending" in st.session_state:
        st.session_state["dyn_textarea"] = st.session_state.pop("_q_pending")

    left, right = st.columns([1, 2], gap="small")

    # ── Left: fixed nav sidebar ──────────────────────────────────────────────
    with left:
        st.markdown('<p class="kg-sidebar-head">Categories</p>', unsafe_allow_html=True)
        categories = sorted({c for c, _ in questions if c})
        for cat in categories:
            cat_qs = [q for c, q in questions if c == cat]
            with st.expander(cat, expanded=False):
                for i, q in enumerate(cat_qs):
                    if st.button(q, key=f"qbtn_{cat}_{i}", use_container_width=True):
                        st.session_state["_q_pending"] = q
                        st.rerun()

    # ── Right: header + input + results ─────────────────────────────────────
    with right:
        ready, missing = pl.check_env()
        if not ready:
            st.warning(
                "Live mode needs these env vars: "
                + ", ".join(f"`{m}`" for m in missing)
                + ". Neo4j must also be running with the graph imported."
            )

        st.markdown('<p class="kg-title">⚔️ RAG Method Comparison</p>', unsafe_allow_html=True)
        st.markdown('<p class="kg-micro">Question</p>', unsafe_allow_html=True)
        question = st.text_area(
            "Question",
            key="dyn_textarea",
            height=90,
            placeholder="Type a question or pick one from the left…",
            label_visibility="collapsed",
        )
        run = st.button(
            "▶ Generate",
            type="primary",
            use_container_width=True,
            disabled=not ready or not (question or "").strip(),
        )
        st.divider()

        if run and (question or "").strip():
            cat_of = next((c for c, q in questions if q == question.strip()), "")
            result = _run_live(cat_of, question.strip())
            if result:
                st.session_state["dynamic_last"] = result

        result = st.session_state.get("dynamic_last")
        if result:
            vec = result["methods"]["vector"]
            retrieved_ids = set(zip(
                vec.get("document_ids", []), vec.get("chunk_ids", [])
            ))

            def _vector_viz():
                viz.render_vector_scatter(vec.get("query_embedding"), retrieved_ids)

            def _graph_viz():
                viz.render_kg_subgraph(result["methods"]["graph"].get("raw_paths", []))

            ui.render_result(result, viz_fns={"vector": _vector_viz, "graph": _graph_viz})
        else:
            st.caption("Pick a question from the left and click **▶ Generate** to compare all three methods live.")


def main() -> None:
    _dynamic_tab()


if __name__ == "__main__":
    main()

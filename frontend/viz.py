"""Evidence visualizations for the KG-ADVANTAGE compare section.

render_vector_scatter — PCA scatter of chunk embeddings (query as star, retrieved highlighted).
render_kg_subgraph   — Force-directed knowledge graph from retrieved graph paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from pyvis.network import Network

ROOT = Path(__file__).resolve().parent.parent

NODE_COLORS: dict[str, str] = {
    "Character": "#7dd3fc",
    "House": "#fbbf24",
    "Place": "#34d399",
    "Title": "#c084fc",
    "Event": "#f472b6",
}
DEFAULT_NODE_COLOR = "#9aa3b2"


@st.cache_data(show_spinner=False)
def _load_nodes_lookup() -> dict[str, dict[str, Any]]:
    path = ROOT / "data" / "graph" / "normalized_nodes.json"
    if not path.exists():
        return {}
    with open(path) as f:
        nodes = json.load(f)
    return {n["id"]: n for n in nodes}


@st.cache_data(show_spinner=False)
def _load_all_chunks() -> list[dict[str, Any]]:
    path = ROOT / "data" / "vector" / "chunk_embeddings.json"
    if not path.exists():
        return []
    with open(path) as f:
        store = json.load(f)
    return store.get("chunks", [])


def render_vector_scatter(
    query_embedding: list[float] | None,
    retrieved_ids: set[tuple[str, str]],
) -> None:
    """PCA 2-D scatter of all chunk embeddings.

    Grey dots = all chunks. Blue dots = retrieved chunks. Amber star = query.
    """
    all_chunks = _load_all_chunks()
    if not all_chunks:
        st.caption("Chunk embeddings not found — run the index step first.")
        return
    if not query_embedding:
        st.caption("Query embedding unavailable for this result.")
        return

    embeddings = np.array([c["embedding"] for c in all_chunks], dtype=np.float32)
    texts = [c["text"][:120].replace("\n", " ") + "…" for c in all_chunks]
    is_retrieved = [
        (c["document_id"], c["chunk_id"]) in retrieved_ids for c in all_chunks
    ]

    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)
    q_coords = pca.transform(np.array([query_embedding], dtype=np.float32))[0]

    normal_idx = [i for i, r in enumerate(is_retrieved) if not r]
    hit_idx = [i for i, r in enumerate(is_retrieved) if r]

    fig = go.Figure()

    if normal_idx:
        fig.add_trace(go.Scatter(
            x=coords[normal_idx, 0],
            y=coords[normal_idx, 1],
            mode="markers",
            marker=dict(size=5, color="#4a5568", opacity=0.45),
            text=[texts[i] for i in normal_idx],
            hovertemplate="%{text}<extra></extra>",
            name="All chunks",
        ))

    if hit_idx:
        fig.add_trace(go.Scatter(
            x=coords[hit_idx, 0],
            y=coords[hit_idx, 1],
            mode="markers",
            marker=dict(
                size=11,
                color="#3b82f6",
                opacity=1.0,
                line=dict(color="#e2e8f0", width=1.2),
            ),
            text=[texts[i] for i in hit_idx],
            hovertemplate="%{text}<extra></extra>",
            name="Retrieved",
        ))

    fig.add_trace(go.Scatter(
        x=[float(q_coords[0])],
        y=[float(q_coords[1])],
        mode="markers",
        marker=dict(size=16, symbol="star", color="#f59e0b"),
        name="Query",
        hovertemplate="Query<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="Embedding Space (PCA 2D)", font=dict(size=13)),
        height=420,
        showlegend=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,17,23,1)",
        font=dict(color="#e6e8eb", size=11),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        margin=dict(l=8, r=8, t=36, b=8),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_kg_subgraph(paths: list[dict[str, Any]], max_paths: int = 40) -> None:
    """Force-directed knowledge graph built from retrieved graph paths.

    Mirrors kG-Demo's SubgraphHighlight: coloured nodes by entity type,
    directed edges labelled with relationship type.
    """
    if not paths:
        st.caption("No graph paths retrieved for this question.")
        return

    nodes_lookup = _load_nodes_lookup()
    paths = paths[:max_paths]

    net = Network(height="460px", bgcolor="#0e1117", font_color="#e6e8eb", directed=True)
    net.set_options(json.dumps({
        "physics": {
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {"gravitationalConstant": -60, "springLength": 120},
            "stabilization": {"iterations": 150},
        },
        "edges": {
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.55}},
            "color": {"color": "#4a5568", "highlight": "#fbbf24"},
            "font": {"size": 9, "color": "#94a3b8", "align": "middle"},
            "smooth": {"type": "continuous"},
        },
        "nodes": {"borderWidth": 1, "font": {"size": 11, "color": "#e6e8eb"}},
        "interaction": {"hover": True},
    }))

    node_ids_seen: set[str] = set()
    edge_keys_seen: set[tuple[str, str, str]] = set()

    def _node_meta(nid: str) -> dict[str, Any]:
        return nodes_lookup.get(nid, {})

    def _add_node(nid: str) -> None:
        if not nid or nid in node_ids_seen:
            return
        node_ids_seen.add(nid)
        meta = _node_meta(nid)
        ntype = (meta.get("types") or [""])[0]
        color = NODE_COLORS.get(ntype, DEFAULT_NODE_COLOR)
        net.add_node(
            nid,
            label=meta.get("label", nid),
            color={"background": color, "border": color, "highlight": {"background": color, "border": "#fbbf24"}},
            title=meta.get("description", nid),
            size=14,
        )

    def _add_edge(src: str, tgt: str, rel: str, summary: str = "") -> None:
        if not src or not tgt:
            return
        key = (src, tgt, rel)
        if key in edge_keys_seen:
            return
        edge_keys_seen.add(key)
        net.add_edge(src, tgt, label=rel or "", title=summary or rel)

    for path in paths:
        src = path.get("source", {})
        tgt = path.get("target", {})
        mid = path.get("intermediate", {})
        far = path.get("far", {})

        src_id = src.get("id", "") if isinstance(src, dict) else str(src)
        tgt_id = tgt.get("id", "") if isinstance(tgt, dict) else str(tgt)
        mid_id = mid.get("id", "") if isinstance(mid, dict) else ""
        far_id = far.get("id", "") if isinstance(far, dict) else ""

        rel = str(path.get("relationship", ""))
        second_rel = str(path.get("second_relationship", ""))
        summary = str(path.get("evidence_summary", ""))

        _add_node(src_id)
        _add_node(tgt_id)
        _add_edge(src_id, tgt_id, rel, summary)

        if mid_id:
            _add_node(mid_id)
            _add_edge(tgt_id, mid_id, second_rel, path.get("second_evidence_summary", ""))

        if far_id:
            _add_node(far_id)
            via = mid_id or tgt_id
            _add_edge(via, far_id, second_rel)

    html = net.generate_html()
    components.html(html, height=470, scrolling=False)

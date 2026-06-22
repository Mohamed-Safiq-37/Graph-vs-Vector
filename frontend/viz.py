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

# One color per source document — mirrors KG-Demo's PASSAGE_COLORS palette.
DOC_COLORS: dict[str, str] = {
    "01-stark-house": "#7dd3fc",
    "02-lannister-house": "#fbbf24",
    "03-targaryen-and-jon": "#c084fc",
    "04-betrayals-and-allegiances": "#34d399",
    "05-baratheon-and-roberts-rebellion": "#f472b6",
    "06-nights-watch-and-the-wall": "#94a3b8",
    "07-war-of-five-kings": "#fb923c",
    "08-great-houses-marriages-and-politics": "#a3e635",
    "09-stark-extended-family": "#38bdf8",
    "10-targaryen-full-lineage": "#e879f9",
    "11-betrayal-chains": "#f87171",
    "12-nights-watch-hierarchy": "#4ade80",
    "13-political-marriage-network": "#facc15",
}
DEFAULT_DOC_COLOR = "#9aa3b2"


def _doc_label(doc_id: str) -> str:
    """'01-stark-house' → 'Stark House'"""
    parts = doc_id.split("-", 1)
    name = parts[1] if len(parts) > 1 else doc_id
    return name.replace("-", " ").title()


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

    Chunks are coloured by source document. Retrieved chunks are larger with a
    white ring. Dashed lines connect the query star to each retrieved chunk —
    mirroring KG-Demo's VectorScatter component.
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
    doc_ids = [c["document_id"] for c in all_chunks]
    is_retrieved = [
        (c["document_id"], c["chunk_id"]) in retrieved_ids for c in all_chunks
    ]

    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)
    q_coords = pca.transform(np.array([query_embedding], dtype=np.float32))[0]

    fig = go.Figure()

    # ── dashed lines from query star to each retrieved chunk (drawn first) ──
    hit_idx = [i for i, r in enumerate(is_retrieved) if r]
    if hit_idx:
        line_x: list = []
        line_y: list = []
        for i in hit_idx:
            line_x += [float(q_coords[0]), float(coords[i, 0]), None]
            line_y += [float(q_coords[1]), float(coords[i, 1]), None]
        fig.add_trace(go.Scatter(
            x=line_x, y=line_y,
            mode="lines",
            line=dict(dash="dot", color="#f59e0b", width=1.5),
            showlegend=False,
            hoverinfo="skip",
        ))

    # ── one trace per source document, colored like KG-Demo's PASSAGE_COLORS ──
    for doc_id in sorted(set(doc_ids)):
        color = DOC_COLORS.get(doc_id, DEFAULT_DOC_COLOR)
        label = _doc_label(doc_id)
        idx = [i for i, d in enumerate(doc_ids) if d == doc_id]

        sizes = [11 if is_retrieved[i] else 5 for i in idx]
        border_widths = [2.0 if is_retrieved[i] else 0.0 for i in idx]
        opacities = [1.0 if is_retrieved[i] else 0.5 for i in idx]

        fig.add_trace(go.Scatter(
            x=coords[idx, 0].tolist(),
            y=coords[idx, 1].tolist(),
            mode="markers",
            name=label,
            marker=dict(
                size=sizes,
                color=color,
                opacity=opacities,
                line=dict(color="#e2e8f0", width=border_widths),
            ),
            text=[f"<b>{label}</b><br>{texts[i]}" for i in idx],
            hovertemplate="%{text}<extra></extra>",
        ))

    # ── query star ──
    fig.add_trace(go.Scatter(
        x=[float(q_coords[0])],
        y=[float(q_coords[1])],
        mode="markers",
        marker=dict(size=18, symbol="star", color="#f59e0b", line=dict(color="#000000", width=1)),
        name="Query ★",
        hovertemplate="Query<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="Embedding Space (PCA 2D)", font=dict(size=13)),
        height=460,
        showlegend=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,17,23,1)",
        font=dict(color="#e6e8eb", size=11),
        xaxis=dict(
            showgrid=False, zeroline=False, showticklabels=False,
            title=dict(text="PCA component 1", font=dict(size=10, color="#6b7280")),
        ),
        yaxis=dict(
            showgrid=False, zeroline=False, showticklabels=False,
            title=dict(text="PCA component 2", font=dict(size=10, color="#6b7280")),
        ),
        margin=dict(l=48, r=8, t=36, b=36),
        legend=dict(
            bgcolor="rgba(14,17,23,0.8)",
            font=dict(size=9),
            itemsizing="constant",
            tracegroupgap=0,
        ),
    )
    import plotly.io as pio

    fig_html = pio.to_html(fig, include_plotlyjs="cdn", config={"displayModeBar": False})
    _vec_fs = """
<style>
body.vec-fs .plotly-graph-div{position:fixed!important;top:0!important;left:0!important;width:100vw!important;height:100vh!important;z-index:9998!important;background:#0e1117!important;}
</style>
<button id="vec-fs-btn" onclick="vecToggleFS()" title="Fullscreen"
  style="position:fixed;top:8px;right:8px;z-index:9999;background:#1e293b;
  border:1px solid #475569;color:#e2e8f0;width:28px;height:28px;
  border-radius:4px;cursor:pointer;font-size:16px;padding:0;">&#x26F6;</button>
<script>
function _exitFS(){
  try{if(document.fullscreenElement)document.exitFullscreen();}catch(e){}
  try{if(window.parent.document.fullscreenElement)window.parent.document.exitFullscreen();}catch(e){}
}
function _onFSChange(){
  var pDoc;try{pDoc=window.parent.document;}catch(e){}
  var inFS=(document.fullscreenElement)||(pDoc&&pDoc.fullscreenElement);
  if(!inFS){
    document.body.classList.remove("vec-fs");
    var b=document.getElementById("vec-fs-btn");
    if(b)b.innerHTML="&#x26F6;";
    var e=document.querySelector(".plotly-graph-div");
    if(e&&window.Plotly)setTimeout(function(){Plotly.Plots.resize(e);},50);
  }
}
function vecToggleFS(){
  var b=document.getElementById("vec-fs-btn");
  var e=document.querySelector(".plotly-graph-div");
  if(document.body.classList.contains("vec-fs")){
    document.body.classList.remove("vec-fs");
    b.innerHTML="&#x26F6;";
    _exitFS();
    if(e&&window.Plotly)setTimeout(function(){Plotly.Plots.resize(e);},50);
  }else{
    document.body.classList.add("vec-fs");
    b.innerHTML="&#x2715;";
    if(e&&window.Plotly)setTimeout(function(){Plotly.Plots.resize(e);},50);
    var fe;try{fe=window.frameElement;}catch(err){}
    var t=fe||document.documentElement;
    if(t.requestFullscreen)t.requestFullscreen().catch(function(){});
  }
}
document.addEventListener("fullscreenchange",_onFSChange);
try{window.parent.document.addEventListener("fullscreenchange",_onFSChange);}catch(e){}
</script>"""
    fig_html = fig_html.replace("</body>", _vec_fs + "</body>")
    components.html(fig_html, height=480, scrolling=False)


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
            "font": {"size": 11, "color": "#ffffff", "align": "middle", "background": "#1e293b", "strokeWidth": 3, "strokeColor": "#0e1117"},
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
    _kg_fs = """
<style>
body.kg-fs #mynetwork{position:fixed!important;top:0!important;left:0!important;width:100vw!important;height:100vh!important;z-index:9998!important;background:#0e1117!important;}
</style>
<button id="kg-fs-btn" onclick="kgToggleFS()" title="Fullscreen"
  style="position:fixed;top:8px;right:8px;z-index:9999;background:#1e293b;
  border:1px solid #475569;color:#e2e8f0;width:28px;height:28px;
  border-radius:4px;cursor:pointer;font-size:16px;padding:0;">&#x26F6;</button>
<script>
function _kgExitFS(){
  try{if(document.fullscreenElement)document.exitFullscreen();}catch(e){}
  try{if(window.parent.document.fullscreenElement)window.parent.document.exitFullscreen();}catch(e){}
}
function _kgOnFSChange(){
  var pDoc;try{pDoc=window.parent.document;}catch(e){}
  var inFS=(document.fullscreenElement)||(pDoc&&pDoc.fullscreenElement);
  if(!inFS){
    document.body.classList.remove("kg-fs");
    var b=document.getElementById("kg-fs-btn");
    if(b)b.innerHTML="&#x26F6;";
  }
}
function kgToggleFS(){
  var b=document.getElementById("kg-fs-btn");
  if(document.body.classList.contains("kg-fs")){
    document.body.classList.remove("kg-fs");
    b.innerHTML="&#x26F6;";
    _kgExitFS();
  }else{
    document.body.classList.add("kg-fs");
    b.innerHTML="&#x2715;";
    var fe;try{fe=window.frameElement;}catch(err){}
    var t=fe||document.documentElement;
    if(t.requestFullscreen)t.requestFullscreen().catch(function(){});
  }
}
document.addEventListener("fullscreenchange",_kgOnFSChange);
try{window.parent.document.addEventListener("fullscreenchange",_kgOnFSChange);}catch(e){}
</script>"""
    html = html.replace("</body>", _kg_fs + "</body>")
    components.html(html, height=470, scrolling=False)

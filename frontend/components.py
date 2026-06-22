"""Reusable Streamlit render functions shared by the Static and Dynamic tabs."""

from __future__ import annotations

import html
from typing import Any, Callable

import streamlit as st

from constants import METHODS, RUBRIC_DIMS, MAX_TOTAL

# Max graph paths shown per method (the graph pipeline can return ~100).
MAX_PATHS_SHOWN = 10

# Fixed pixel height for answer boxes — both columns will be identical so
# content above/below the answer stays vertically aligned.
_ANSWER_HEIGHT = 320

_CSS = """
<style>
.kg-chip {display:inline-block;padding:2px 10px;border-radius:12px;
  background:#262a38;color:#cbd5e1;font-size:0.72rem;font-weight:600;
  letter-spacing:0.04em;margin-bottom:4px;}
.kg-path {display:inline-block;padding:3px 9px;margin:3px 4px 3px 0;border-radius:8px;
  background:#1b2030;border:1px solid #2b3145;font-size:0.78rem;font-family:monospace;}
.kg-path .rel {color:#fbbf24;}
.kg-evi {font-size:0.8rem;line-height:1.35;margin-bottom:8px;}
.kg-evi .id {color:#64748b;font-family:monospace;font-size:0.72rem;}
.kg-win {color:#fbbf24;font-weight:700;}
.kg-rubric-label {font-size:0.74rem;color:#94a3b8;}
</style>
"""


def inject_css() -> None:
    if not st.session_state.get("_kg_css"):
        st.markdown(_CSS, unsafe_allow_html=True)
        st.session_state["_kg_css"] = True


def category_chip(category: str) -> str:
    return f'<span class="kg-chip">{category or "—"}</span>'


def _winners(result: dict[str, Any]) -> set[str]:
    totals = {k: result["methods"][k].get("total") for k, _, _, _ in METHODS}
    valued = {k: v for k, v in totals.items() if isinstance(v, int)}
    if not valued:
        return set()
    top = max(valued.values())
    return {k for k, v in valued.items() if v == top}


def _render_rubric(method: dict[str, Any], color: str) -> None:
    for dim, label in RUBRIC_DIMS:
        score = method["scores"].get(dim)
        st.markdown(
            f'<span class="kg-rubric-label">{label}</span>', unsafe_allow_html=True)
        st.progress((score or 0) / 2.0,
                    text=("—" if score is None else f"{score}/2"))


def _render_answer_scrollable(method: dict[str, Any]) -> None:
    """Fixed-height scrollable answer box — same height on every column."""
    answer = method.get("answer") or "_(no answer)_"
    safe = html.escape(answer).replace("\n", "<br>")
    st.markdown(
        f'<div style="height:{_ANSWER_HEIGHT}px;overflow-y:auto;'
        f'background:#0c1120;border:1px solid #1d2235;border-radius:6px;'
        f'padding:12px 14px;font-size:0.88rem;line-height:1.6;color:#e2e8f0;">'
        f'{safe}</div>',
        unsafe_allow_html=True,
    )


def _render_evidence(method: dict[str, Any]) -> None:
    evidence = method.get("evidence") or []
    paths = method.get("graph_paths") or []
    text = method.get("evidence_text") or ""
    with st.expander("Retrieval", expanded=False):
        if paths:
            shown = paths[:MAX_PATHS_SHOWN]
            caption = "Graph paths"
            if len(paths) > MAX_PATHS_SHOWN:
                caption += f" (showing {MAX_PATHS_SHOWN} of {len(paths)})"
            st.caption(caption)
            chips = "".join(
                f'<span class="kg-path">{p["source"]} <span class="rel">─[{p["rel"]}]→</span> {p["target"]}</span>'
                for p in shown
            )
            st.markdown(chips, unsafe_allow_html=True)
        if evidence:
            st.caption("Evidence")
            for e in evidence:
                ids = " · ".join(x for x in (
                    e.get("document_id"), e.get("chunk_id")) if x)
                st.markdown(
                    f'<div class="kg-evi"><span class="id">{ids}</span><br>{e.get("snippet", "")}</div>',
                    unsafe_allow_html=True,
                )
        elif text:
            st.caption("Evidence")
            st.markdown(
                f'<div class="kg-evi">{text}</div>', unsafe_allow_html=True)
        elif not paths:
            st.caption("No retrieval data.")

        doc_ids = method.get("document_ids") or []
        if doc_ids:
            st.caption(f"Documents: {', '.join(str(d) for d in doc_ids[:12])}")


def render_result(
    result: dict[str, Any],
    viz_fns: dict[str, Callable[[], None]] | None = None,
) -> None:
    """Render one question's full comparison panel.

    Layout:
      ┌──────────────────┬──────────────────┐
      │  Vector          │  Graph           │
      │  answer (scroll) │  answer (scroll) │
      │  viz (optional)  │  viz (optional)  │
      │  retrieval       │  retrieval       │
      │  rubric          │  rubric          │
      └──────────────────┴──────────────────┘
      ─── Hybrid (full width) ─────────────────
    """
    inject_css()
    st.markdown(category_chip(result.get("category", "")),
                unsafe_allow_html=True)
    st.subheader(result.get("question", ""))

    if result.get("error"):
        st.error(f"Run error: {result['error']}")

    verdict = result.get("verdict")
    if verdict:
        st.info(f"📜 **Verdict** — {verdict}")

    winners = _winners(result)
    methods = result["methods"]

    # ── Two columns: Vector | Graph ──────────────────────────────────────
    vcol, gcol = st.columns(2, gap="medium")
    for col, (key, label, icon, color) in zip([vcol, gcol], METHODS[:2]):
        method = methods[key]
        total = method.get("total")
        total_str = "—" if not isinstance(total, int) else f"{total} / {MAX_TOTAL}"
        trophy = " 🏆" if key in winners else ""
        with col:
            st.markdown(
                f'<div style="border-top:3px solid {color};padding-top:6px;"></div>',
                unsafe_allow_html=True,
            )
            st.metric(label=f"{icon} {label}{trophy}", value=total_str)
            st.markdown("**Answer**")
            _render_answer_scrollable(method)
            # Evidence visualization injected here when running live
            if viz_fns and key in viz_fns:
                viz_fns[key]()
            _render_evidence(method)
            st.markdown("**Rubric**")
            _render_rubric(method, color)

    # ── Hybrid: full width below ─────────────────────────────────────────
    st.divider()
    key, label, icon, color = METHODS[2]
    method = methods[key]
    total = method.get("total")
    total_str = "—" if not isinstance(total, int) else f"{total} / {MAX_TOTAL}"
    trophy = " 🏆" if key in winners else ""
    st.markdown(
        f'<div style="border-top:3px solid {color};padding-top:6px;"></div>',
        unsafe_allow_html=True,
    )
    st.metric(label=f"{icon} {label}{trophy}", value=total_str)
    acol, rcol = st.columns([3, 1], gap="medium")
    with acol:
        st.markdown("**Answer**")
        _render_answer_scrollable(method)
        _render_evidence(method)
    with rcol:
        st.markdown("**Rubric**")
        _render_rubric(method, color)


def render_scoreboard(results: list[dict[str, Any]]) -> None:
    """Average totals + win counts across the given results."""
    inject_css()
    cols = st.columns(3, gap="medium")
    for col, (key, label, icon, color) in zip(cols, METHODS):
        totals = [r["methods"][key].get("total") for r in results]
        totals = [t for t in totals if isinstance(t, int)]
        wins = sum(1 for r in results if key in _winners(r))
        avg = f"{sum(totals)/len(totals):.1f} / {MAX_TOTAL}" if totals else "—"
        with col:
            st.markdown(
                f'<div style="border-top:3px solid {color};"></div>', unsafe_allow_html=True)
            st.metric(label=f"{icon} {label}", value=avg,
                      delta=f"{wins} wins", delta_color="off")


def render_overview_table(results: list[dict[str, Any]]) -> None:
    """Compact read-only table of every question and its three totals."""
    rows = []
    for r in results:
        m = r["methods"]
        rows.append(
            {
                "#": r.get("index"),
                "Category": r.get("category"),
                "Question": r.get("question"),
                "🔵 V": m["vector"].get("total"),
                "🟢 G": m["graph"].get("total"),
                "🟣 H": m["hybrid"].get("total"),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

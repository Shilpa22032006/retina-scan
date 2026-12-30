"""History page: table of past analyses from this session."""

from html import escape

import streamlit as st

import ui_helpers as ui


def _open_analyze():
    st.session_state["page"] = "Analyze"


def render():
    st.markdown(
        '<div class="rs-page-head"><div class="rs-h1">History</div>'
        '<div class="rs-sub">Past analyses from this session.</div></div>',
        unsafe_allow_html=True,
    )

    items = st.session_state.get("history", [])
    if not items:
        with st.container(key="history_empty"):
            st.markdown(
                '<div class="rs-empty-title">No analyses yet</div>'
                '<div class="rs-empty-text">Run an analysis and it will appear here '
                "with its image, stage and confidence.</div>",
                unsafe_allow_html=True,
            )
            st.button("Open Analyze", type="primary", key="history_go", on_click=_open_analyze)
        return

    rows = []
    for item in items:
        style = ui.stage_style(item["stage"])
        rows.append(
            "<tr>"
            '<td><img class="rs-thumb" src="%s" alt="Retinal image thumbnail"></td>'
            '<td><span class="rs-badge rs-badge-sm" style="background:%s;color:%s">'
            '<span class="rs-dot" style="background:%s"></span>%s</span></td>'
            '<td class="rs-num">%.1f%%</td>'
            '<td class="rs-time">%s</td>'
            "</tr>"
            % (
                item["thumb"],
                style["bg"],
                style["fg"],
                style["dot"],
                escape(item["stage"]),
                item["confidence"] * 100.0,
                escape(item["time"]),
            )
        )

    st.markdown(
        '<div class="rs-table-card"><table class="rs-table"><thead><tr>'
        "<th>Image</th><th>Stage</th><th>Confidence</th><th>Time</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>",
        unsafe_allow_html=True,
    )

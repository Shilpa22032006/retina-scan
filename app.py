"""RetinaScan: retinal image screening app (Streamlit).

Screening aid only. Not a medical diagnosis.

Run from the project folder with:
    streamlit run app.py
"""

import streamlit as st

import ui_helpers as ui
from views import about, analyze, history

st.set_page_config(
    page_title="RetinaScan",
    page_icon=":material/visibility:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Defaults for the navigation state.
st.session_state.setdefault("page", "Analyze")
st.session_state.setdefault("rail_open", False)

ui.inject_css(st.session_state["rail_open"])
ui.render_rail()

PAGES = {
    "Analyze": analyze.render,
    "History": history.render,
    "About": about.render,
}

PAGES[ui.current_page()]()

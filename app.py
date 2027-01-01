"""AI Knowledge Assistant - entry point.

Run with:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from components.sidebar import render_sidebar

st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📘", layout="wide")

css = (Path(__file__).parent / "assets" / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

PAGES = {
    st.Page("views/1_Dashboard.py", title="Dashboard", default=True): ":material/dashboard:",
    st.Page("views/2_AI_Assistant.py", title="AI Assistant"): ":material/smart_toy:",
    st.Page("views/3_Documents.py", title="Documents"): ":material/description:",
    st.Page("views/4_Analytics.py", title="Analytics"): ":material/monitoring:",
    st.Page("views/5_Settings.py", title="Settings"): ":material/settings:",
}

# The built-in menu is hidden so that the sidebar can show the logo above it.
page = st.navigation(list(PAGES), position="hidden")
render_sidebar(PAGES)
page.run()

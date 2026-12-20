"""Streamlit Community Cloud entrypoint. Run: streamlit run streamlit_app.py."""
import streamlit as st

from web.streamlit_bundle import build_html

notebook = st.query_params.get("page", "") == "notebook"

st.set_page_config(
    page_title="데이터 사이언스 노트북 · 곁" if notebook else "곁 — 모든 기다림에, 가족을",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded" if notebook else "collapsed",
)

if notebook:
    from web.science_notebook import render_notebook

    render_notebook()
    st.stop()

st.link_button("데이터 사이언스 노트북 ↗", "?page=notebook")

# Keep the website's own viewport for its responsive layout and accessible dialogs.
# Streamlit's toolbar remains available above the embedded application.
st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding: 3.5rem 0 0;
    max-width: 100%;
}
[data-testid="stIFrame"] {
    width: 100%;
    height: calc(100dvh - 7rem);
    border: 0;
}
</style>
""")

# Only trusted local HTML/JS is executed; query values are checked against sample IDs
# and JSON-escaped by build_html. Uploaded CSV stays inside the browser.
st.iframe(
    build_html(st.context.url, st.query_params.get("animal", "")),
    height=900,
    tab_index=0,
)

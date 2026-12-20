"""Streamlit Community Cloud entrypoint. Run: streamlit run streamlit_app.py."""
import streamlit as st

from web.streamlit_bundle import build_html

if st.query_params.get("page", "") == "prognosis":
    # v2: intake-time outcome prognosis (discrete-time competing-risks model).
    # The page lists synthetic animals only; see v2/README.md.
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "v2" / "app" / "app.py"), run_name="__main__")
    st.stop()

notebook = st.query_params.get("page", "") == "notebook"

st.set_page_config(
    page_title="데이터 사이언스 노트북 · 곁" if notebook else "곁 — 모든 기다림에, 가족을",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="auto" if notebook else "collapsed",
)

if notebook:
    from web.science_notebook import render_notebook

    render_notebook()
    st.stop()

_links = st.columns([1, 1, 4])
_links[0].link_button("데이터 사이언스 노트북 ↗", "?page=notebook")
_links[1].link_button("입소 시점 결과 전망 ↗", "?page=prognosis")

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

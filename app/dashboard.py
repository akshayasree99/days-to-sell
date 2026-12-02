"""Multipage, read-only Streamlit console."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(
    page_title="Synthetic Retention Console",
    page_icon="🚘",
    layout="wide",
)
st.info("Synthetic demonstration data; model estimates, not guarantees.")

pages = [
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/stalled_queue.py", title="Stalled Units Queue"),
    st.Page("views/unit_diagnosis.py", title="Unit Diagnosis"),
    st.Page("views/model_health.py", title="Model Health & Trust"),
]
navigation = st.navigation(pages)
navigation.run()

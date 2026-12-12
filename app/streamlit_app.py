"""gridcast dashboard (ADR-0012): the live track and the backtest, read from the Hub archive.

Run locally:  uv run --extra dashboard streamlit run app/streamlit_app.py
Streamlit Community Cloud: entrypoint app/streamlit_app.py, dependencies app/requirements.txt.
Config (env): GRIDCAST_STORE (default hf:SathapanaC/fr-grid-archive),
GRIDCAST_MODEL_CARD (default hf:SathapanaC/fr-grid-model, for the production version),
GRIDCAST_DASHBOARD_NOW (optional UTC time to read the archive as of; tests and replays).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

try:
    import gridcast  # noqa: F401 - installed in the project's own environment
except ImportError:  # Community Cloud installs app/requirements.txt only: use the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

st.set_page_config(page_title="gridcast: French load, day-ahead", layout="wide")
page = st.navigation(
    [
        st.Page("views/live.py", title="Live track", default=True),
        st.Page("views/backtest.py", title="Backtest 2024-2026"),
    ]
)
page.run()

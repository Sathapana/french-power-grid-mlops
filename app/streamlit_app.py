"""gridcast dashboard (ADR-0012): the live track and the backtest, read from the Hub archive.

Run locally:  uv run --extra dashboard streamlit run app/streamlit_app.py
Streamlit Community Cloud: entrypoint app/streamlit_app.py, dependencies app/requirements.txt.
Config (env): GRIDCAST_STORE (default hf:SathapanaC/fr-grid-archive),
GRIDCAST_MODEL_CARD (default hf:SathapanaC/fr-grid-model, for the production version),
GRIDCAST_DASHBOARD_NOW (optional UTC time to read the archive as of; tests and replays).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

try:
    import gridcast  # noqa: F401 - installed in the project's own environment
except ImportError:  # Community Cloud installs app/requirements.txt only: use the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def drop_stale_gridcast() -> None:
    """Forget gridcast's modules if a source file changed since they were imported.

    Community Cloud keeps one process across git pulls, and Streamlit reloads only the
    modules under app/. Without this, a page from the new commit would run against the old
    gridcast in memory. The next import then reads the new files.
    """
    pkg = sys.modules.get("gridcast")
    if pkg is None:
        return
    since = getattr(pkg, "IMPORTED_AT", 0.0)  # absent: imported before this check existed
    ours = [n for n in sys.modules if n == "gridcast" or n.startswith("gridcast.")]
    for name in ours:
        path = getattr(sys.modules[name], "__file__", None)
        if path and os.path.exists(path) and os.path.getmtime(path) > since:
            for n in ours:
                sys.modules.pop(n, None)
            return


drop_stale_gridcast()

st.set_page_config(
    page_title="gridcast: French Power Grid Forecasting & MLOps",
    page_icon=":material/bolt:",
    layout="wide",
)

REPO_URL = "https://github.com/Sathapana/french-power-grid-mlops"
ARCHIVE_URL = "https://huggingface.co/datasets/SathapanaC/fr-grid-archive"
MODEL_URL = "https://huggingface.co/SathapanaC/fr-grid-model"
SPACE_URL = "https://sathapanac-gridcast.static.hf.space"

page = st.navigation(
    {
        "Overview": [
            st.Page(
                "views/abstract.py",
                title="Abstract & Overview",
                icon=":material/home:",
                default=True,
            ),
        ],
        "Dashboard": [
            st.Page("views/live.py", title="Live Track", icon=":material/monitoring:"),
            st.Page("views/backtest.py", title="Backtest 2024-2026", icon=":material/history:"),
        ],
        "Technical Deep Dive": [
            st.Page(
                "views/methodology.py",
                title="Methodology & Architecture",
                icon=":material/architecture:",
            ),
            st.Page(
                "views/state_of_art.py",
                title="State of the Art & References",
                icon=":material/menu_book:",
            ),
        ],
    }
)

with st.sidebar:
    st.markdown("### ⚡ gridcast")
    st.caption(
        "Day-ahead probabilistic electricity demand forecasting and anomaly detection "
        "for France and its 12 mainland regions."
    )
    st.caption(
        f"[GitHub]({REPO_URL}) · [HF Archive]({ARCHIVE_URL}) · "
        f"[Model Card]({MODEL_URL}) · [Static Space]({SPACE_URL})"
    )
    st.divider()

page.run()

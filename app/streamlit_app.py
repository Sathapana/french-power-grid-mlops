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

st.set_page_config(page_title="gridcast: French load, day-ahead", layout="wide")
page = st.navigation(
    [
        st.Page("views/live.py", title="Live track", default=True),
        st.Page("views/backtest.py", title="Backtest 2024-2026"),
    ]
)
page.run()

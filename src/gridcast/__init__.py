"""gridcast: French power grid warehouse, day-ahead forecasting and anomaly service."""

import time as _time

__version__ = "0.1.0"
# When this package was imported: a long-lived process (the Streamlit app) compares it with
# the source files' mtimes to notice a git pull underneath it (app/streamlit_app.py).
IMPORTED_AT = _time.time()

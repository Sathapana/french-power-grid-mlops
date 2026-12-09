"""Seasonal-naive baseline: the same local wall-clock slot one week earlier.

The other two baselines need no code here. The calendar band (q05/q50/q95 per region,
month, day type and slot over the 3 prior years) and RTE's own day-ahead forecast are
already columns of ``marts.mart_baselines``; the backtest reads them from there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = pd.Timedelta(days=7)


@dataclass(frozen=True)
class Persistence168h:
    name = "persistence_168h"

    def params(self) -> dict:
        return {}

    def point(self, history: pd.Series, targets: pd.DatetimeIndex) -> np.ndarray:
        # Local labels minus 7 days: same wall-clock time, so DST weeks line up.
        return history.reindex(targets - WEEK).to_numpy(dtype=float)

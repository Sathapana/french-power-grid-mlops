"""90% bands from a model's own recent relative errors (rolling split conformal).

For an issue at D-1 12:00, the calibration set is the model's forecasts for the
``window_days`` days that ended before the issue time: days D-1-window .. D-2. Day D-1
is excluded because its actuals are not complete at noon on D-1.

Errors are relative, r = (y - q50) / q50, because national load doubles between summer
and winter and an absolute band would be too wide in July and too narrow in January.
Then q05 = q50 * (1 + Q_0.05(r)) and q95 = q50 * (1 + Q_0.95(r)).

The live issuer has no history of its own forecasts yet, so it uses the quantiles frozen
into the model card at export time (the last ``window_days`` of the backtest). Online
recalibration (ACI) is a Level 3 item.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LO, HI = 0.05, 0.95


@dataclass(frozen=True)
class RelativeBand:
    lo: float
    hi: float
    n: int

    def apply(self, q50: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q50 = np.asarray(q50, dtype=float)
        return q50 * (1 + self.lo), q50 * (1 + self.hi)


def fit_band(y: np.ndarray, q50: np.ndarray, min_n: int = 48 * 7) -> RelativeBand | None:
    """Empirical 5%/95% relative-error quantiles; None if too few points."""
    y, q50 = np.asarray(y, float), np.asarray(q50, float)
    ok = np.isfinite(y) & np.isfinite(q50) & (q50 > 0)
    if ok.sum() < min_n:
        return None
    r = (y[ok] - q50[ok]) / q50[ok]
    return RelativeBand(float(np.quantile(r, LO)), float(np.quantile(r, HI)), int(ok.sum()))


def rolling_bands(
    points: pd.DataFrame, window_days: int = 28
) -> dict[pd.Timestamp, RelativeBand | None]:
    """Band for every target date, fitted on that model's previous ``window_days`` days.

    ``points`` has one row per slot with ``target_date``, ``y`` and ``q50`` for one model.
    """
    by_day = {d: g for d, g in points.groupby("target_date")}
    out: dict[pd.Timestamp, RelativeBand | None] = {}
    for d in sorted(by_day):
        lo_day = d - pd.Timedelta(days=window_days + 1)
        hi_day = d - pd.Timedelta(days=2)
        cal = [g for k, g in by_day.items() if lo_day <= k <= hi_day]
        out[d] = (
            fit_band(
                np.concatenate([g["y"].to_numpy() for g in cal]),
                np.concatenate([g["q50"].to_numpy() for g in cal]),
            )
            if cal
            else None
        )
    return out

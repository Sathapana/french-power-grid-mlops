"""Conformalized quantile regression (CQR) on a rolling window, per region (ADR-0010).

The LightGBM q05/q95 cover only 75-80% out of sample: quantile boosters fit the training
years, and the scoring years are noisier (forecast weather instead of observed, new demand
levels). CQR (Romano, Patterson & Candès, 2019) widens or narrows each raw interval by the
quantile of its own recent misses, which restores coverage without touching q50.

Asymmetric, relative version. For one region and target date D, the calibration set is that
region's slots of days D-1-window .. D-2 (D-1's actuals are not complete at the issue time,
as in ``intervals.rolling_bands``). Misses are relative to q50, so one window spans a cold and
a mild week without mixing their MW scales:

    s_lo = (q05 - y) / q50        s_hi = (y - q95) / q50
    c_lo = Q_{0.95}(s_lo)         c_hi = Q_{0.95}(s_hi)      (finite-sample corrected)
    q05' = q05 - c_lo * q50       q95' = q95 + c_hi * q50

Each side gets half the miss budget (5%), so a biased model is fixed on the side it misses.
A negative c narrows the interval when the raw quantiles were too wide.

MAPIE implements the same split-conformal step, but not rolling windows by date; this is the
same arithmetic in a few lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TAIL = 0.05  # miss budget per side for the 90% band


@dataclass(frozen=True)
class CQR:
    """Corrections for one region, as fractions of q50."""

    c_lo: float
    c_hi: float
    n: int

    def apply(self, q05, q50, q95) -> tuple[np.ndarray, np.ndarray]:
        q05, q50, q95 = (np.asarray(x, dtype=float) for x in (q05, q50, q95))
        lo = np.minimum(q05 - self.c_lo * q50, q50)
        hi = np.maximum(q95 + self.c_hi * q50, q50)
        return lo, hi


def _level(n: int, tail: float = TAIL) -> float:
    """Finite-sample conformal level ceil((n+1)(1-tail))/n, capped at 1."""
    return min(1.0, np.ceil((n + 1) * (1 - tail)) / n)


def fit_cqr(y, q05, q50, q95, min_n: int = 48 * 7) -> CQR | None:
    y, q05, q50, q95 = (np.asarray(x, dtype=float) for x in (y, q05, q50, q95))
    ok = np.isfinite(y) & np.isfinite(q05) & np.isfinite(q95) & np.isfinite(q50) & (q50 > 0)
    n = int(ok.sum())
    if n < min_n:
        return None
    s_lo = (q05[ok] - y[ok]) / q50[ok]
    s_hi = (y[ok] - q95[ok]) / q50[ok]
    lvl = _level(n)
    return CQR(float(np.quantile(s_lo, lvl)), float(np.quantile(s_hi, lvl)), n)


def rolling_cqr(points: pd.DataFrame, window_days: int = 28) -> pd.DataFrame:
    """Calibrated q05/q95 for every row, each region fitted on its own previous days.

    ``points``: one model, columns region_code, target_date, y, q05, q50, q95. Returns a
    copy with q05/q95 replaced (NaN where the window is too short) and the raw ones kept as
    q05_raw/q95_raw.
    """
    out = []
    for _, g in points.groupby("region_code", sort=False):
        g = g.sort_values("ts_utc").copy()
        days = g["target_date"].to_numpy()
        uniq = np.unique(days)
        cols = {c: g[c].to_numpy(float) for c in ("y", "q05", "q50", "q95")}
        lo_new = np.full(len(g), np.nan)
        hi_new = np.full(len(g), np.nan)
        for d in uniq:
            first = d - np.timedelta64(window_days + 1, "D")
            last = d - np.timedelta64(2, "D")
            cal = (days >= first) & (days <= last)
            fit = fit_cqr(*(cols[c][cal] for c in ("y", "q05", "q50", "q95")))
            if fit is None:
                continue
            tgt = days == d
            lo_new[tgt], hi_new[tgt] = fit.apply(
                cols["q05"][tgt], cols["q50"][tgt], cols["q95"][tgt]
            )
        g["q05_raw"], g["q95_raw"] = g["q05"], g["q95"]
        g["q05"], g["q95"] = lo_new, hi_new
        out.append(g)
    return pd.concat(out, ignore_index=True)


def fit_cqr_by_region(points: pd.DataFrame, window_days: int = 28) -> dict[str, CQR]:
    """Corrections frozen from each region's last ``window_days`` days (model export)."""
    last = points["target_date"].max()
    cal = points[points["target_date"] > last - pd.Timedelta(days=window_days)]
    out = {}
    for reg, g in cal.groupby("region_code"):
        fit = fit_cqr(g["y"], g["q05"], g["q50"], g["q95"])
        if fit is not None:
            out[str(reg)] = fit
    return out

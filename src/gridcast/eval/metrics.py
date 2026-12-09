"""Point and probabilistic scores for 30-min day-ahead forecasts (all in MW unless noted).

NaNs are ignored pairwise, so a point-only model (RTE) still gets MAE and MAPE while its
interval scores come back NaN.
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.10  # 90% central band: q05..q95


def _arr(*xs):
    return [np.asarray(x, dtype=float) for x in xs]


def mae(y, q50) -> float:
    y, q50 = _arr(y, q50)
    return float(np.nanmean(np.abs(y - q50)))


def mape(y, q50) -> float:
    """Mean absolute percentage error, in percent."""
    y, q50 = _arr(y, q50)
    return float(np.nanmean(np.abs(y - q50) / np.abs(y)) * 100)


def pinball(y, q, tau: float) -> float:
    y, q = _arr(y, q)
    d = y - q
    return float(np.nanmean(np.maximum(tau * d, (tau - 1) * d)))


def mean_pinball(y, q05, q50, q95) -> float:
    """Average pinball loss over the three issued quantiles."""
    return float(np.mean([pinball(y, q05, 0.05), pinball(y, q50, 0.5), pinball(y, q95, 0.95)]))


def coverage(y, lo, hi) -> float:
    """Share of slots inside [lo, hi], as a fraction."""
    y, lo, hi = _arr(y, lo, hi)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else float("nan")


def winkler(y, lo, hi, alpha: float = ALPHA) -> float:
    """Winkler interval score: width plus 2/alpha times any miss."""
    y, lo, hi = _arr(y, lo, hi)
    score = (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return float(np.nanmean(score))


def summarize(y, q05, q50, q95) -> dict[str, float]:
    return {
        "mae_mw": mae(y, q50),
        "mape_pct": mape(y, q50),
        "pinball_mw": mean_pinball(y, q05, q50, q95),
        "coverage90": coverage(y, q05, q95),
        "winkler90_mw": winkler(y, q05, q95),
    }

"""Point and probabilistic scores for 30-min day-ahead forecasts (all in MW unless noted).

NaNs are ignored pairwise, so a point-only model (RTE) still gets MAE and MAPE while its
interval scores come back NaN.
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.10  # 90% central band: q05..q95


def _arr(*xs):
    return [np.asarray(x, dtype=float) for x in xs]


def _safe_nanmean(arr: np.ndarray) -> float:
    ok = np.isfinite(arr)
    return float(np.mean(arr[ok])) if ok.any() else float("nan")


def mae(y, q50) -> float:
    y, q50 = _arr(y, q50)
    return _safe_nanmean(np.abs(y - q50))


def rmse(y, q50) -> float:
    y, q50 = _arr(y, q50)
    val = _safe_nanmean((y - q50) ** 2)
    return float(np.sqrt(val)) if np.isfinite(val) else float("nan")


def bias(y, q50) -> float:
    """Mean error (q50 - y) in MW; positive means over-forecasting."""
    y, q50 = _arr(y, q50)
    return _safe_nanmean(q50 - y)


def mape(y, q50) -> float:
    """Mean absolute percentage error, in percent."""
    y, q50 = _arr(y, q50)
    ok = np.isfinite(y) & np.isfinite(q50) & (np.abs(y) > 0)
    return (
        float(np.mean(np.abs(y[ok] - q50[ok]) / np.abs(y[ok])) * 100) if ok.any() else float("nan")
    )


def pinball(y, q, tau: float) -> float:
    y, q = _arr(y, q)
    d = y - q
    return _safe_nanmean(np.maximum(tau * d, (tau - 1) * d))


def mean_pinball(y, q05, q50, q95) -> float:
    """Average pinball loss over the three issued quantiles."""
    vals = [pinball(y, q05, 0.05), pinball(y, q50, 0.5), pinball(y, q95, 0.95)]
    return float(np.mean(vals)) if all(np.isfinite(vals)) else float("nan")


def coverage(y, lo, hi) -> float:
    """Share of slots inside [lo, hi], as a fraction."""
    y, lo, hi = _arr(y, lo, hi)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else float("nan")


def below_rate(y, lo) -> float:
    y, lo = _arr(y, lo)
    ok = np.isfinite(y) & np.isfinite(lo)
    return float(np.mean(y[ok] < lo[ok])) if ok.any() else float("nan")


def above_rate(y, hi) -> float:
    y, hi = _arr(y, hi)
    ok = np.isfinite(y) & np.isfinite(hi)
    return float(np.mean(y[ok] > hi[ok])) if ok.any() else float("nan")


def winkler(y, lo, hi, alpha: float = ALPHA) -> float:
    """Winkler interval score: width plus 2/alpha times any miss."""
    y, lo, hi = _arr(y, lo, hi)
    score = (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return _safe_nanmean(score)


def summarize(y, q05, q50, q95) -> dict[str, float]:
    return {
        "mae_mw": mae(y, q50),
        "rmse_mw": rmse(y, q50),
        "bias_mw": bias(y, q50),
        "mape_pct": mape(y, q50),
        "pinball_mw": mean_pinball(y, q05, q50, q95),
        "coverage90": coverage(y, q05, q95),
        "below_q05": below_rate(y, q05),
        "above_q95": above_rate(y, q95),
        "winkler90_mw": winkler(y, q05, q95),
    }

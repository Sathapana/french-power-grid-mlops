import numpy as np
import pandas as pd
import pytest

from gridcast.models.conformal import CQR, fit_cqr, rolling_cqr
from gridcast.models.reconcile import (
    projection,
    reconcile_frame,
    rolling_reconcile,
    shrunk_covariance,
    summing_matrix,
    weight_matrix,
)

BOTTOM = ["11", "24", "27"]


def test_cqr_restores_coverage_of_too_narrow_quantiles():
    rng = np.random.default_rng(0)
    q50 = np.full(20_000, 1000.0)
    y = q50 + rng.normal(0, 50, q50.size)
    q05, q95 = q50 - 30, q50 + 30  # far too narrow: ~45% coverage
    fit = fit_cqr(y[:10_000], q05[:10_000], q50[:10_000], q95[:10_000])
    lo, hi = fit.apply(q05[10_000:], q50[10_000:], q95[10_000:])
    cov = np.mean((y[10_000:] >= lo) & (y[10_000:] <= hi))
    assert 0.88 < cov < 0.92
    assert fit.c_lo > 0 and fit.c_hi > 0


def test_cqr_never_puts_the_band_on_the_wrong_side_of_q50():
    lo, hi = CQR(-0.5, -0.5, 1).apply([90.0], [100.0], [110.0])
    assert lo[0] <= 100 <= hi[0]


def _points(days=70, regions=("FR", *BOTTOM), seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=days * 48, freq="30min", tz="UTC")
    frames = []
    for k, r in enumerate(regions):
        base = 1000.0 * (k + 1)
        frames.append(
            pd.DataFrame(
                {
                    "region_code": r,
                    "ts_utc": ts,
                    "target_date": ts.tz_localize(None).normalize(),
                    "q50": base,
                    "q05": base * 0.97,
                    "q95": base * 1.03,
                    "y": base + rng.normal(0, 0.03 * base, len(ts)),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    bottom = df[df["region_code"] != "FR"].groupby("ts_utc")["y"].sum()
    df.loc[df["region_code"] == "FR", "y"] = bottom.to_numpy()
    return df


def test_rolling_cqr_never_reads_the_target_day():
    pts = _points()
    day = pts["target_date"].max()
    a = rolling_cqr(pts, 28)
    poisoned = pts.copy()
    poisoned.loc[poisoned["target_date"] >= day - pd.Timedelta(days=1), "y"] *= 3
    b = rolling_cqr(poisoned, 28)
    sel = a["target_date"] == day
    pd.testing.assert_series_equal(
        a.loc[sel, "q95"].reset_index(drop=True), b.loc[sel, "q95"].reset_index(drop=True)
    )


def test_shrunk_covariance_keeps_variances_and_stays_positive_definite():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 13)) @ rng.normal(size=(13, 13))
    w = shrunk_covariance(x)
    np.testing.assert_allclose(np.diag(w), x.var(axis=0, ddof=1))
    assert np.linalg.eigvalsh(w).min() > 0


@pytest.mark.parametrize("method", ["ols", "wls", "mint"])
def test_reconciled_forecasts_add_up(method):
    pts = _points()
    pts.loc[pts["region_code"] == "FR", ["q05", "q50", "q95"]] += 500  # incoherent base
    out = rolling_reconcile(pts, BOTTOM, method, 28)
    w = out.pivot_table(index="ts_utc", columns="region_code", values="q50")
    np.testing.assert_allclose(w["FR"], w[BOTTOM].sum(axis=1), rtol=1e-9)
    assert (out["q05"] <= out["q50"]).all() and (out["q50"] <= out["q95"]).all()


def test_coherent_base_forecasts_are_left_alone():
    pts = _points()
    pts.loc[pts["region_code"] == "FR", "q50"] = 9000.0  # = 2000 + 3000 + 4000
    resid = np.random.default_rng(2).normal(size=(500, 4))
    P = projection(weight_matrix(resid, "mint"), summing_matrix(BOTTOM))
    day = pts[pts["target_date"] == pts["target_date"].max()]
    out = reconcile_frame(day, P, BOTTOM)
    np.testing.assert_allclose(
        out.sort_values(["region_code", "ts_utc"])["q50"],
        day.sort_values(["region_code", "ts_utc"])["q50"],
    )


def test_tracking_replay_matches_the_issuer_rule():
    """track_bands (backtest) and tracking_offsets (issuer) are the same recursion."""
    from gridcast.models.conformal import BandTracking, apply_offsets, track_bands, tracking_offsets

    rng = np.random.default_rng(3)
    days = pd.date_range("2026-01-01", periods=20)
    ts = pd.date_range("2026-01-01", periods=20 * 48, freq="30min", tz="UTC")
    pts = pd.DataFrame(
        {
            "region_code": "FR",
            "ts_utc": ts,
            "target_date": np.repeat(days, 48),
            "y": 100 + rng.normal(0, 8, len(ts)),
            "q05": 90.0,
            "q50": 100.0,
            "q95": 110.0,
        }
    )
    cfg = BandTracking(eta=0.05)
    replay = track_bands(pts, cfg)
    issued = []
    for d in days:
        hist = pd.concat(issued) if issued else pd.DataFrame(columns=pts.columns)
        off = tracking_offsets(hist, d, cfg).get("FR", (0.0, 0.0, 0))
        day = pts[pts["target_date"] == d].copy()
        day["q05"], day["q95"] = apply_offsets(day["q05"], day["q50"], day["q95"], *off[:2])
        issued.append(day)
    live = pd.concat(issued)
    np.testing.assert_allclose(replay["q05"], live["q05"])
    np.testing.assert_allclose(replay["q95"], live["q95"])
    assert not np.allclose(replay["q95"], 110.0)  # it moved

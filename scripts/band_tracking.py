"""Frozen vs rolling vs online-tracked conformal bands on the LightGBM backtest (ADR-0013).

    uv run python scripts/band_tracking.py [data/backtest/<id>]

Rebuilds the WLS-reconciled base forecasts from the backtest's ``lgbm_global`` points, then
compares, from 2024-04-01 (after the first 56-day calibration):

- rolling: CQR refitted every day on D-57..D-2 (the backtest's ``lgbm_wls_cqr``);
- frozen per quarter: CQR fitted at each quarterly refit and kept for the quarter;
- frozen once: fitted on 2024-02/03 and never refitted (the served card, if never retrained);
- each of these with online tracking (``conformal.track_bands``) for several step sizes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from gridcast import features as F
from gridcast.jobs import latest_backtest
from gridcast.models.conformal import BandTracking, fit_cqr, rolling_cqr, track_bands
from gridcast.models.reconcile import rolling_reconcile

START = pd.Timestamp("2024-04-01")
WINDOW = 56


def frozen(rec: pd.DataFrame, starts: list[pd.Timestamp]) -> pd.DataFrame:
    out = []
    for _, g in rec.groupby("region_code"):
        for i, r in enumerate(starts):
            end = (
                starts[i + 1]
                if i + 1 < len(starts)
                else g["target_date"].max() + pd.Timedelta(days=1)
            )
            cal = g[
                g["target_date"].between(
                    r - pd.Timedelta(days=WINDOW + 1), r - pd.Timedelta(days=2)
                )
            ]
            fit = fit_cqr(cal["y"], cal["q05"], cal["q50"], cal["q95"])
            tgt = g[(g["target_date"] >= r) & (g["target_date"] < end)].copy()
            if fit is None or tgt.empty:
                continue
            tgt["q05"], tgt["q95"] = fit.apply(tgt["q05"], tgt["q50"], tgt["q95"])
            out.append(tgt)
    return pd.concat(out, ignore_index=True)


def score(x: pd.DataFrame) -> dict:
    x = x[x["target_date"] >= START]
    inside = (x["y"] >= x["q05"]) & (x["y"] <= x["q95"])
    width = x["q95"] - x["q05"]
    winkler = width + 20 * ((x["q05"] - x["y"]).clip(lower=0) + (x["y"] - x["q95"]).clip(lower=0))
    fr = x["region_code"] == "FR"
    month = x["target_date"].dt.to_period("M")
    by_region_month = inside.groupby([x["region_code"], month]).mean()
    fr_month = inside[fr].groupby(month[fr]).mean()
    return {
        "coverage": inside.mean(),
        "winter (DJF)": inside[x["target_date"].dt.month.isin([12, 1, 2])].mean(),
        "FR worst month": fr_month.min(),
        "FR monthly sd": fr_month.std(),
        "region-months < 0.80": (by_region_month < 0.80).mean(),
        "FR width MW": width[fr].mean(),
        "FR Winkler MW": winkler[fr].mean(),
    }


def main() -> None:
    bt = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_backtest(kind="gbm")
    pts = pd.read_parquet(bt / "points_regional.parquet")
    base = pts[pts["model"] == "lgbm_global"].drop(columns="model")
    rec = rolling_reconcile(base, F.REGIONS[1:], "wls", WINDOW).dropna(
        subset=["y", "q05", "q50", "q95"]
    )
    quarters = list(pd.date_range("2024-02-01", rec["target_date"].max(), freq="3MS"))
    variants = {
        "rolling": rolling_cqr(rec, WINDOW).dropna(subset=["q05"]),
        "frozen per quarter": frozen(rec, quarters),
        "frozen once": frozen(rec, [START]),
    }
    rows = {}
    for name, v in variants.items():
        rows[name] = score(v)
        for eta in (0.01, 0.02, 0.03, 0.05):
            rows[f"{name} + tracking eta={eta}"] = score(track_bands(v, BandTracking(eta=eta)))
    table = pd.DataFrame(rows).T
    with pd.option_context(
        "display.width", 250, "display.max_columns", None, "display.float_format", "{:,.3f}".format
    ):
        print(f"backtest {bt.name}, scored from {START.date()}")
        print(table)


if __name__ == "__main__":
    main()

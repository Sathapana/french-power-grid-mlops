"""Drift checks split by weather regime (ADR-0015).

A model's live error can grow for two reasons. One is that the inputs moved: a colder
December than any in training, or a new demand level. The other is that the model got worse
on inputs like those it knew. Pooled together, the two are confused: a cold spell raises the
error of any model. Splitting by weather regime separates them:

- **Regime:** "cold" when a series' forecast daily mean temperature is below ``COLD_C``,
  "mild" otherwise, per series and day.
- **Covariate drift ("novelty"):** the share of live values outside the 1-99% range the
  reference saw in the same season, per feature (``NOVELTY_ALERT``). The regime mix
  (share of cold series-days) is reported against the same season of the reference.
- **Degradation:** within a regime, the live relative error (MAPE of q50) against the
  reference's in the same regime and season (``ERROR_RATIO_ALERT``). Retraining is
  recommended only on degradation. Pooled coverage below ``COVERAGE_FLOOR`` is reported:
  it follows covariate drift too, and band tracking (ADR-0013) answers it first.

Thresholds come from replaying every 28-day window of the backtest (every 14 days,
2024-04 .. 2026-11) against the rest of it (ADR-0015):

- **Error ratio:** at most 1.42 in any regime and window, so 1.5 is beyond anything an
  ordinary month produced.
- **Novelty:** about 2% by construction. It went above 10% only in the November 2025 cold
  onset and the July 2026 heat.
- **Pooled coverage:** below 0.80 once, in that same cold onset.
- **PSI:** a 28-day window against a 3-year seasonal reference had a median of 0.44-0.5.
  The usual 0.25 alarm would ring every week, so PSI is not used.

The reference is the served model's backtest (honest forecast weather), one slot in four,
written next to the card as ``reference.parquet``. It is compared with the same season:
reference days within ``SEASON_DAYS`` of the live days' day-of-year. December is judged
against Decembers, not against the whole year.

Evidently was the plan's tool for this. Version 0.7.23 does not import under pandas 3.1
(it uses ``pandas.core.dtypes.common.infer_dtype_from_object``, which pandas removed), and
its presets do not split by regime or score the model's errors.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from gridcast.issue import REGIONAL_REVISIONS, REVISIONS, issued_history
from gridcast.live_features import as_of_load
from gridcast.store import Store, read_parquet, read_parquet_tree
from gridcast.timegrid import PARIS

FEATURES = [
    "temp",
    "temp_day_mean",
    "temp_minus_lag_168h",
    "lag_48h_r",
    "lag_168h_r",
    "lag_336h_r",
]
COLD_C = 10.0
SEASON_DAYS = 21
NOVELTY_ALERT = 0.10
ERROR_RATIO_ALERT = 1.5
COVERAGE_FLOOR = 0.80
MIN_SERIES_DAYS = 26  # e.g. 2 days x 13 series in one regime before it is judged
LIVE_DAYS = 28
REFERENCE = "reference.parquet"
COLUMNS = ["region_code", "ts_utc", "target_date", *FEATURES, "y", "q05", "q50", "q95"]


def regime(temp_day_mean) -> np.ndarray:
    t = np.asarray(temp_day_mean, dtype=float)
    return np.where(np.isnan(t), "unknown", np.where(t < COLD_C, "cold", "mild"))


def build_reference(mart: pd.DataFrame, points: pd.DataFrame, every: int = 4) -> pd.DataFrame:
    """Backtest rows of the served model with their forecast-weather features."""
    from gridcast import features as F

    feats = F.build_features(mart, "fc")
    rows = pd.concat([mart[["region_code", "ts_utc"]], feats[FEATURES]], axis=1)
    rows = rows[(feats["slot_of_day"] % every == 0).to_numpy()]
    pts = points[["region_code", "ts_utc", "target_date", "y", "q05", "q50", "q95"]]
    out = pts.merge(rows, on=["region_code", "ts_utc"], how="inner")
    out = out[COLUMNS].copy()
    for c in [*FEATURES, "y", "q05", "q50", "q95"]:
        out[c] = out[c].astype("float32")
    return out.reset_index(drop=True)


def live_frame(
    store: Store, version: str, now: pd.Timestamp, days: int = LIVE_DAYS
) -> pd.DataFrame:
    """Issued rows of ``version`` over the last ``days`` with their features and actuals."""
    last = now.tz_convert(PARIS).date() - timedelta(days=1)
    fc = issued_history(store, version, last, days)
    if fc.empty:
        return pd.DataFrame(columns=COLUMNS)
    first = last - timedelta(days=days)
    feats = []
    for p in store.list("features/"):
        parts = p.split("/")
        if len(parts) == 3 and parts[2].startswith(f"{version}__"):
            d = pd.Timestamp(parts[1].removeprefix("date=")).date()
            if first <= d <= last:
                feats.append(p)
    latest = {}
    for p in sorted(feats):
        latest[p.split("/")[1]] = p  # stamps sort in time order: the last one wins
    frames = [read_parquet(store, p) for p in latest.values()]
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    f = pd.concat(frames, ignore_index=True)[["region_code", "ts_utc", *FEATURES]]
    revisions = pd.concat(
        [read_parquet_tree(store, REVISIONS), read_parquet_tree(store, REGIONAL_REVISIONS)],
        ignore_index=True,
    )
    actual = as_of_load(revisions, now).rename(columns={"consumption_mw": "y"})
    out = fc.merge(f, on=["region_code", "ts_utc"]).merge(
        actual, on=["region_code", "ts_utc"], how="left"
    )
    return out[COLUMNS]


def seasonal(ref: pd.DataFrame, live: pd.DataFrame, days: int = SEASON_DAYS) -> pd.DataFrame:
    """Reference rows within ``days`` (circular day-of-year) of any live day."""
    live_doy = np.unique(pd.DatetimeIndex(live["target_date"]).dayofyear)
    ref_doy = pd.DatetimeIndex(ref["target_date"]).dayofyear.to_numpy()
    dist = np.abs(ref_doy[:, None] - live_doy[None, :])
    dist = np.minimum(dist, 366 - dist).min(axis=1)
    return ref[dist <= days]


def novelty(ref, cur) -> float:
    """Share of ``cur`` outside the 1-99% range of ``ref``."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < 100 or len(cur) == 0:
        return float("nan")
    lo, hi = np.quantile(ref, [0.01, 0.99])
    return float(((cur < lo) | (cur > hi)).mean())


def _errors(x: pd.DataFrame) -> dict:
    x = x.dropna(subset=["y", "q50"])
    if x.empty:
        return {"mape_pct": float("nan"), "coverage90": float("nan")}
    inside = (x["y"] >= x["q05"]) & (x["y"] <= x["q95"])
    return {
        "mape_pct": float(((x["y"] - x["q50"]).abs() / x["y"]).mean() * 100),
        "coverage90": float(inside.mean()),
    }


def compare(ref: pd.DataFrame, live: pd.DataFrame) -> dict:
    ref = seasonal(ref, live)
    ref = ref.assign(regime=regime(ref["temp_day_mean"]))
    live = live.assign(regime=regime(live["temp_day_mean"]))

    def series_days(x: pd.DataFrame) -> pd.Series:
        return x.drop_duplicates(["regime", "region_code", "target_date"]).groupby("regime").size()

    live_days, ref_days = series_days(live), series_days(ref)
    out = {
        "live_days": int(live["target_date"].nunique()),
        "reference_rows": len(ref),
        "novelty": {f: novelty(ref[f], live[f]) for f in FEATURES},
        "pooled": _errors(live),
        "regimes": {},
    }
    out["covariate_drift"] = [
        f"{f}: {v:.0%} of live values outside the season's 1-99% range"
        for f, v in out["novelty"].items()
        if np.isfinite(v) and v > NOVELTY_ALERT
    ]
    out["degradation"] = []
    for name in ("cold", "mild"):
        n = int(live_days.get(name, 0))
        lr, rr = live[live["regime"] == name], ref[ref["regime"] == name]
        entry = {
            "live_series_days": n,
            "live_share": n / max(int(live_days.sum()), 1),
            "reference_share": int(ref_days.get(name, 0)) / max(int(ref_days.sum()), 1),
            "live": _errors(lr),
            "reference": _errors(rr),
            "judged": n >= MIN_SERIES_DAYS and len(rr) > 0,
        }
        ratio = entry["live"]["mape_pct"] / entry["reference"]["mape_pct"]
        entry["error_ratio"] = float(ratio) if np.isfinite(ratio) else float("nan")
        if entry["judged"] and entry["error_ratio"] > ERROR_RATIO_ALERT:
            out["degradation"].append(
                f"{name}: MAPE {entry['live']['mape_pct']:.2f}% vs "
                f"{entry['reference']['mape_pct']:.2f}% in the reference "
                f"(x{entry['error_ratio']:.2f})"
            )
        out["regimes"][name] = entry
    cov = out["pooled"]["coverage90"]
    out["under_coverage"] = bool(np.isfinite(cov) and cov < COVERAGE_FLOOR)
    out["retrain_recommended"] = bool(out["degradation"])
    return out

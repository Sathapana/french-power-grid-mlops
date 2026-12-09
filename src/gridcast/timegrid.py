"""Issue times, target slots and the wall-clock grid the forecasters work on.

Electricity demand follows Paris wall-clock time, not UTC: the morning ramp starts at
07:00 local in winter and in summer. So models see a *local* 30-min grid (naive Paris
timestamps, exactly 48 slots per day) and results are mapped back to UTC at the end.

DST rules, matching what eCO2mix actually publishes (docs/research/data-audit.md):
- spring day: 02:00 and 02:30 local do not exist, so the day has 46 target slots;
- autumn day: eCO2mix omits the first 02:00-02:45 (CEST) pass, so the 48 local labels
  map to the second (CET) occurrence and the day has 48 target slots.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

PARIS = "Europe/Paris"
SLOT = pd.Timedelta(minutes=30)
ISSUE_HOUR = 12  # D-1 12:00 Europe/Paris (ADR-0004)


def issue_time(target: date) -> pd.Timestamp:
    """UTC issue time of the forecast for Paris date ``target``: D-1 12:00 Paris."""
    day_before = pd.Timestamp(target - timedelta(days=1))
    return (day_before + pd.Timedelta(hours=ISSUE_HOUR)).tz_localize(PARIS).tz_convert("UTC")


def target_slots(target: date) -> pd.DataFrame:
    """Local labels and UTC instants of the slots of Paris date ``target``.

    Returns columns ``ts_paris`` (naive local) and ``ts_utc``; 46 rows on the spring DST
    day, 48 otherwise.
    """
    local = pd.date_range(pd.Timestamp(target), periods=48, freq=SLOT)
    # ambiguous=False -> standard time (the CET pass that eCO2mix publishes);
    # nonexistent -> NaT, then dropped.
    aware = local.tz_localize(PARIS, ambiguous=np.zeros(len(local), bool), nonexistent="NaT")
    out = pd.DataFrame({"ts_paris": local, "ts_utc": aware.tz_convert("UTC")})
    return out.dropna(subset=["ts_utc"]).reset_index(drop=True)


def half_hours(series: pd.Series) -> pd.Series:
    """Keep the :00 and :30 instants of a UTC-indexed series (tr is 15-min)."""
    idx = pd.DatetimeIndex(series.index)
    return series[(idx.minute % 30 == 0) & (idx.second == 0)]


def to_local_grid(series_utc: pd.Series, max_interp_slots: int = 6) -> pd.Series:
    """UTC-indexed half-hourly series -> regular local wall-clock 30-min grid.

    Duplicate local labels (autumn DST) keep the later, standard-time value. Short gaps
    (<= ``max_interp_slots``) are interpolated in time; longer gaps take the value one
    week earlier, then anything left is interpolated. Callers must truncate the series at
    the issue time *before* calling this, so no gap fill can see the future.
    """
    s = half_hours(series_utc.dropna().astype(float).sort_index())
    if s.empty:
        return s
    local = s.copy()
    local.index = pd.DatetimeIndex(s.index).tz_convert(PARIS).tz_localize(None)
    local = local[~local.index.duplicated(keep="last")]
    grid = pd.date_range(local.index.min(), local.index.max(), freq=SLOT)
    out = local.reindex(grid)
    out = out.interpolate(method="time", limit=max_interp_slots, limit_area="inside")
    if out.isna().any():
        week = out.shift(freq=pd.Timedelta(days=7)).reindex(grid)
        out = out.fillna(week).interpolate(method="time", limit_area="inside")
    return out.dropna()

"""Public holidays as Sundays: the one calendar effect the Level 1 forecaster handles.

On 15 Aug 2025 (a Friday) MSTL alone over-forecast daytime load by 4-5 GW: it had no idea
the day was a holiday. The fix is model-agnostic and lives around the forecaster:

1. Clean the training history: each holiday's slots are replaced by the same local slot
   7 days earlier (14 if that was a holiday too), so holidays stop leaking into the
   weekly seasonality.
2. Reshape the forecast of a holiday falling Monday-Saturday towards a Sunday profile:
   each slot's q50 is multiplied by 1 + SHRINK * (r - 1), where r is the median ratio of
   Sunday load to that weekday's load at the same local slot over the last 4 weeks.

Why SHRINK = 0.8: over the 96 Monday-Saturday holidays of 2015-2026, daily load was a
median 0.889 x the same weekday one week earlier, while the Sunday of that week was
0.861 x. Holidays are Sunday-like but about 3% busier; 1 + 0.8 * (0.861 - 1) = 0.889.
Christmas is the exception (0.824, below Sunday) and bridge days ("ponts") are not
modelled; both wait for the Level 2 feature model.

Calendar: the dbt seed fetched from calendrier.api.gouv.fr (`gridcast fetch-holidays`).
"""

from __future__ import annotations

import os
from datetime import date
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

SEED = Path(__file__).resolve().parents[2] / "dbt" / "seeds" / "french_public_holidays.csv"
WEEK = pd.Timedelta(days=7)
SHRINK = 0.8


@cache
def public_holidays() -> frozenset[date]:
    path = Path(os.environ.get("GRIDCAST_HOLIDAYS_CSV", SEED))
    df = pd.read_csv(path, parse_dates=["holiday_date"])
    return frozenset(df["holiday_date"].dt.date)


def clean_history(local: pd.Series, holidays: frozenset[date]) -> pd.Series:
    """Replace holiday slots by the same slot one (or two) weeks earlier."""
    if not holidays:
        return local
    days = pd.DatetimeIndex(local.index).normalize()
    is_hol = np.isin(days.date, list(holidays))
    if not is_hol.any():
        return local
    out = local.copy()
    for lag in (WEEK, 2 * WEEK):
        src_days = (days - lag).date
        src_ok = ~np.isin(src_days, list(holidays))
        todo = is_hol & src_ok
        vals = local.reindex(local.index - lag).to_numpy()
        fill = todo & np.isfinite(vals)
        out[fill] = vals[fill]
        is_hol = is_hol & ~fill
    return out


def sunday_ratio(local: pd.Series, target: date, weeks: int = 4) -> pd.Series | None:
    """Median Sunday / weekday-of-target load ratio per local slot (index: slot labels)."""
    wd = pd.Timestamp(target).day_of_week  # Monday 0 .. Sunday 6
    if wd == 6:
        return None
    idx = pd.DatetimeIndex(local.index)
    frame = pd.DataFrame({"y": local.to_numpy(), "day": idx.normalize(), "slot": idx.time})
    recent = frame[frame["day"] >= idx.max().normalize() - pd.Timedelta(weeks=weeks)]
    wide = recent.pivot_table(index="day", columns="slot", values="y")
    sundays = wide[wide.index.day_of_week == 6]
    same = wide[wide.index.day_of_week == wd]
    if sundays.empty or same.empty:
        return None
    return (sundays.median() / same.median()).dropna()


def holiday_adjust(
    q50: np.ndarray, targets: pd.DatetimeIndex, local: pd.Series, target: date
) -> np.ndarray:
    ratio = sunday_ratio(local, target)
    if ratio is None:
        return q50
    r = pd.Series(targets.time).map(ratio).fillna(1.0).to_numpy()
    factor = 1 + SHRINK * (r - 1)
    return np.asarray(q50, float) * factor

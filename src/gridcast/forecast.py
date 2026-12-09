"""One day-ahead forecast: the single code path for backtests, golden replays and live
issuance, so what is evaluated is exactly what is served.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from gridcast.holidays import clean_history, holiday_adjust, public_holidays
from gridcast.models.intervals import RelativeBand
from gridcast.timegrid import issue_time, target_slots, to_local_grid

HISTORY_DAYS = 70  # MSTL trains on 8 weeks; 10 leaves room for gap filling


def as_of_series(
    revisions: pd.DataFrame, t0: pd.Timestamp, column: str = "consommation"
) -> pd.Series:
    """Latest value of ``column`` per ts_utc among revision rows ingested at or before t0.

    Pandas twin of the dbt ``as_of`` macro, for the GitHub Actions issuer, which has the
    Hub archive but no warehouse. Non-positive values are upstream sentinels -> dropped.
    """
    known = revisions[revisions["ingested_at_utc"] <= t0]
    known = known.sort_values(["ts_utc", "ingested_at_utc"]).drop_duplicates("ts_utc", keep="last")
    s = known.set_index("ts_utc")[column].astype(float)
    return s[s > 0].sort_index()


def forecast_day(
    model,
    history_utc: pd.Series,
    target: date,
    t0: pd.Timestamp | None = None,
    band: RelativeBand | None = None,
    holidays: frozenset[date] | None = None,
) -> pd.DataFrame:
    """Forecast the slots of Paris date ``target`` from values strictly before ``t0``.

    ``history_utc`` is indexed by UTC instants. Anything at or after the issue time is
    discarded here, before gap filling, so no forecast can see the future. Public holidays
    (default: the dbt seed calendar; pass ``frozenset()`` to disable) are cleaned out of
    the history and forecast with a Sunday profile (``gridcast.holidays``). Returns one row
    per target slot: ts_utc, ts_paris, q50 (and q05/q95 when ``band`` is given), plus the
    issue time and the last observed instant.
    """
    t0 = issue_time(target) if t0 is None else t0
    hols = public_holidays() if holidays is None else holidays
    idx = pd.DatetimeIndex(history_utc.index)
    known = history_utc[(idx < t0) & (idx >= t0 - pd.Timedelta(days=HISTORY_DAYS))]
    if known.dropna().empty:
        raise ValueError(f"no history before {t0} for target {target}")
    slots = target_slots(target)
    targets = pd.DatetimeIndex(slots["ts_paris"])
    local = clean_history(to_local_grid(known), hols)
    q50 = model.point(local, targets)
    if target in hols:
        q50 = holiday_adjust(q50, targets, local, target)
    out = slots.assign(
        target_date=pd.Timestamp(target),
        q50=q50,
        issue_at_utc=t0,
        data_as_of_utc=known.dropna().index.max(),
    )
    if band is not None:
        out["q05"], out["q95"] = band.apply(out["q50"].to_numpy())
    return out

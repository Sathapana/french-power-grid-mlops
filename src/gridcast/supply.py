"""Supply-mix detector: unexplained drops in French nuclear output (ADR-0014).

The plan asked for a robust z-score per fuel against a calendar baseline. The data rejects
it: outages, modulation and dispatch move every fuel's output by as much as a strike does.
On 19 Jan 2023, the first national strike day, nuclear fell by 5 GW over 6 h, yet its z-score
against same-weekday history was -1.9, while about 20 ordinary days a year scored below -3.

What does separate the strike is a model of what nuclear *should* produce:

    nuclear(t) ~ a + b * availability(t) + c * residual_demand(t) + d * saturday + e * sunday

- ``availability``: the highest output of the 7 days that end 24 h before t, a proxy for
  the reactors online.
- ``residual_demand``: consumption - wind - solar, which nuclear modulates to.

It is refitted on the 28 days before each week (``REFIT_DAYS``). The 6-hour mean of the
residual, divided by its robust scale over the previous 56 days, is the score.

- **When it is scored:** weekdays only, outside public holidays and 24 Dec - 2 Jan. On those
  days nuclear modulates deeply for market reasons, and every false alarm of the 2022-2026
  replay fell on one of them.
- **Results on 1,223 weekdays (Feb 2022 - Dec 2026):** a score of -5 flags only 19 Jan 2023.
  ``K`` = 4.5 flags 1.3 days a year: the strike, its second day, and a few others still to
  be labelled.
- **Fuels left out:** thermal, hydro and exchanges. Their strike-day scores do not separate
  from ordinary days (ADR-0014).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from gridcast.holidays import public_holidays
from gridcast.timegrid import PARIS

KIND = "supply_nuclear"
VERSION = "supply-nuclear-v1"
K = 4.5
WINDOW_SLOTS = 12  # 6 h
FIT_DAYS = 28
REFIT_DAYS = 1  # daily: the score must not depend on where history starts
AVAIL_SLOTS = 7 * 48
SCALE_DAYS = 56
NEEDED_DAYS = 130  # fit 28 d + availability 7 d + 56 d of weekday scale, with margin
# The live job scores on a year of history, not NEEDED_DAYS: the 56-day scale skips
# unscored days (24 Dec - 2 Jan, holidays), and a short history leaves early January's
# scale half-filled (ADR-0014, correction). Consolidated history comes first:
HISTORY = "history/national_supply.parquet"  # seed: COLUMNS, from the warehouse
CONSOLIDATED = "consolidated/national_cons_def/"  # months archived by `gridcast reconcile`
HISTORY_DAYS = 400
COLUMNS = ["ts_utc", "consumption_mw", "nuclear_mw", "wind_mw", "solar_mw"]
TR_NAMES = {
    "consommation": "consumption_mw",
    "nucleaire": "nuclear_mw",
    "eolien": "wind_mw",
    "solaire": "solar_mw",
}


@dataclass(frozen=True)
class SupplyAlert:
    ts_utc: pd.Timestamp
    z: float
    residual_mw: float
    actual_mw: float
    expected_mw: float

    @property
    def severity(self) -> float:
        return -self.z / K

    @property
    def detail(self) -> str:
        return f"nuclear {-self.residual_mw / 1000:.1f} GW below expected over 6 h (z {self.z:.1f})"


def eligible(day: pd.Timestamp, holidays: frozenset[date]) -> bool:
    d = pd.Timestamp(day)
    season = (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 2)
    return d.day_of_week < 5 and d.date() not in holidays and not season


def prepare(grid: pd.DataFrame) -> pd.DataFrame:
    """Half-hourly national rows (``COLUMNS``) -> model inputs, in time order."""
    x = grid[COLUMNS].dropna(subset=["nuclear_mw", "consumption_mw"]).copy()
    x["ts_utc"] = pd.to_datetime(x["ts_utc"], utc=True)
    x = x[x["ts_utc"].dt.minute % 30 == 0]
    x = x.drop_duplicates("ts_utc").sort_values("ts_utc").reset_index(drop=True)
    local = x["ts_utc"].dt.tz_convert(PARIS)
    x["paris_date"] = local.dt.tz_localize(None).dt.normalize()
    hol = public_holidays()
    sunday = (local.dt.day_of_week == 6) | x["paris_date"].dt.date.isin(hol)
    x["sun"] = sunday.astype(float)
    x["sat"] = (local.dt.day_of_week == 5).astype(float)
    x["rd"] = x["consumption_mw"] - x["wind_mw"].fillna(0) - x["solar_mw"].fillna(0)
    if len(x):
        full = pd.date_range(x["ts_utc"].min(), x["ts_utc"].max(), freq="30min", tz="UTC")
        nuc = x.set_index("ts_utc")["nuclear_mw"].reindex(full)
        avail = nuc.shift(48).rolling(AVAIL_SLOTS, min_periods=AVAIL_SLOTS // 2).max()
        x["avail"] = avail.reindex(x["ts_utc"]).to_numpy()
    else:
        x["avail"] = pd.Series(dtype=float)
    return x


def _design(x: pd.DataFrame) -> np.ndarray:
    return np.c_[np.ones(len(x)), x["avail"], x["rd"], x["sun"], x["sat"]]


def scores(x: pd.DataFrame, first: pd.Timestamp | None = None) -> pd.DataFrame:
    """Expected output, residual, its 6 h mean and z for every row from ``first`` on.

    The fit for a block of ``REFIT_DAYS`` days uses only the ``FIT_DAYS`` before it.
    """
    days = x["paris_date"]
    start = days.min() + pd.Timedelta(days=FIT_DAYS + 7) if first is None else pd.Timestamp(first)
    expected = pd.Series(np.nan, index=x.index)
    block = start
    while block <= days.max():
        end = block + pd.Timedelta(days=REFIT_DAYS)
        tr = x[(days < block) & (days >= block - pd.Timedelta(days=FIT_DAYS))].dropna(
            subset=["avail", "rd"]
        )
        te = x[(days >= block) & (days < end)].dropna(subset=["avail", "rd"])
        if len(tr) >= 48 * 14 and len(te):
            beta = np.linalg.lstsq(_design(tr), tr["nuclear_mw"].to_numpy(), rcond=None)[0]
            expected[te.index] = _design(te) @ beta
        block = end
    out = x[["ts_utc", "paris_date", "nuclear_mw"]].assign(expected_mw=expected)
    out["residual_mw"] = out["nuclear_mw"] - out["expected_mw"]
    # Only eligible days' slots enter the 6 h mean and its scale: a window that reaches back
    # into Sunday night's modulation would otherwise flag Monday 00:00.
    hol = public_holidays()
    ok = out["paris_date"].map({d: eligible(d, hol) for d in out["paris_date"].unique()})
    if len(out):
        full = pd.date_range(out["ts_utc"].min(), out["ts_utc"].max(), freq="30min", tz="UTC")
        res_grid = (
            out.set_index("ts_utc")["residual_mw"]
            .where(pd.Series(ok.to_numpy(), index=out["ts_utc"]))
            .reindex(full)
        )
        s_grid = res_grid.rolling(WINDOW_SLOTS, min_periods=WINDOW_SLOTS).mean()
        n = SCALE_DAYS * 48
        centre = s_grid.rolling(n, min_periods=n // 4).median()
        scale_grid = (
            1.4826 * (s_grid - centre).abs().shift(48).rolling(n, min_periods=n // 4).median()
        )
        s = pd.Series(s_grid.reindex(out["ts_utc"]).to_numpy(), index=out.index)
        scale = pd.Series(scale_grid.reindex(out["ts_utc"]).to_numpy(), index=out.index)
    else:
        s = pd.Series(dtype=float, index=out.index)
        scale = pd.Series(dtype=float, index=out.index)
    valid_scale = scale.where(np.isfinite(scale) & (scale > 0))
    out["mean6h_mw"] = s
    out["z"] = s / valid_scale
    return out


def detect(grid: pd.DataFrame, days: list[date] | None = None) -> list[SupplyAlert]:
    """At most one alert per eligible Paris day: its first slot with z <= -K."""
    sc = scores(prepare(grid))
    hol = public_holidays()
    if days is not None:
        sc = sc[sc["paris_date"].dt.date.isin(set(days))]
    found = []
    for day, g in sc.groupby("paris_date"):
        if not eligible(day, hol):
            continue
        hit = g[g["z"] <= -K]
        if hit.empty:
            continue
        r = hit.iloc[0]
        found.append(
            SupplyAlert(
                ts_utc=r["ts_utc"],
                z=float(g["z"].min()),
                residual_mw=float(g["mean6h_mw"].min()),
                actual_mw=float(r["nuclear_mw"]),
                expected_mw=float(r["expected_mw"]),
            )
        )
    return found


def latest_values(revisions: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """National tr revisions -> the latest value of each slot known at ``now`` (``COLUMNS``)."""
    r = revisions[revisions["ingested_at_utc"] <= now]
    if "region_code" in r:
        r = r[r["region_code"] == "FR"]
    r = r.sort_values(["ts_utc", "ingested_at_utc"]).drop_duplicates("ts_utc", keep="last")
    return r.rename(columns=TR_NAMES).reindex(columns=COLUMNS)


def with_history(
    live: pd.DataFrame, history: list[pd.DataFrame], now: pd.Timestamp
) -> pd.DataFrame:
    """``live`` (``COLUMNS``, from tr) behind consolidated ``history`` frames.

    Each history frame is either ``COLUMNS`` (the seed) or a normalized cons-def export
    (French column names). For a slot in several, the first frame listed wins, then tr.
    Only the last ``HISTORY_DAYS`` before ``now`` are kept.
    """
    frames = []
    for h in history:
        if h is None or h.empty:
            continue
        h = h.rename(columns=TR_NAMES)
        if "region_code" in h:
            h = h[h["region_code"] == "FR"]
        frames.append(h.reindex(columns=COLUMNS))
    frames.append(live.reindex(columns=COLUMNS))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["nuclear_mw"])
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    out = out.drop_duplicates("ts_utc", keep="first")
    out = out[(out["ts_utc"] > now - pd.Timedelta(days=HISTORY_DAYS)) & (out["ts_utc"] <= now)]
    return out.sort_values("ts_utc").reset_index(drop=True)

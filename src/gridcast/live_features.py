"""Rebuild ``mart_grid_features`` rows at issue time, from the Hub archive (ADR-0010).

The issuer runs in GitHub Actions, where there is no warehouse. It rebuilds the columns the
LightGBM features need for every region and slot of D, with the same rules as dbt:

- load: the tr revision log *as of t0* (honest track), half-hour instants only, values
  <= 0 dropped (``canonical_measures``);
- lags: point-in-time lookups at ts - 48/168/336 h (``mart_grid_features``);
- scale: mean of the region's values with ts - 9 d <= t <= ts - 2 d (the RANGE window);
- weather: one station per region, France the population-weighted mean when at least 10 of
  12 stations report; :30 slots the mean of the surrounding hours (``int_weather_*``);
- temperature observations come from Météo-France (filtered to before t0), the forecast from
  the newest Open-Meteo snapshot taken at or before t0.

``tests/test_live_features.py`` checks these rules against the dbt mart on a fixture.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from gridcast.features import MART_COLUMNS, REGIONS
from gridcast.timegrid import PARIS, target_slots

FR = "FR"
MIN_STATIONS_FR = 10
HISTORY_DAYS = 8  # rows before D that the temperature lags read (D-7 and D-2)
LOAD_DAYS = 16  # lag_336h and the D-9 end of the scale window, plus a margin


def as_of_load(revisions: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """(region_code, ts_utc, consumption_mw): latest value ingested at or before t0."""
    known = revisions[revisions["ingested_at_utc"] <= t0]
    ts = pd.DatetimeIndex(known["ts_utc"])
    known = known[(ts.minute % 30 == 0) & (ts.second == 0)]
    known = known.sort_values(["region_code", "ts_utc", "ingested_at_utc"])
    known = known.drop_duplicates(["region_code", "ts_utc"], keep="last")
    out = known[["region_code", "ts_utc"]].copy()
    out["consumption_mw"] = known["consommation"].astype(float)
    out = out[out["consumption_mw"] > 0]
    return out[out["ts_utc"] < t0].reset_index(drop=True)


def weather_grid(hourly: pd.DataFrame, stations: pd.DataFrame, column: str = "temp_c"):
    """Hourly per-station values -> 30-min per region and France.

    ``hourly``: station_id, ts_utc, ``column``. Returns region_code, ts_utc, value.
    """
    st = stations[["station_id", "region_code", "population_k"]].astype(
        {"station_id": str, "region_code": str}
    )
    h = hourly[["station_id", "ts_utc", column]].astype({"station_id": str})
    h = h.merge(st, on="station_id", how="inner").dropna(subset=[column])
    regional = h[["region_code", "ts_utc", column]]
    h = h.assign(w=h["population_k"] * h[column])
    fr = h.groupby("ts_utc").agg(n=(column, "size"), w=("w", "sum"), pop=("population_k", "sum"))
    fr = fr[fr["n"] >= MIN_STATIONS_FR]
    fr = pd.DataFrame(
        {"region_code": FR, "ts_utc": fr.index, column: (fr["w"] / fr["pop"]).to_numpy()}
    )
    hourly_all = pd.concat([regional, fr], ignore_index=True)
    nxt = hourly_all.assign(ts_utc=hourly_all["ts_utc"] - pd.Timedelta(hours=1))
    half = hourly_all.merge(nxt, on=["region_code", "ts_utc"], suffixes=("", "_next"))
    half = pd.DataFrame(
        {
            "region_code": half["region_code"],
            "ts_utc": half["ts_utc"] + pd.Timedelta(minutes=30),
            column: (half[column] + half[f"{column}_next"]) / 2,
        }
    )
    out = pd.concat([hourly_all, half], ignore_index=True)
    return out.rename(columns={column: "value"}).sort_values(["region_code", "ts_utc"])


def _dst(day: date) -> str | None:
    start = pd.Timestamp(day).tz_localize(PARIS)
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(PARIS)
    hours = (end - start).total_seconds() / 3600
    return {23: "spring", 25: "autumn"}.get(round(hours))


def slot_frame(first: date, last: date) -> pd.DataFrame:
    """Every target slot of Paris dates first..last (46/48 per day, eCO2mix's DST rules)."""
    days = pd.date_range(first, last, freq="D").date
    parts = [
        target_slots(d).assign(paris_date=pd.Timestamp(d), dst_transition=_dst(d)) for d in days
    ]
    out = pd.concat(parts, ignore_index=True)
    out["ts_utc"] = out["ts_utc"].astype("datetime64[us, UTC]")
    out["slot_of_day"] = out["ts_paris"].dt.hour * 2 + out["ts_paris"].dt.minute // 30
    out["iso_dow"] = out["paris_date"].dt.day_of_week + 1
    return out


def _lookup(load: pd.DataFrame, keys: pd.DataFrame, shift: pd.Timedelta) -> np.ndarray:
    s = load.set_index(["region_code", "ts_utc"])["consumption_mw"]
    idx = pd.MultiIndex.from_arrays([keys["region_code"], keys["ts_utc"] - shift])
    return s.reindex(idx).to_numpy()


def _scale(load: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
    """mean(consumption) over [ts - 9 d, ts - 2 d], per region, as dbt's RANGE window."""
    out = np.full(len(keys), np.nan)
    by_region = {
        r: (pd.DatetimeIndex(g["ts_utc"]).as_unit("ns").asi8, np.round(g["consumption_mw"].values))
        for r, g in load.sort_values("ts_utc").groupby("region_code")
    }
    lo_ns, hi_ns = pd.Timedelta(days=9).value, pd.Timedelta(days=2).value
    for i, (reg, ts) in enumerate(zip(keys["region_code"], keys["ts_utc"], strict=True)):
        if reg not in by_region:
            continue
        t, v = by_region[reg]
        a = np.searchsorted(t, ts.value - lo_ns, side="left")
        b = np.searchsorted(t, ts.value - hi_ns, side="right")
        if b > a:
            out[i] = v[a:b].mean()
    return out


def mart_rows(
    load: pd.DataFrame,
    temp_obs: pd.DataFrame,
    temp_fc: pd.DataFrame,
    target: date,
    regions: list[str] = REGIONS,
) -> pd.DataFrame:
    """Mart-shaped rows for days D-8..D and every region; the caller keeps D's rows.

    ``load``: region_code, ts_utc, consumption_mw (already as of t0). ``temp_obs`` and
    ``temp_fc``: region_code, ts_utc, value (``weather_grid``), observations already cut
    at t0. History rows carry the observed temperatures that the lagged features read.
    """
    slots = slot_frame(target - timedelta(days=HISTORY_DAYS), target)
    rows = pd.concat([slots.assign(region_code=r) for r in regions], ignore_index=True)
    rows["consumption_mw"] = _lookup(load, rows, pd.Timedelta(0))
    for h in (48, 168, 336):
        rows[f"lag_{h}h_mw"] = _lookup(load, rows, pd.Timedelta(hours=h))
    is_target = rows["paris_date"] == pd.Timestamp(target)
    rows["mean_d9_to_d2_mw"] = np.nan
    rows.loc[is_target, "mean_d9_to_d2_mw"] = _scale(load, rows[is_target])
    for col, src in (("temp_obs_c", temp_obs), ("temp_fc_c", temp_fc)):
        s = src.set_index(["region_code", "ts_utc"])["value"]
        keys = pd.MultiIndex.from_arrays([rows["region_code"], rows["ts_utc"]])
        rows[col] = s.reindex(keys).to_numpy()
    rows["day_type"] = None
    rows["rte_forecast_d1_mw"] = np.nan
    return rows[MART_COLUMNS].reset_index(drop=True)


def snapshot_paths_before(paths: list[str], t0: pd.Timestamp, max_age: pd.Timedelta) -> list[str]:
    """Weather snapshot files stamped in (t0 - max_age, t0], newest first."""
    ok = []
    for p in paths:
        stamp = pd.Timestamp(p.rsplit("/", 1)[-1].removesuffix(".parquet"))
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp
        if t0 - max_age < stamp <= t0:
            ok.append((stamp, p))
    return [p for _, p in sorted(ok, reverse=True)]

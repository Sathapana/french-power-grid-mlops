"""Day-ahead features for the gradient-boosted models (ADR-0009).

Rows come from ``marts.mart_grid_features`` (one per region and 30-min slot). Everything here
is known at the slot's issue time (D-1 12:00 Paris), with one deliberate switch:

- ``weather="obs"``: temperature features from Météo-France observations. Training only.
- ``weather="fc"``: from the forecast an issue could really have used (``temp_fc_c``,
  ADR-0008). Scoring and serving.

Lagged temperatures (168 h, daily mean of D-2) are always observations: they are in the past
at issue time.

**Scale-free target.** Regions range from 1 GW to 12 GW and France reaches 90 GW, so one model
for all of them learns the ratio ``y / scale`` where ``scale`` is the mean load of days D-9 to
D-2 (``mean_d9_to_d2_mw``). Load lags enter as ratios too. Predictions are multiplied back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridcast.holidays import public_holidays

MART_COLUMNS = [
    "region_code",
    "ts_utc",
    "ts_paris",
    "paris_date",
    "slot_of_day",
    "iso_dow",
    "day_type",
    "dst_transition",
    "consumption_mw",
    "lag_48h_mw",
    "lag_168h_mw",
    "lag_336h_mw",
    "mean_d9_to_d2_mw",
    "load_d1_morning_mw",
    "temp_obs_c",
    "temp_fc_c",
    "wind_obs_ms",
    "wind_fc_ms",
    "rte_forecast_d1_mw",
]
REGIONS = ["FR", "11", "24", "27", "28", "32", "44", "52", "53", "75", "76", "84", "93"]
FEATURES = [
    "region",
    "slot_of_day",
    "iso_dow",
    "is_holiday",
    "is_bridge",
    "xmas_day",
    "doy_sin",
    "doy_cos",
    "dst_day",
    "lag_48h_r",
    "lag_168h_r",
    "lag_336h_r",
    "temp",
    "temp_day_mean",
    "temp_lag_168h",
    "temp_mean_d2",
    "temp_minus_lag_168h",
    "load_d1_morning_r",
    "hdd",
    "temp_d1_morning",
    "temp_mean_d3",
    "wind_ms",
    "solar_elev_sin",
]
CATEGORICAL = ["region"]


def load_mart(dsn: str, start: str = "2020-01-01") -> pd.DataFrame:
    import psycopg

    cols = ", ".join(MART_COLUMNS)
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            f"select {cols} from marts.mart_grid_features where paris_date >= %s "  # noqa: S608
            "order by region_code, ts_utc",
            (start,),
        )
        df = pd.DataFrame(cur.fetchall(), columns=MART_COLUMNS)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df["ts_paris"] = pd.to_datetime(df["ts_paris"])
    df["paris_date"] = pd.to_datetime(df["paris_date"])
    num = [c for c in MART_COLUMNS if c.endswith(("_mw", "_c", "_ms"))]
    df[num] = df[num].astype(float)
    return df


def _solar_elev_sin(ts_utc: pd.Series) -> np.ndarray:
    """Sine of solar elevation at central France (46.6°N, 2.2°E) from UTC timestamps."""
    ts = pd.DatetimeIndex(ts_utc).tz_convert("UTC")
    doy = ts.day_of_year.to_numpy(dtype=float)
    utc_hour = ts.hour.to_numpy(dtype=float) + ts.minute.to_numpy(dtype=float) / 60.0
    lat = np.deg2rad(46.6)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (doy - 81.0) / 365.25)
    hour_angle = np.deg2rad(15.0 * (utc_hour + 2.2 / 15.0 - 12.0))
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)


def _bridge_days(holidays: set) -> set:
    """Pont: a Monday before a Tuesday holiday, or a Friday after a Thursday holiday."""
    out = set()
    for h in holidays:
        h = pd.Timestamp(h)
        if h.day_of_week == 1:
            out.add(h - pd.Timedelta(days=1))
        elif h.day_of_week == 3:
            out.add(h + pd.Timedelta(days=1))
    return out


def calendar(df: pd.DataFrame) -> pd.DataFrame:
    days = df["paris_date"]
    hol = {pd.Timestamp(d) for d in public_holidays()}
    out = pd.DataFrame(index=df.index)
    out["region"] = pd.Categorical(df["region_code"], categories=REGIONS)
    out["slot_of_day"] = df["slot_of_day"].astype(int)
    out["iso_dow"] = df["iso_dow"].astype(int)
    out["is_holiday"] = days.isin(hol).astype(int)
    out["is_bridge"] = days.isin(_bridge_days(hol)).astype(int)
    # Christmas week: 0 on 24 Dec .. 8 on 1 Jan, -1 otherwise (demand drops well beyond
    # the two statutory holidays).
    md = days.dt.month * 100 + days.dt.day
    xmas = np.where(md >= 1224, days.dt.day - 24, np.where(md == 101, 8, -1))
    out["xmas_day"] = xmas.astype(int)
    doy = days.dt.day_of_year.to_numpy()
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dst_day"] = df["dst_transition"].notna().astype(int) * np.where(
        df["dst_transition"].astype("string").str.contains("spring", na=False), 1, 2
    )
    return out


def build_features(df: pd.DataFrame, weather: str) -> pd.DataFrame:
    """Feature frame aligned with ``df`` (same index). ``weather`` is "obs" or "fc"."""
    if weather not in ("obs", "fc"):
        raise ValueError("weather must be 'obs' or 'fc'")
    out = calendar(df)
    scale = df["mean_d9_to_d2_mw"]
    for lag in ("48h", "168h", "336h"):
        out[f"lag_{lag}_r"] = df[f"lag_{lag}_mw"] / scale

    temp = df["temp_obs_c"] if weather == "obs" else df["temp_fc_c"]
    out["temp"] = temp
    out["temp_day_mean"] = temp.groupby([df["region_code"], df["paris_date"]]).transform("mean")

    ordered = df.sort_values("ts_utc")
    obs_paris = ordered.drop_duplicates(["region_code", "ts_paris"], keep="last").set_index(
        ["region_code", "ts_paris"]
    )["temp_obs_c"]
    obs_utc = ordered.set_index(["region_code", "ts_utc"])["temp_obs_c"]

    t_lag = df["ts_paris"] - pd.Timedelta(days=7)
    step = pd.Timedelta(minutes=30)
    p_exact = pd.Series(
        obs_paris.reindex(pd.MultiIndex.from_arrays([df["region_code"], t_lag])).to_numpy(),
        index=df.index,
        dtype=float,
    )
    p_lo = obs_paris.reindex(
        pd.MultiIndex.from_arrays([df["region_code"], t_lag - step])
    ).to_numpy()
    p_hi = obs_paris.reindex(
        pd.MultiIndex.from_arrays([df["region_code"], t_lag + step])
    ).to_numpy()
    p_interp = pd.Series((p_lo + p_hi) / 2.0, index=df.index, dtype=float)
    u_exact = pd.Series(
        obs_utc.reindex(
            pd.MultiIndex.from_arrays([df["region_code"], df["ts_utc"] - pd.Timedelta(hours=168)])
        ).to_numpy(),
        index=df.index,
        dtype=float,
    )
    out["temp_lag_168h"] = p_exact.combine_first(p_interp).combine_first(u_exact).to_numpy()
    daily = df.groupby(["region_code", "paris_date"])["temp_obs_c"].mean()
    d2_key = pd.MultiIndex.from_arrays([df["region_code"], df["paris_date"] - pd.Timedelta(days=2)])
    out["temp_mean_d2"] = daily.reindex(d2_key).to_numpy()
    out["temp_minus_lag_168h"] = out["temp"] - out["temp_lag_168h"]

    d1_morning_mw = (
        df["load_d1_morning_mw"].astype(float)
        if "load_d1_morning_mw" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    out["load_d1_morning_r"] = d1_morning_mw / scale
    out["hdd"] = np.maximum(15.0 - temp, 0.0)
    # Strictly < 14 (00:00..06:30 Paris): slot 23 (11:30) interpolates 12:00 (t0) and
    # Météo-France data.gouv.fr refreshes around 06:45 UTC (~07:45/08:45 Paris).
    morning_obs = (
        df[df["slot_of_day"].astype(int) < 14]
        .groupby(["region_code", "paris_date"])["temp_obs_c"]
        .mean()
    )
    d1_key = pd.MultiIndex.from_arrays([df["region_code"], df["paris_date"] - pd.Timedelta(days=1)])
    out["temp_d1_morning"] = morning_obs.reindex(d1_key).to_numpy()
    d3_key = pd.MultiIndex.from_arrays([df["region_code"], df["paris_date"] - pd.Timedelta(days=3)])
    out["temp_mean_d3"] = daily.reindex(d3_key).to_numpy()
    wind_col = "wind_obs_ms" if weather == "obs" else "wind_fc_ms"
    out["wind_ms"] = (
        df[wind_col].astype(float)
        if wind_col in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    out["solar_elev_sin"] = _solar_elev_sin(df["ts_utc"])
    return out[FEATURES]


def target_ratio(df: pd.DataFrame) -> pd.Series:
    return df["consumption_mw"] / df["mean_d9_to_d2_mw"]

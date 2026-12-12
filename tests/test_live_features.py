from datetime import date

import numpy as np
import pandas as pd
import pytest

from gridcast import features as F
from gridcast import live_features as L
from gridcast.ingest.weather import stations

T0 = pd.Timestamp("2026-12-11 11:00", tz="UTC")


def test_as_of_load_takes_latest_known_half_hours_before_t0():
    rev = pd.DataFrame(
        {
            "region_code": ["11", "11", "11", "11", "11"],
            "ts_utc": pd.to_datetime(
                ["2026-12-10 10:00", "2026-12-10 10:00", "2026-12-10 10:15", "2026-12-10 10:30",
                 "2026-12-11 11:00"], utc=True,
            ),
            "ingested_at_utc": pd.to_datetime(
                ["2026-12-10 11:00", "2026-12-11 12:00", "2026-12-10 11:00", "2026-12-10 11:00",
                 "2026-12-11 10:00"], utc=True,
            ),
            "consommation": [100.0, 999.0, 50.0, 0.0, 120.0],
        }
    )  # fmt: skip
    out = L.as_of_load(rev, T0)
    # 10:00 keeps the value known at t0 (not the later revision), 10:15 is not a half hour,
    # 10:30 is a sentinel and 11:00 is not before t0.
    assert out["consumption_mw"].tolist() == [100.0]


def test_weather_grid_weights_france_and_interpolates_half_hours():
    st = stations()
    ts = pd.to_datetime(["2026-12-10 10:00", "2026-12-10 11:00"], utc=True)
    hourly = pd.DataFrame(
        [(sid, t, 10.0 if sid == st["station_id"].iloc[0] else 0.0) for sid in st["station_id"]
         for t in ts], columns=["station_id", "ts_utc", "temp_c"],
    )  # fmt: skip
    hourly.loc[hourly["ts_utc"] == ts[1], "temp_c"] += 2.0
    g = L.weather_grid(hourly, st)
    fr = g[g["region_code"] == "FR"].set_index("ts_utc")["value"]
    w = st["population_k"].iloc[0] / st["population_k"].sum()
    assert fr[ts[0]] == pytest.approx(10 * w)
    assert fr[ts[0] + pd.Timedelta(minutes=30)] == pytest.approx(10 * w + 1.0)
    reg = st["region_code"].iloc[0]
    assert g[(g["region_code"] == reg)]["value"].tolist() == [10.0, 11.0, 12.0]


def test_weather_grid_drops_france_below_ten_stations():
    st = stations()
    hourly = pd.DataFrame({"station_id": st["station_id"].iloc[:9], "ts_utc": T0, "temp_c": 5.0})
    g = L.weather_grid(hourly, st)
    assert "FR" not in set(g["region_code"])


def test_slot_frame_follows_dst_rules():
    s = L.slot_frame(date(2026, 3, 29), date(2026, 3, 29))
    assert len(s) == 46 and (s["dst_transition"] == "spring").all()
    a = L.slot_frame(date(2026, 10, 25), date(2026, 10, 25))
    assert len(a) == 48 and (a["dst_transition"] == "autumn").all()
    n = L.slot_frame(date(2026, 12, 12), date(2026, 12, 12))
    assert n["dst_transition"].isna().all() and n["iso_dow"].iloc[0] == 6


def test_scale_is_inclusive_range_window():
    ts = pd.date_range("2026-11-20", "2026-12-12", freq="30min", tz="UTC")
    load = pd.DataFrame({"region_code": "11", "ts_utc": ts, "consumption_mw": np.arange(len(ts))})
    key = pd.DataFrame({"region_code": ["11"], "ts_utc": [pd.Timestamp("2026-12-11", tz="UTC")]})
    lo = load["ts_utc"] >= key["ts_utc"][0] - pd.Timedelta(days=9)
    hi = load["ts_utc"] <= key["ts_utc"][0] - pd.Timedelta(days=2)
    assert L._scale(load, key)[0] == pytest.approx(load.loc[lo & hi, "consumption_mw"].mean())


def test_snapshot_paths_before_t0_newest_first():
    paths = [
        "weather/openmeteo_live/date=2026-12-11/20261211T101500Z.parquet",
        "weather/openmeteo_live/date=2026-12-11/20261211T111500Z.parquet",
        "weather/openmeteo_live/date=2026-12-10/20261210T090000Z.parquet",
        "weather/openmeteo_live/date=2026-12-09/20261209T090000Z.parquet",
    ]
    got = L.snapshot_paths_before(paths, T0, pd.Timedelta(hours=36))
    assert got == [paths[0], paths[2]]


def _synthetic_load_and_temp(start: str, end: str, drop_autumn_dst_first_pass: bool = True):
    ts = pd.date_range(start, end, freq="30min", tz="UTC")
    if drop_autumn_dst_first_pass:
        # eCO2mix omits 00:00 and 00:30 UTC on autumn DST day (2026-10-25).
        omit = pd.to_datetime(["2026-10-25 00:00", "2026-10-25 00:30"], utc=True)
        ts = ts[~ts.isin(omit)]
    paris = ts.tz_convert(L.PARIS)
    # Encode local Paris hour + minute so any 1 h phase shift is caught immediately.
    val = (paris.hour * 100.0 + paris.minute) + 1000.0
    load = pd.DataFrame({"region_code": "FR", "ts_utc": ts, "consumption_mw": val})
    temp_obs = pd.DataFrame({"region_code": "FR", "ts_utc": ts, "value": paris.hour + 0.5})
    temp_fc = temp_obs.copy()
    return load, temp_obs, temp_fc


@pytest.mark.parametrize(
    "target",
    [
        date(2026, 10, 27),  # autumn DST + 2d
        date(2026, 11, 1),  # autumn DST + 7d
        date(2026, 11, 8),  # autumn DST + 14d
    ],
)
def test_autumn_dst_lags_have_no_nan_and_align_paris_wall_clock(target):
    load, temp_obs, temp_fc = _synthetic_load_and_temp("2026-10-05", "2026-11-10")
    rows = L.mart_rows(load, temp_obs, temp_fc, target, regions=["FR"])
    feats = F.build_features(rows, "fc")
    tgt = rows["paris_date"] == pd.Timestamp(target)
    r_tgt = rows[tgt].reset_index(drop=True)
    f_tgt = feats[tgt].reset_index(drop=True)

    for col in ("lag_48h_mw", "lag_168h_mw", "lag_336h_mw"):
        assert not r_tgt[col].isna().any(), f"{col} has NaN on {target}"
    assert not f_tgt["temp_lag_168h"].isna().any(), f"temp_lag_168h has NaN on {target}"

    # 02:00 and 08:00 Paris must match 02:00 and 08:00 Paris from 2/7/14 days ago (not shifted 1 h).
    slot_0200 = r_tgt["slot_of_day"] == 4
    slot_0800 = r_tgt["slot_of_day"] == 16
    assert r_tgt.loc[slot_0200, "lag_48h_mw"].iloc[0] == pytest.approx(1200.0)
    assert r_tgt.loc[slot_0800, "lag_168h_mw"].iloc[0] == pytest.approx(1800.0)
    assert f_tgt.loc[slot_0800, "temp_lag_168h"].iloc[0] == pytest.approx(8.5)


@pytest.mark.parametrize(
    "target",
    [
        date(2026, 3, 31),  # spring DST + 2d
        date(2026, 4, 5),  # spring DST + 7d
        date(2026, 4, 12),  # spring DST + 14d
    ],
)
def test_spring_dst_lags_align_paris_wall_clock_with_02xx_fallback(target):
    load, temp_obs, temp_fc = _synthetic_load_and_temp("2026-03-10", "2026-04-14", False)
    rows = L.mart_rows(load, temp_obs, temp_fc, target, regions=["FR"])
    feats = F.build_features(rows, "fc")
    tgt = rows["paris_date"] == pd.Timestamp(target)
    r_tgt = rows[tgt].reset_index(drop=True)
    f_tgt = feats[tgt].reset_index(drop=True)

    for col in ("lag_48h_mw", "lag_168h_mw", "lag_336h_mw"):
        assert not r_tgt[col].isna().any(), f"{col} has NaN on {target}"
    assert not f_tgt["temp_lag_168h"].isna().any()
    # Morning ramp at 08:00 Paris stays at 08:00 Paris (1800.0), not shifted to 07:00 or 09:00.
    slot_0800 = r_tgt["slot_of_day"] == 16
    assert r_tgt.loc[slot_0800, "lag_48h_mw"].iloc[0] == pytest.approx(1800.0)
    assert r_tgt.loc[slot_0800, "lag_168h_mw"].iloc[0] == pytest.approx(1800.0)


def test_isolated_one_slot_gap_interpolates_from_local_neighbors():
    load, temp_obs, temp_fc = _synthetic_load_and_temp("2026-11-01", "2026-11-20", False)
    # Drop 2026-11-16 17:00 UTC (18:00 Paris) -> impacts 2026-11-18 18:00 Paris lag_48h.
    gap_ts = pd.Timestamp("2026-11-16 17:00", tz="UTC")
    load = load[load["ts_utc"] != gap_ts].reset_index(drop=True)
    rows = L.mart_rows(load, temp_obs, temp_fc, date(2026, 11, 18), regions=["FR"])
    tgt = rows[rows["paris_date"] == pd.Timestamp("2026-11-18")]
    # Neighbors are 17:30 Paris (2730.0) and 18:30 Paris (2830.0) -> mean 2780.0.
    slot_1800 = tgt["slot_of_day"] == 36
    assert tgt.loc[slot_1800, "lag_48h_mw"].iloc[0] == pytest.approx(2780.0)


def test_weather_grid_applies_physical_bounds_and_d1_morning_load():
    st = stations()
    ts = pd.to_datetime(["2026-12-10 10:00", "2026-12-10 11:00"], utc=True)
    hourly = pd.DataFrame(
        {
            "station_id": [st["station_id"].iloc[0], st["station_id"].iloc[0]],
            "ts_utc": ts,
            "temp_c": [12.0, 999.0],  # 999 C must be nulled
            "wind_ms": [5.0, -3.0],  # -3 m/s must be nulled
        }
    )
    gt = L.weather_grid(hourly, st, "temp_c")
    gw = L.weather_grid(hourly, st, "wind_ms")
    assert gt["value"].tolist() == [12.0]
    assert gw["value"].tolist() == [5.0]

    load, temp_obs, temp_fc = _synthetic_load_and_temp("2026-12-01", "2026-12-12", False)
    rows = L.mart_rows(load, temp_obs, temp_fc, date(2026, 12, 11), regions=["FR"])
    tgt = rows[rows["paris_date"] == pd.Timestamp("2026-12-11")]
    # Mean of 00:00..11:30 Paris encoded values (1000 + hour*100 + min).
    assert np.isfinite(tgt["load_d1_morning_mw"]).all()


@pytest.mark.warehouse
@pytest.mark.parametrize(
    "target",
    # winter weekday, autumn DST, 14 July (full warehouse); DST +2d/+7d + ordinary day (CI slice)
    [
        date(2025, 1, 15),
        date(2025, 10, 26),
        date(2026, 7, 14),
        date(2026, 10, 25),
        date(2026, 10, 27),
        date(2026, 11, 1),
        date(2026, 11, 26),
    ],
)  # fmt: skip
def test_rebuilt_rows_match_the_dbt_mart(target):
    import psycopg

    from gridcast import pg

    lo = pd.Timestamp(target) - pd.Timedelta(days=L.LOAD_DAYS)
    hi = pd.Timestamp(target) + pd.Timedelta(days=2)

    def query(sql, cols):
        with psycopg.connect(pg.dsn_from_env()) as conn, conn.cursor() as cur:
            cur.execute(sql, {"lo": lo, "hi": hi})
            return pd.DataFrame(cur.fetchall(), columns=cols)

    load = query(
        "select region_code, ts_utc, consumption_mw from intermediate.int_grid_latest "
        "where ts_utc >= %(lo)s and ts_utc < %(hi)s and consumption_mw is not null",
        ["region_code", "ts_utc", "consumption_mw"],
    )
    obs = query(
        "select station_id, ts_utc, temp_c, wind_ms from staging.stg_meteofrance__hourly_obs "
        "where ts_utc >= %(lo)s and ts_utc < %(hi)s",
        ["station_id", "ts_utc", "temp_c", "wind_ms"],
    )
    mart = F.load_mart(pg.dsn_from_env(), start=str(lo.date()))
    mart = mart[mart["paris_date"] <= pd.Timestamp(target)]
    if (
        mart.empty
        or mart["paris_date"].min() > lo
        or mart["paris_date"].max() < pd.Timestamp(target)
    ):
        pytest.skip(f"the warehouse does not cover {lo.date()}..{target}")
    for df in (load, obs):
        df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True).astype("datetime64[us, UTC]")
    load["consumption_mw"] = load["consumption_mw"].astype(float)
    obs["temp_c"] = obs["temp_c"].astype(float)
    obs["wind_ms"] = obs["wind_ms"].astype(float)
    fc = mart[["region_code", "ts_utc", "temp_fc_c"]].rename(columns={"temp_fc_c": "value"})
    wind_fc = mart[["region_code", "ts_utc", "wind_fc_ms"]].rename(columns={"wind_fc_ms": "value"})
    regions = [r for r in F.REGIONS if r in set(mart["region_code"])]  # CI slice: 3 series
    rows = L.mart_rows(
        load,
        L.weather_grid(obs, stations()),
        fc,
        target,
        regions,
        wind_obs=L.weather_grid(obs, stations(), "wind_ms"),
        wind_fc=wind_fc,
    )

    key = ["region_code", "ts_utc"]
    want = mart[mart["paris_date"] == pd.Timestamp(target)].set_index(key).sort_index()
    got = rows[rows["paris_date"] == pd.Timestamp(target)].set_index(key).sort_index()
    assert got.index.equals(want.index)
    for col in ["slot_of_day", "iso_dow", "lag_48h_mw", "lag_168h_mw", "lag_336h_mw",
                "mean_d9_to_d2_mw", "load_d1_morning_mw", "temp_obs_c", "wind_obs_ms",
                "wind_fc_ms"]:  # fmt: skip
        np.testing.assert_allclose(
            got[col].astype(float), want[col].astype(float), rtol=1e-9, atol=1e-6, err_msg=col
        )
    assert (got["dst_transition"].fillna("") == want["dst_transition"].fillna("")).all()

    # And the model inputs themselves, built from each frame by the same feature code.
    f_got = F.build_features(rows.reset_index(drop=True), "fc")
    hist = mart[mart["paris_date"] >= pd.Timestamp(target) - pd.Timedelta(days=L.HISTORY_DAYS)]
    f_want = F.build_features(hist.reset_index(drop=True), "fc")
    f_got.index = pd.MultiIndex.from_frame(rows[key])
    f_want.index = pd.MultiIndex.from_frame(hist[key].reset_index(drop=True))
    tgt = want.index
    pd.testing.assert_frame_equal(
        f_got.loc[tgt].sort_index(), f_want.loc[tgt].sort_index(), check_exact=False, rtol=1e-9
    )


def _shaped_load(first: str, last: str, level: dict) -> pd.DataFrame:
    """FR load = level(Paris date) * (1 + slot/48): one shape, a level per day."""
    ts = pd.date_range(first, last, freq="30min", tz="UTC", inclusive="left")
    paris = ts.tz_convert("Europe/Paris")
    slot = paris.hour * 2 + paris.minute // 30
    lv = np.array([level.get(str(d.date()), 1.0) for d in paris])
    return pd.DataFrame(
        {"region_code": "FR", "ts_utc": ts, "consumption_mw": 50_000 * lv * (1 + slot / 48)}
    )


def _morning(load: pd.DataFrame, day: str) -> float:
    paris = load["ts_utc"].dt.tz_convert("Europe/Paris")
    m = (paris.dt.date.astype(str) == day) & (paris.dt.hour < 12)
    return float(load.loc[m, "consumption_mw"].mean())


def test_a_partial_d1_morning_is_completed_with_the_shape_of_a_week_earlier():
    load = _shaped_load("2026-11-25", "2026-12-12", {"2026-12-10": 1.1})
    keys = pd.DataFrame({"region_code": ["FR"], "paris_date": [pd.Timestamp("2026-12-11")]})
    full = _morning(load, "2026-12-10")
    assert L._d1_morning_load(load, keys)[0] == pytest.approx(full)  # complete: the mart's mean

    paris = load["ts_utc"].dt.tz_convert("Europe/Paris")
    late = (paris.dt.date.astype(str) == "2026-12-10") & (paris.dt.hour >= 9)
    partial = load[~late]  # 09:00..11:30 Paris not collected yet
    naive = float(
        load.loc[
            ~late & (paris.dt.date.astype(str) == "2026-12-10") & (paris.dt.hour < 12),
            "consumption_mw",
        ].mean()
    )  # noqa: E501
    assert naive < full * 0.97  # what averaging the known slots alone would give
    assert L._d1_morning_load(partial, keys)[0] == pytest.approx(full)

    none = load[~(paris.dt.date.astype(str) == "2026-12-10")]
    assert L._d1_morning_load(none, keys)[0] == pytest.approx(_morning(load, "2026-12-03"))


def test_d1_morning_on_dst_days_matches_the_mart_rows():
    load = _shaped_load("2026-10-10", "2026-10-28", {})
    for target in ("2026-10-26",):  # D-1 = 25 Oct: 02:00..02:30 Paris twice, 26 slots
        keys = pd.DataFrame({"region_code": ["FR"], "paris_date": [pd.Timestamp(target)]})
        assert L._d1_morning_load(load, keys)[0] == pytest.approx(_morning(load, "2026-10-25"))
    load = _shaped_load("2026-03-15", "2026-04-01", {})
    keys = pd.DataFrame({"region_code": ["FR"], "paris_date": [pd.Timestamp("2026-03-30")]})
    assert L._d1_morning_load(load, keys)[0] == pytest.approx(_morning(load, "2026-03-29"))  # 22

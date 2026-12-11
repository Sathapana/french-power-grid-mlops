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


@pytest.mark.warehouse
@pytest.mark.parametrize(
    "target",
    # winter weekday, autumn DST, 14 July (full warehouse); DST + ordinary day (CI slice)
    [date(2025, 1, 15), date(2025, 10, 26), date(2026, 7, 14), date(2026, 10, 25),
     date(2026, 11, 26)],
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
        "select station_id, ts_utc, temp_c from staging.stg_meteofrance__hourly_obs "
        "where ts_utc >= %(lo)s and ts_utc < %(hi)s",
        ["station_id", "ts_utc", "temp_c"],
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
    fc = mart[["region_code", "ts_utc", "temp_fc_c"]].rename(columns={"temp_fc_c": "value"})
    regions = [r for r in F.REGIONS if r in set(mart["region_code"])]  # CI slice: 3 series
    rows = L.mart_rows(load, L.weather_grid(obs, stations()), fc, target, regions)

    key = ["region_code", "ts_utc"]
    want = mart[mart["paris_date"] == pd.Timestamp(target)].set_index(key).sort_index()
    got = rows[rows["paris_date"] == pd.Timestamp(target)].set_index(key).sort_index()
    assert got.index.equals(want.index)
    for col in ["slot_of_day", "iso_dow", "lag_48h_mw", "lag_168h_mw", "lag_336h_mw",
                "mean_d9_to_d2_mw", "temp_obs_c"]:  # fmt: skip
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

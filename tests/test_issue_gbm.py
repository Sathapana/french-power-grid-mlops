"""The LightGBM issuer on a synthetic archive: 13 series, honest inputs, coherent output."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from gridcast import features as F
from gridcast.hub import GbmCard, load_card
from gridcast.ingest.weather import stations
from gridcast.issue import issue, latest_forecast
from gridcast.models.gbm import QuantileGBM
from gridcast.store import LocalStore, read_parquet, to_parquet_bytes

TARGET = date(2026, 12, 10)
T0 = pd.Timestamp("2026-12-09 11:00", tz="UTC")
NOW = pd.Timestamp("2026-12-09 11:40", tz="UTC")
SNAP = "weather/openmeteo_live/date=2026-12-09/20261209T100000Z.parquet"


def revisions(regions=F.REGIONS[1:], days=30, ingested_at=None, scale=1.0):
    idx = pd.date_range(NOW - pd.Timedelta(days=days), NOW, freq="15min").floor("15min")
    local = idx.tz_convert("Europe/Paris")
    shape = 1 + 0.15 * np.sin((local.hour + local.minute / 60 - 8) / 24 * 2 * np.pi)
    frames = [
        pd.DataFrame(
            {
                "region_code": r,
                "ts_utc": idx,
                "consommation": (scale * 1000 * (k + 2) * shape).round(),
                "ingested_at_utc": idx + pd.Timedelta("20min")
                if ingested_at is None
                else ingested_at,
            }
        )
        for k, r in enumerate(regions)
    ]
    reg = pd.concat(frames, ignore_index=True)
    nat = reg.groupby(["ts_utc", "ingested_at_utc"], as_index=False)["consommation"].sum()
    return nat.assign(region_code="FR"), reg


def hourly_temps(start, hours, temp=8.0):
    ts = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    st = stations()
    return pd.DataFrame(
        [(sid, t, temp + k * 0.1) for k, sid in enumerate(st["station_id"]) for t in ts],
        columns=["station_id", "ts_utc", "temp_c"],
    )


def observations(start, end):
    obs = hourly_temps(pd.Timestamp(start, tz="UTC"), 24 * ((end - start).days + 2))
    later = obs["ts_utc"] >= T0
    obs.loc[later, "temp_c"] = 40.0  # must never be read
    return obs


def make_card(root) -> GbmCard:
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame({c: rng.normal(size=n) for c in F.FEATURES})
    X["region"] = pd.Categorical(rng.choice(F.REGIONS, n), categories=F.REGIONS)
    m = QuantileGBM(num_boost_round=5, params={**QuantileGBM().params, "min_child_samples": 5})
    m.fit(X[F.FEATURES], pd.Series(1 + 0.05 * rng.normal(size=n)))
    m.save(root / "lgbm")
    bottom_up = np.hstack([np.zeros((12, 1)), np.eye(12)])
    card = GbmCard(
        model="lgbm_wls_cqr",
        version="lgbm-fixture",
        kind="lgbm",
        features=list(F.FEATURES),
        regions=list(F.REGIONS),
        quantiles=[0.05, 0.5, 0.95],
        num_boost_round=5,
        params={},
        train_start="2021-01-01",
        train_end="2026-12-01",
        reconcile="wls",
        projection=bottom_up.tolist(),
        cqr={r: [0.01, 0.01, 2000] for r in F.REGIONS},
        calib_window="fixture",
        backtest={"id": "fixture", "coverage90": 0.90, "mae_mw": 1100.0, "rte_d1_mae_mw": 1300.0},
        created_at_utc="2026-12-09T00:00:00+00:00",
        root=str(root),
    )
    (root / "model.json").write_text(card.to_json())
    return card


@pytest.fixture
def card(tmp_path):
    return make_card(tmp_path / "model")


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path / "archive")
    nat, reg = revisions()
    s.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "seed",
    )
    return s


def test_issues_thirteen_coherent_series(store, card):
    out = issue(store, card, TARGET, now=NOW, observations=observations)
    df = read_parquet(store, out["path"])
    assert out["regions"] == 13 and out["weather_snapshot"] == SNAP
    assert set(df["region_code"]) == set(F.REGIONS) and len(df) == 13 * 48
    w = df.pivot_table(index="ts_utc", columns="region_code", values="q50")
    np.testing.assert_allclose(w["FR"], w[F.REGIONS[1:]].sum(axis=1), rtol=1e-9)
    assert (df["q05"] < df["q50"]).all() and (df["q50"] < df["q95"]).all()
    assert (df["data_as_of_utc"] < T0).all()
    feats = store.list("features/date=2026-12-10/")  # ADR-0015: kept for the drift check
    assert len(feats) == 1 and len(read_parquet(store, feats[0])) == 13 * 48


def test_nothing_after_the_issue_time_is_read(store, card):
    first = issue(store, card, TARGET, now=NOW, observations=observations)
    nat, reg = revisions(ingested_at=T0 + pd.Timedelta(minutes=1), scale=3.0)  # after t0
    store.commit(
        {
            "revisions/national_tr/date=b/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=b/r.parquet": to_parquet_bytes(reg),
            "weather/openmeteo_live/date=2026-12-09/20261209T113000Z.parquet": to_parquet_bytes(
                hourly_temps("2026-12-09", 72, temp=30.0)
            ),
        },
        "late data",
    )
    later = NOW + pd.Timedelta(hours=1)
    second = issue(store, card, TARGET, now=later, force=True, observations=observations)
    a, b = read_parquet(store, first["path"]), read_parquet(store, second["path"])
    pd.testing.assert_frame_equal(
        a[["region_code", "ts_utc", "q05", "q50", "q95"]],
        b[["region_code", "ts_utc", "q05", "q50", "q95"]],
    )
    assert latest_forecast(store, TARGET, version="lgbm-fixture")["issued_at_utc"].iloc[0] == later
    assert latest_forecast(store, TARGET, version="other") is None


def test_refuses_without_a_weather_snapshot_before_t0(tmp_path, card):
    s = LocalStore(tmp_path / "bare")
    nat, reg = revisions()
    s.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
            "weather/openmeteo_live/date=2026-12-09/20261209T113000Z.parquet": to_parquet_bytes(
                hourly_temps("2026-12-09", 72)
            ),
        },
        "seed",
    )
    with pytest.raises(ValueError, match="no weather snapshot"):
        issue(s, card, TARGET, now=NOW, observations=observations)


def test_refuses_when_a_region_has_no_history(tmp_path, card):
    s = LocalStore(tmp_path / "gap")
    nat, reg = revisions()
    reg = reg[reg["region_code"] != "93"]
    s.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "seed",
    )
    with pytest.raises(ValueError, match=r"missing inputs.*93"):
        issue(s, card, TARGET, now=NOW, observations=observations)


def test_card_round_trips_with_its_boosters(card):
    loaded = load_card(str(card.root) + "/model.json")
    assert isinstance(loaded, GbmCard) and loaded.version == card.version
    X = pd.DataFrame({c: [0.0] for c in F.FEATURES})
    X["region"] = pd.Categorical(["FR"], categories=F.REGIONS)
    pd.testing.assert_frame_equal(
        loaded.forecaster().predict(X[F.FEATURES]), card.forecaster().predict(X[F.FEATURES])
    )


def test_band_tracking_widens_the_side_that_missed(store, card):
    """ADR-0013: offsets come from this version's issued days <= D-2, rebuilt from the archive."""
    from dataclasses import replace

    from gridcast.timegrid import target_slots

    plain = issue(store, card, TARGET, now=NOW, observations=observations)
    for day in ("2026-12-08", "2026-12-09"):  # D-2 counts; D-1 is not complete at t0
        slots = target_slots(pd.Timestamp(day).date())
        hist = pd.concat(
            [slots.assign(region_code=r, target_date=pd.Timestamp(day), q05=0.5, q50=1.0, q95=1.0)
             for r in F.REGIONS], ignore_index=True,
        )  # fmt: skip
        hist["model_version"] = card.version
        store.commit(
            {f"forecasts/date={day}/{card.version}__20261201T000000Z.parquet":
             to_parquet_bytes(hist)}, "history",
        )  # fmt: skip
    tracked = replace(card, tracking={"eta": 0.02, "lag_days": 2, "tail": 0.05})
    later = NOW + pd.Timedelta(minutes=1)  # its own file
    out = issue(store, tracked, TARGET, now=later, force=True, observations=observations)
    assert out["band_tracking"] == {"days": 1, "fr_offset_lo": -0.001, "fr_offset_hi": 0.019}
    a, b = read_parquet(store, plain["path"]), read_parquet(store, out["path"])
    np.testing.assert_allclose(b["q95"], a["q95"] + 0.019 * a["q50"], rtol=1e-9)
    np.testing.assert_allclose(b["q05"], np.minimum(a["q05"] + 0.001 * a["q50"], a["q50"]))
    np.testing.assert_allclose(b["q50"], a["q50"])


@pytest.mark.parametrize("target", [date(2026, 10, 27), date(2026, 11, 1)])
def test_issues_on_autumn_dst_plus_2d_and_7d(tmp_path, card, target):
    t0 = (
        pd.Timestamp(target - pd.Timedelta(days=1), tz="Europe/Paris")
        .replace(hour=12)
        .tz_convert("UTC")
    )
    now = t0 + pd.Timedelta(minutes=30)
    idx = pd.date_range(pd.Timestamp("2026-10-05", tz="UTC"), now, freq="15min")
    # eCO2mix omits 00:00..00:45 UTC on autumn DST day (2026-10-25).
    omit = pd.date_range("2026-10-25 00:00", "2026-10-25 00:45", freq="15min", tz="UTC")
    idx = idx[~idx.isin(omit)]
    local = idx.tz_convert("Europe/Paris")
    shape = 1.0 + 0.15 * np.sin((local.hour + local.minute / 60 - 8) / 24 * 2 * np.pi)
    reg = pd.concat(
        [
            pd.DataFrame(
                {
                    "region_code": r,
                    "ts_utc": idx,
                    "consommation": ((2000.0 + k * 200) * shape).round(),
                    "ingested_at_utc": idx + pd.Timedelta("20min"),
                }
            )
            for k, r in enumerate(F.REGIONS[1:])
        ],
        ignore_index=True,
    )
    nat = reg.groupby(["ts_utc", "ingested_at_utc"], as_index=False)["consommation"].sum()
    nat = nat.assign(region_code="FR")
    snap_path = f"weather/openmeteo_live/date={t0:%Y-%m-%d}/{t0:%Y%m%dT%H%M%SZ}.parquet"
    s = LocalStore(tmp_path / "dst_archive")
    s.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
            snap_path: to_parquet_bytes(hourly_temps(str(t0.date()), 72)),
        },
        "dst seed",
    )

    def obs_fn(start, end):
        hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        ts = pd.date_range(pd.Timestamp(start, tz="UTC"), hi, freq="h")
        ts = ts[~ts.isin(omit)]
        st = stations()
        return pd.DataFrame(
            [(sid, t, 10.0) for sid in st["station_id"] for t in ts],
            columns=["station_id", "ts_utc", "temp_c"],
        )

    out = issue(s, card, target, now=now, observations=obs_fn)
    df = read_parquet(s, out["path"])
    assert len(df) == 13 * 48
    assert not df[["q05", "q50", "q95"]].isna().any().any()


def test_interpolates_two_consecutive_missing_lag_slots(tmp_path, card):
    s = LocalStore(tmp_path / "gap2")
    nat, reg = revisions()
    # Remove 2 consecutive half-hours (4 quarter-hours) from D-2 for region 11.
    drop = pd.to_datetime(
        ["2026-12-08 10:00", "2026-12-08 10:15", "2026-12-08 10:30", "2026-12-08 10:45"],
        utc=True,
    )
    reg = reg[~((reg["region_code"] == "11") & (reg["ts_utc"].isin(drop)))]
    s.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "seed",
    )
    out = issue(s, card, TARGET, now=NOW, observations=observations)
    df = read_parquet(s, out["path"])
    assert len(df) == 13 * 48


def test_one_missing_observation_hour_is_filled_two_are_refused(tmp_path, card):
    # 13 Dec 2026: Marignane (the only station for region 93) had no reading at 10:00 UTC
    # a week before the target, which left temp_lag_168h with 3 empty half-hour slots.
    st = stations()
    marignane = st.loc[st["region_code"] == "93", "station_id"].astype(str).tolist()
    week_before = pd.Timestamp(TARGET - timedelta(days=7), tz="UTC") + pd.Timedelta(hours=10)

    def missing(hours):
        gap = [week_before + pd.Timedelta(hours=h) for h in range(hours)]

        def obs(start, end):
            o = observations(start, end)
            drop = o["station_id"].astype(str).isin(marignane) & o["ts_utc"].isin(gap)
            return o[~drop]

        return obs

    nat, reg = revisions()
    seed = {
        "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
        "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
        SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
    }
    s = LocalStore(tmp_path / "obs1")
    s.commit(seed, "seed")
    out = issue(s, card, TARGET, now=NOW, observations=missing(1))
    assert len(read_parquet(s, out["path"])) == 13 * 48

    s2 = LocalStore(tmp_path / "obs2")
    s2.commit(seed, "seed")
    with pytest.raises(ValueError, match=r"temp_lag_168h.*93"):
        issue(s2, card, TARGET, now=NOW, observations=missing(2))


def test_refuses_stale_and_flatline_inputs_and_lists_weather_once(tmp_path, card, monkeypatch):
    s = LocalStore(tmp_path / "dq")
    nat, reg = revisions()
    # Stale inputs: truncate load > 6h before t0.
    stale_cut = T0 - pd.Timedelta(hours=8)
    s.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(
                nat[nat["ts_utc"] <= stale_cut]
            ),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(
                reg[reg["ts_utc"] <= stale_cut]
            ),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "stale",
    )
    with pytest.raises(ValueError, match="stale inputs"):
        issue(s, card, TARGET, now=NOW, observations=observations)

    # Flatline inputs within 6h of t0: freeze last 3 hours of region 11 before t0.
    s2 = LocalStore(tmp_path / "flat")
    reg_flat = reg.copy()
    mask_flat = (reg_flat["region_code"] == "11") & (
        reg_flat["ts_utc"] >= T0 - pd.Timedelta(hours=3)
    )
    reg_flat.loc[mask_flat, "consommation"] = 5000.0
    s2.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg_flat),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "flat",
    )
    with pytest.raises(ValueError, match="flatline detected"):
        issue(s2, card, TARGET, now=NOW, observations=observations)

    # Recovered flatline older than 6h before t0 must NOT refuse issuance.
    s3 = LocalStore(tmp_path / "flat_old")
    reg_old = reg.copy()
    mask_old = (
        (reg_old["region_code"] == "11")
        & (reg_old["ts_utc"] >= T0 - pd.Timedelta(hours=18))
        & (reg_old["ts_utc"] <= T0 - pd.Timedelta(hours=12))
    )
    reg_old.loc[mask_old, "consommation"] = 5000.0
    s3.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg_old),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "flat_old",
    )
    out_ok = issue(s3, card, TARGET, now=NOW, observations=observations)
    assert out_ok["slots"] == 13 * 48

    # weather_snapshot_at must call store.list() only once.
    from gridcast.issue import weather_snapshot_at

    calls = 0
    orig_list = s2.list

    def counting_list(prefix):
        nonlocal calls
        calls += 1
        return orig_list(prefix)

    monkeypatch.setattr(s2, "list", counting_list)
    weather_snapshot_at(s2, T0)
    assert calls == 1


def test_band_tracking_reads_revisions_older_than_20_days(tmp_path, card):
    """BandTracking history > 20d old widens since_date so ISO-dated revisions are loaded."""
    from dataclasses import replace

    from gridcast.timegrid import target_slots

    s = LocalStore(tmp_path / "bt_old")
    nat, reg = revisions(days=35)
    # Partition by ISO date so since_date pruning is actually exercised.
    files: dict[str, bytes] = {SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72))}
    for d, g in nat.groupby(nat["ts_utc"].dt.strftime("%Y-%m-%d")):
        files[f"revisions/national_tr/date={d}/r.parquet"] = to_parquet_bytes(g)
    for d, g in reg.groupby(reg["ts_utc"].dt.strftime("%Y-%m-%d")):
        files[f"revisions/regional_tr/date={d}/r.parquet"] = to_parquet_bytes(g)

    old_day = date(2026, 11, 15)  # 25 days before TARGET (> LOAD_DAYS + 2)
    slots = target_slots(old_day)
    hist = pd.concat(
        [
            slots.assign(
                region_code=r, target_date=pd.Timestamp(old_day), q05=0.5, q50=1.0, q95=1.0
            )
            for r in F.REGIONS
        ],
        ignore_index=True,
    )
    hist["model_version"] = card.version
    files[f"forecasts/date={old_day:%Y-%m-%d}/{card.version}__20261114T110000Z.parquet"] = (
        to_parquet_bytes(hist)
    )
    s.commit(files, "seed_iso")

    tracked = replace(card, tracking={"eta": 0.02, "lag_days": 2, "tail": 0.05})
    out = issue(s, tracked, TARGET, now=NOW, observations=observations)
    assert out["band_tracking"]["days"] == 1
    assert out["band_tracking"]["fr_offset_hi"] == 0.019

"""The LightGBM issuer on a synthetic archive: 13 series, honest inputs, coherent output."""

from datetime import date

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
        backtest={"id": "fixture"},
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

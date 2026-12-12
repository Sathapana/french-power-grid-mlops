"""Promotion gate on the shadow track and drift by weather regime (ADR-0015)."""

import numpy as np
import pandas as pd
import pytest

from gridcast import drift, gate
from gridcast.store import LocalStore, to_parquet_bytes
from gridcast.timegrid import target_slots

NOW = pd.Timestamp("2026-12-12 12:00", tz="UTC")
DAYS = pd.date_range("2026-11-10", "2026-12-11")  # 32 complete days before NOW


def seed(store, versions: dict, days=DAYS, temp=5.0):
    """versions: name -> (bias in MW, half-width in MW). Actual = 1000 + noise."""
    rng = np.random.default_rng(1)
    rev = []
    for d in days:
        slots = target_slots(d.date())
        y = 1000 + rng.normal(0, 20, len(slots))
        rev.append(pd.DataFrame({"region_code": "FR", "ts_utc": slots["ts_utc"],
                                 "ingested_at_utc": slots["ts_utc"] + pd.Timedelta("20min"),
                                 "consommation": y}))  # fmt: skip
        for v, (bias, half) in versions.items():
            fc = slots.assign(region_code="FR", target_date=d, q50=1000.0 + bias,
                              q05=1000.0 + bias - half, q95=1000.0 + bias + half,
                              model_version=v)  # fmt: skip
            files = {f"forecasts/date={d:%Y-%m-%d}/{v}__20261201T000000Z.parquet":
                     to_parquet_bytes(fc)}  # fmt: skip
            lags = {"lag_48h_r": 1.0, "lag_168h_r": 1.0, "lag_336h_r": 1.0}
            feats = slots[["ts_utc"]].assign(region_code="FR", target_date=d, temp=temp,
                                             temp_day_mean=temp, temp_minus_lag_168h=0.0,
                                             **lags)  # fmt: skip
            files[f"features/date={d:%Y-%m-%d}/{v}__20261201T000000Z.parquet"] = to_parquet_bytes(
                feats
            )
            store.commit(files, "fc")
    store.commit(
        {"revisions/national_tr/date=x/r.parquet": to_parquet_bytes(pd.concat(rev))}, "rev"
    )


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path)


def test_better_challenger_passes_and_worse_fails(store):
    seed(store, {"prod": (60.0, 40.0), "good": (0.0, 33.0), "bad": (120.0, 40.0)})
    track = gate.shadow_track(store, ["prod", "good", "bad"], NOW)
    good = gate.decide(track, "good", "prod")
    assert good["passed"], good["reasons"]
    assert good["common_days"] == len(DAYS)
    bad = gate.decide(track, "bad", "prod")
    assert not bad["passed"] and any("pinball" in r for r in bad["reasons"])


def test_too_short_a_track_or_a_bad_band_fails(store):
    seed(store, {"prod": (60.0, 40.0), "narrow": (0.0, 5.0)}, days=DAYS[-10:])
    out = gate.decide(gate.shadow_track(store, ["prod", "narrow"], NOW), "narrow", "prod")
    assert not out["passed"]
    assert any("shadow days" in r for r in out["reasons"])
    assert any("coverage" in r for r in out["reasons"])


def test_same_version_passes_without_a_track():
    assert gate.decide(pd.DataFrame(), "v1", "v1")["passed"]


def test_drift_flags_degradation_within_a_regime_not_a_colder_month(store):
    seed(store, {"prod": (0.0, 33.0)}, temp=2.0)
    live = drift.live_frame(store, "prod", NOW)
    assert len(live) == 48 * (drift.LIVE_DAYS + 1) and live["y"].notna().all()
    rng = np.random.default_rng(2)
    # Reference: past Novembers-Decembers, cold and mild days, the same error level.
    days = pd.date_range("2024-11-01", "2025-12-31")
    days = days[days.month.isin([11, 12])]
    n = len(days) * 12
    ref = pd.DataFrame({
        "region_code": "FR", "ts_utc": pd.NaT,
        "target_date": np.repeat(days, 12),
        "temp": rng.normal(8, 4, n), "temp_day_mean": np.repeat(rng.normal(8, 4, len(days)), 12),
        "temp_minus_lag_168h": rng.normal(0, 2, n), "lag_48h_r": rng.normal(1, 0.05, n),
        "lag_168h_r": rng.normal(1, 0.05, n), "lag_336h_r": rng.normal(1, 0.05, n),
        "y": 1000 + rng.normal(0, 20, n), "q50": 1000.0, "q05": 967.0, "q95": 1033.0,
    })  # fmt: skip
    same = drift.compare(ref, live)
    assert not same["retrain_recommended"] and same["regimes"]["cold"]["judged"]
    assert same["regimes"]["cold"]["live_share"] == 1.0
    worse = live.assign(q50=live["q50"] + 60)  # 3x the error, same weather
    out = drift.compare(ref, worse)
    assert out["retrain_recommended"] and out["degradation"][0].startswith("cold")
    assert out["covariate_drift"] == []


def test_novelty_flags_inputs_outside_the_seasons_range():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert drift.novelty(ref, rng.normal(0, 1, 500)) < 0.05
    assert drift.novelty(ref, rng.normal(3, 1, 500)) > 0.4

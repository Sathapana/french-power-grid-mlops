from datetime import date

import numpy as np
import pandas as pd
import pytest

from gridcast import features as F
from gridcast.eval import gbm_backtest as gb
from gridcast.models.gbm import QuantileGBM


def synthetic_mart(days: int = 50, regions=("FR", "11"), start="2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ts = pd.date_range(start, periods=days * 48, freq="30min", tz="UTC")
    frames = []
    for k, reg in enumerate(regions):
        level = 60_000 if reg == "FR" else 8_000
        paris = ts.tz_convert("Europe/Paris")
        temp = 8 + 5 * np.sin(np.arange(len(ts)) / 48 * 2 * np.pi / 20) + rng.normal(0, 1, len(ts))
        y = level * (1 + 0.1 * np.sin(2 * np.pi * paris.hour / 24)) * (1 - 0.01 * (temp - 8))
        df = pd.DataFrame(
            {
                "region_code": reg,
                "ts_utc": ts,
                "ts_paris": paris.tz_localize(None),
                "paris_date": paris.tz_localize(None).normalize(),
                "slot_of_day": paris.hour * 2 + paris.minute // 30,
                "iso_dow": paris.dayofweek + 1,
                "day_type": "weekday",
                "dst_transition": None,
                "consumption_mw": y,
                "temp_obs_c": temp,
                "temp_fc_c": temp + 0.5 + k,
                "rte_forecast_d1_mw": y,
            }
        )
        s = df["consumption_mw"]
        df["lag_48h_mw"] = s.shift(96)
        df["lag_168h_mw"] = s.shift(336)
        df["lag_336h_mw"] = s.shift(672)
        df["mean_d9_to_d2_mw"] = s.shift(96).rolling(336, min_periods=48).mean()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_fc_features_ignore_observed_weather_of_d_and_d_minus_1():
    df = synthetic_mart()
    d = pd.Timestamp("2024-02-10")
    before = F.build_features(df, "fc")[df["paris_date"] == d]
    poisoned = df.copy()
    late = poisoned["paris_date"] >= d - pd.Timedelta(days=1)
    poisoned.loc[late, "temp_obs_c"] = 99.0  # not known at D-1 12:00
    poisoned.loc[poisoned["paris_date"] >= d, "consumption_mw"] = -1.0
    after = F.build_features(poisoned, "fc")[poisoned["paris_date"] == d]
    pd.testing.assert_frame_equal(before, after)


def test_obs_and_fc_differ_only_in_same_day_temperature():
    df = synthetic_mart()
    obs, fc = F.build_features(df, "obs"), F.build_features(df, "fc")
    same = [c for c in F.FEATURES if c not in ("temp", "temp_day_mean", "temp_minus_lag_168h")]
    pd.testing.assert_frame_equal(obs[same], fc[same])
    assert not np.allclose(obs["temp"], fc["temp"])


def test_lags_are_scale_free_ratios():
    df = synthetic_mart()
    X = F.build_features(df, "obs")
    row = df.dropna(subset=["lag_168h_mw", "mean_d9_to_d2_mw"]).index[0]
    assert X.loc[row, "lag_168h_r"] == pytest.approx(
        df.loc[row, "lag_168h_mw"] / df.loc[row, "mean_d9_to_d2_mw"]
    )
    assert F.target_ratio(df).loc[row] == pytest.approx(
        df.loc[row, "consumption_mw"] / df.loc[row, "mean_d9_to_d2_mw"]
    )


def test_calendar_bridge_and_christmas():
    days = pd.to_datetime(["2025-05-02", "2025-05-09", "2025-12-24", "2025-12-31", "2026-01-01"])
    df = pd.DataFrame(
        {
            "region_code": "FR",
            "paris_date": days,
            "slot_of_day": 0,
            "iso_dow": days.day_of_week + 1,
            "dst_transition": None,
        }
    )
    cal = F.calendar(df)
    # 1 May 2025 and 8 May 2025 are Thursdays: the Fridays after them are ponts.
    assert cal["is_bridge"].tolist()[:2] == [1, 1]
    assert cal["xmas_day"].tolist() == [-1, -1, 0, 7, 8]
    assert cal.loc[4, "is_holiday"] == 1


def test_quantiles_never_cross():
    df = synthetic_mart(days=40).dropna(subset=["lag_336h_mw", "mean_d9_to_d2_mw"])
    X, y = F.build_features(df, "obs"), F.target_ratio(df)
    m = QuantileGBM(num_boost_round=20).fit(X, y)
    p = m.predict(X)
    assert (p["q05"] <= p["q50"]).all() and (p["q50"] <= p["q95"]).all()


def test_backtest_trains_only_on_days_complete_at_first_issue(monkeypatch):
    df = synthetic_mart(days=70, start="2023-12-01")
    seen = []
    real_fit = QuantileGBM.fit

    def spy(self, X, y):
        seen.append(df.loc[X.index, "paris_date"].max())
        return real_fit(self, X, y)

    monkeypatch.setattr(QuantileGBM, "fit", spy)
    cfg = gb.GbmBacktestConfig(
        start=date(2024, 1, 1),
        end=date(2024, 2, 5),
        train_start=date(2023, 12, 1),
        refit_months=1,
        num_boost_round=5,
    )
    pts, _ = gb.run(cfg, df, log=lambda m: None)
    refits = gb.refit_dates(cfg)
    assert [str(r.date()) for r in refits] == ["2024-01-01", "2024-02-01"]
    for r, last in zip([r for r in refits for _ in range(2)], seen, strict=True):
        assert last <= r - pd.Timedelta(days=2)
    assert pts["target_date"].min() >= pd.Timestamp("2024-01-01")
    assert set(pts["model"]) == {"lgbm_global", "lgbm_national"}
    bu = gb.bottom_up(pts)
    assert bu.empty  # only one region in the synthetic mart: France is never complete

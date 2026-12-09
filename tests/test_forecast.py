from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_load

from gridcast.forecast import as_of_series, forecast_day
from gridcast.holidays import clean_history, holiday_adjust
from gridcast.models import MSTLForecaster, Persistence168h
from gridcast.models.intervals import RelativeBand, fit_band, rolling_bands
from gridcast.timegrid import issue_time, to_local_grid

NO_HOLIDAYS = frozenset()


@pytest.mark.parametrize("model", [Persistence168h(), MSTLForecaster(train_weeks=4)])
def test_forecast_ignores_everything_at_or_after_issue_time(model):
    target = date(2026, 3, 10)
    s = synthetic_load("2026-01-01", 75)
    poisoned = s.copy()
    poisoned[poisoned.index >= issue_time(target)] = 1e9
    a = forecast_day(model, s, target, holidays=NO_HOLIDAYS)
    b = forecast_day(model, poisoned, target, holidays=NO_HOLIDAYS)
    np.testing.assert_allclose(a.q50, b.q50)
    assert (a.data_as_of_utc < issue_time(target)).all()
    assert len(a) == 48 and a.q50.notna().all()


def test_mstl_tracks_a_clean_seasonal_series():
    target = date(2026, 3, 10)
    s = synthetic_load("2026-01-01", 75)
    fc = forecast_day(MSTLForecaster(train_weeks=4), s, target, holidays=NO_HOLIDAYS)
    err = np.abs(s.reindex(fc.ts_utc).to_numpy() - fc.q50.to_numpy())
    assert err.mean() < 1000  # noise sd is 300 MW on a 55 GW level


def test_band_is_applied_relative_to_q50():
    fc = forecast_day(
        Persistence168h(), synthetic_load("2026-01-01", 40), date(2026, 2, 3),
        band=RelativeBand(-0.05, 0.04, 999), holidays=NO_HOLIDAYS,
    )  # fmt: skip
    np.testing.assert_allclose(fc.q05, fc.q50 * 0.95)
    np.testing.assert_allclose(fc.q95, fc.q50 * 1.04)


def test_as_of_uses_only_rows_ingested_by_t0():
    ts = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    rev = pd.DataFrame(
        {
            "ts_utc": [ts, ts, ts + pd.Timedelta("30min")],
            "ingested_at_utc": pd.to_datetime(
                ["2026-12-01 10:20", "2026-12-01 13:00", "2026-12-01 13:00"], utc=True
            ),
            "consommation": [60000.0, 61000.0, 0.0],
        }
    )
    s = as_of_series(rev, pd.Timestamp("2026-12-01 11:00", tz="UTC"))
    assert s.to_dict() == {ts: 60000.0}  # the later revision and future slot are invisible
    later = as_of_series(rev, pd.Timestamp("2026-12-02", tz="UTC"))
    assert later.to_dict() == {ts: 61000.0}  # 0 MW is a sentinel, dropped


def test_rolling_band_skips_the_day_before_issue():
    days = pd.date_range("2026-01-01", periods=40, freq="D")
    rows = []
    for i, d in enumerate(days):
        err = 0.5 if i == 38 else 0.01  # a huge miss on the day just before the last day
        rows += [{"target_date": d, "y": 100 * (1 + err * s), "q50": 100.0} for s in (-1, 1)] * 200
    bands = rolling_bands(pd.DataFrame(rows), window_days=28)
    last = bands[days[-1]]
    assert last.hi == pytest.approx(0.01)  # day 38 is D-1 for day 39: excluded
    assert fit_band(np.ones(5), np.ones(5)) is None


def test_holiday_cleaning_and_sunday_reshape():
    s = synthetic_load("2026-04-01", 60)
    local = to_local_grid(s)
    hol = frozenset({date(2026, 5, 1)})
    dirty = local.copy()
    day = dirty.index.normalize() == pd.Timestamp("2026-05-01")
    dirty[day] -= 9000
    cleaned = clean_history(dirty, hol)
    np.testing.assert_allclose(
        cleaned[day], local[local.index.normalize() == pd.Timestamp("2026-04-24")]
    )
    targets = pd.date_range("2026-06-05", periods=48, freq="30min")  # a Friday
    q50 = np.full(48, 55000.0)
    adj = holiday_adjust(q50, targets, local[local.index < "2026-06-01"], date(2026, 6, 5))
    assert (adj < q50).mean() > 0.9  # Sunday-like: lower almost everywhere

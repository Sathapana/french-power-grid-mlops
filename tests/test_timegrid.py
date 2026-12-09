from datetime import date

import pandas as pd

from gridcast.timegrid import issue_time, target_slots, to_local_grid


def test_issue_time_is_noon_paris_the_day_before():
    assert issue_time(date(2026, 1, 15)) == pd.Timestamp("2026-01-14 11:00", tz="UTC")
    assert issue_time(date(2026, 7, 15)) == pd.Timestamp("2026-07-14 10:00", tz="UTC")


def test_target_slots_match_published_dst_counts():
    assert len(target_slots(date(2026, 1, 15))) == 48
    spring = target_slots(date(2026, 3, 29))
    assert len(spring) == 46
    assert not (spring.ts_paris.dt.hour == 2).any()
    autumn = target_slots(date(2025, 10, 26))
    assert len(autumn) == 48  # eCO2mix publishes only the CET pass of 02:00-02:45
    two = autumn[autumn.ts_paris.dt.hour == 2]
    assert list(two.ts_utc) == list(
        pd.to_datetime(["2025-10-26 01:00", "2025-10-26 01:30"], utc=True)
    )
    assert autumn.ts_utc.is_monotonic_increasing


def test_local_grid_is_regular_and_fills_short_gaps():
    idx = pd.date_range("2026-01-05", periods=200, freq="30min", tz="UTC")
    s = pd.Series(range(200), index=idx, dtype=float).drop(idx[50:53])
    grid = to_local_grid(s)
    assert grid.index.tz is None
    assert (grid.index.to_series().diff().dropna() == pd.Timedelta(minutes=30)).all()
    assert grid.notna().all() and len(grid) == 200


def test_local_grid_drops_quarter_hours():
    idx = pd.date_range("2026-01-05", periods=8, freq="15min", tz="UTC")
    assert len(to_local_grid(pd.Series(1.0, index=idx))) == 4

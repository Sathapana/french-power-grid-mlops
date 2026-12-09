import numpy as np
import pandas as pd

from gridcast.alerts import evaluate


def frame(y, lo=90.0, hi=110.0):
    ts = pd.date_range("2026-01-05", periods=len(y), freq="30min", tz="UTC")
    return pd.DataFrame({"ts_utc": ts, "y": np.asarray(y, float), "q05": lo, "q95": hi})


def kinds(alerts):
    return [a.kind for a in alerts]


# Band 90..110 (width 20): severity >= 1 means beyond 130 or below 70.


def test_one_slot_outside_is_not_an_alert():
    assert evaluate(frame([100, 140, 100, 101, 99])) == []


def test_two_consecutive_slots_fire_on_the_second():
    alerts = evaluate(frame([100, 135, 140, 100, 99]))
    assert kinds(alerts) == ["load"]
    assert alerts[0].ts_utc == pd.Timestamp("2026-01-05 01:00", tz="UTC")
    assert alerts[0].severity == (140 - 110) / 20


def test_small_excursions_do_not_page():
    # Outside the band for 3 h, but never a full band width beyond it.
    assert evaluate(frame([100, 115, 120, 125, 121, 118, 116, 112, 100])) == []


def test_cooldown_suppresses_repeats_for_two_hours():
    # Varying values: identical ones would be a flat line (DQ), not a load anomaly.
    y = [100, 135, 136, 137, 138, 139, 100, 101, 102, 103, 104]
    assert kinds(evaluate(frame(y))) == ["load"]  # outside 00:30-02:30, fires 01:00 only
    y = [135, 136, 137, 138, 139, 140, 141, 100, 101, 102]
    alerts = evaluate(frame(y))
    assert kinds(alerts) == ["load", "load"]  # slot 1 (00:30), again at slot 5 (02:30)
    assert alerts[1].ts_utc - alerts[0].ts_utc == pd.Timedelta(hours=2)


def test_flatline_raises_dq_and_blocks_load():
    y = [100, 130, 130, 130, 130, 100, 101, 99]
    assert kinds(evaluate(frame(y))) == ["dq_flatline"]


def test_missing_actual_is_dq_and_breaks_the_run():
    y = [100, 140, np.nan, 140, 100]
    assert kinds(evaluate(frame(y))) == ["dq_missing"]

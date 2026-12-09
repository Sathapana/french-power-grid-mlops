from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from conftest import raw_national

from gridcast.ingest import revision_log as rl
from gridcast.ingest.normalize import normalize

T0 = datetime(2026, 12, 9, 12, tzinfo=UTC)


def _snap(ts, **kw):
    return rl.with_row_hash(normalize(raw_national(ts, **kw), "national"))


def _run(state, hashed, at):
    changed = rl.changed_rows(hashed, state)
    stamped = rl.stamp(changed, at)
    return stamped, rl.next_state(state, stamped, at - timedelta(days=30))


def test_first_run_versions_everything_then_identical_run_is_noop(quarter_hours):
    ts = quarter_hours("2026-12-09T00:00Z", 8)
    stamped, state = _run(rl.empty_state(), _snap(ts), T0)
    assert len(stamped) == 8
    stamped2, state2 = _run(state, _snap(ts), T0 + timedelta(hours=1))
    assert stamped2.empty
    assert len(state2) == 8


def test_single_value_revision_is_logged_once(quarter_hours):
    ts = quarter_hours("2026-12-09T00:00Z", 4)
    _, state = _run(rl.empty_state(), _snap(ts), T0)
    revised = [60000.0, 60000.0, 61234.0, 60000.0]
    stamped, state = _run(state, _snap(ts, consommation=revised), T0 + timedelta(hours=1))
    assert len(stamped) == 1
    assert stamped["consommation"].iloc[0] == 61234.0
    assert stamped["ingested_at_utc"].iloc[0] == pd.Timestamp(T0 + timedelta(hours=1))


def test_new_all_null_column_does_not_relog(quarter_hours):
    ts = quarter_hours("2026-12-09T00:00Z", 4)
    _, state = _run(rl.empty_state(), _snap(ts), T0)
    stamped, _ = _run(state, _snap(ts, brand_new_field=[None] * 4), T0 + timedelta(hours=1))
    assert stamped.empty


def test_nature_change_counts_as_revision(quarter_hours):
    ts = quarter_hours("2026-12-09T00:00Z", 2)
    _, state = _run(rl.empty_state(), _snap(ts), T0)
    stamped, _ = _run(state, _snap(ts, nature=["Données consolidées"] * 2), T0 + timedelta(1))
    assert len(stamped) == 2


def test_rows_with_no_published_value_are_not_versioned(quarter_hours):
    ts = quarter_hours("2026-12-10T00:00Z", 3)
    raw = raw_national(ts, consommation=[np.nan] * 3)
    raw["prevision_j1"] = [np.nan, 61000, np.nan]
    raw["hydraulique_fil_eau_eclusee"] = None
    hashed = rl.with_row_hash(normalize(raw, "national"))
    # only the future slot that already carries RTE's as-published day-ahead forecast survives
    assert len(hashed) == 1
    assert hashed["prevision_j1"].iloc[0] == 61000


def test_state_prunes_keys_before_keep_since(quarter_hours):
    ts = quarter_hours("2026-12-01T00:00Z", 4)
    stamped = rl.stamp(rl.changed_rows(_snap(ts), rl.empty_state()), T0)
    state = rl.next_state(rl.empty_state(), stamped, datetime(2026, 12, 5, tzinfo=UTC))
    assert state.empty


def test_fetch_window_keeps_extra_day_of_state():
    start, keep_since = rl.fetch_window(T0, timedelta(days=7))
    assert start == T0 - timedelta(days=7)
    assert keep_since == start - timedelta(days=1)

from __future__ import annotations

import pandas as pd
import pytest
from conftest import raw_national, raw_regional

from gridcast.ingest.normalize import normalize


def test_national_shape_and_types(quarter_hours):
    out = normalize(raw_national(quarter_hours("2026-12-09T00:00Z", 4)), "national")
    assert list(out.columns[:3]) == ["region_code", "ts_utc", "nature"]
    assert (out["region_code"] == "FR").all()
    assert str(out["ts_utc"].dt.tz) == "UTC"
    # text-typed numeric coerced, local-time strings and junk columns dropped
    assert out["hydraulique_fil_eau_eclusee"].dtype == "float64"
    assert out["hydraulique_fil_eau_eclusee"].iloc[0] == 4200.0
    for dropped in ("date", "heure", "perimetre", "date_heure", "column_68"):
        assert dropped not in out.columns


def test_regional_codes_zero_padded(quarter_hours):
    raw = raw_regional(quarter_hours("2026-12-09T00:00Z", 2), codes=("11", "93"))
    raw.loc[raw["code_insee_region"] == "93", "code_insee_region"] = "93 "
    out = normalize(raw, "regional")
    assert sorted(out["region_code"].unique()) == ["11", "93"]
    assert out["pompage"].dtype == "float64"


def test_refuses_naive_timestamps(quarter_hours):
    raw = raw_national(quarter_hours("2026-12-09T00:00Z", 2))
    raw["date_heure"] = raw["date_heure"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        normalize(raw, "national")


@pytest.mark.parametrize(
    ("paris_day", "expected_slots"),
    [("2024-03-31", 92), ("2024-10-27", 100), ("2024-08-15", 96)],  # 23h, 25h, normal
)
def test_dst_days_have_unique_utc_keys(paris_day, expected_slots):
    start = pd.Timestamp(paris_day, tz="Europe/Paris")
    end = start + pd.DateOffset(days=1)  # calendar day (23/24/25 h), not a fixed 24 h
    # Build the Paris civil day in UTC: the repeated 02:00-02:45 autumn hour must not collide.
    ts = pd.date_range(
        start.tz_convert("UTC"), end.tz_convert("UTC"), freq="15min", inclusive="left"
    )
    out = normalize(raw_national(ts), "national")
    assert len(out) == expected_slots
    assert out["ts_utc"].is_unique
    # local "heure" strings DO repeat in autumn, which is exactly why they are dropped
    if expected_slots == 100:
        assert raw_national(ts)["heure"].duplicated().sum() == 4


def test_duplicate_keys_keep_last(quarter_hours):
    ts = quarter_hours("2026-12-09T00:00Z", 2)
    raw = pd.concat([raw_national(ts), raw_national(ts, consommation=[1.0, 2.0])])
    out = normalize(raw, "national")
    assert len(out) == 2
    assert out["consommation"].tolist() == [1.0, 2.0]

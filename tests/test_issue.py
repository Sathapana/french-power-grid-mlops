import sys
from pathlib import Path

import pandas as pd
import pytest

from gridcast.issue import issue, latest_forecast
from gridcast.store import LocalStore, read_parquet, to_parquet_bytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_api_fixture import NOW, card, synthetic_revisions  # noqa: E402

TARGET = pd.Timestamp("2026-12-10").date()


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path)
    s.commit(
        {"revisions/national_tr/date=a/r.parquet": to_parquet_bytes(synthetic_revisions(NOW))},
        "seed",
    )
    return s


def test_issue_writes_one_forecast_file(store):
    out = issue(store, card(), TARGET, now=NOW)
    assert out["slots"] == 48
    df = read_parquet(store, out["path"])
    assert list(df.columns)[:3] == ["region_code", "target_date", "ts_utc"]
    assert (df.q05 < df.q50).all() and (df.q50 < df.q95).all()
    assert (df.issue_at_utc == pd.Timestamp("2026-12-09 11:00", tz="UTC")).all()
    assert latest_forecast(store, TARGET).equals(df)


def test_issue_refuses_to_run_before_noon_paris(store):
    with pytest.raises(ValueError, match="too early"):
        issue(store, card(), TARGET, now=pd.Timestamp("2026-12-09 10:59", tz="UTC"))


def test_late_run_uses_only_data_known_at_issue_time(store):
    # A revision ingested after noon must not change a forecast issued "late".
    late = synthetic_revisions(NOW).assign(
        consommation=1.0e6, ingested_at_utc=pd.Timestamp("2026-12-09 15:00", tz="UTC")
    )
    store.commit({"revisions/national_tr/date=b/late.parquet": to_parquet_bytes(late)}, "late")
    out = issue(store, card(), TARGET, now=pd.Timestamp("2026-12-09 18:00", tz="UTC"))
    df = read_parquet(store, out["path"])
    assert df.q50.max() < 1.0e5
    assert pd.Timestamp(out["data_as_of_utc"]) < pd.Timestamp("2026-12-09 11:00", tz="UTC")


def test_second_trigger_is_a_no_op(store):
    first = issue(store, card(), TARGET, now=NOW)
    again = issue(store, card(), TARGET, now=NOW + pd.Timedelta(minutes=5))
    assert again == {
        "target_date": "2026-12-10",
        "skipped": "already issued",
        "path": first["path"],
    }
    assert len(store.list("forecasts/")) == 1


def test_force_reissues_and_latest_wins(store):
    issue(store, card(), TARGET, now=NOW)
    second = issue(store, card(), TARGET, now=NOW + pd.Timedelta(minutes=5), force=True)
    assert len(store.list("forecasts/")) == 2
    latest = latest_forecast(store, TARGET)
    assert (latest.issued_at_utc == NOW + pd.Timedelta(minutes=5)).all()
    assert second["path"].endswith("__20261209T114500Z.parquet")

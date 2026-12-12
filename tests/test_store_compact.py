from datetime import UTC, date, datetime

import pandas as pd

from gridcast import jobs
from gridcast.ingest import weather
from gridcast.store import HubStore, LocalStore, read_parquet, read_parquet_tree, to_parquet_bytes


def test_read_parquet_tree_prunes_old_iso_partitions(tmp_path):
    store = LocalStore(tmp_path / "archive")
    df_old = pd.DataFrame({"x": [1]})
    df_new = pd.DataFrame({"x": [2]})
    df_fix = pd.DataFrame({"x": [3]})
    store.commit(
        {
            "revisions/national_tr/date=2026-10-01/a.parquet": to_parquet_bytes(df_old),
            "revisions/national_tr/date=2026-12-05/b.parquet": to_parquet_bytes(df_new),
            "revisions/national_tr/date=a/c.parquet": to_parquet_bytes(df_fix),
        },
        "seed",
    )
    out = read_parquet_tree(store, "revisions/national_tr/", since_date=date(2026, 12, 1))
    assert sorted(out["x"].tolist()) == [2, 3]


def test_hub_store_read_tree_passes_date_allow_patterns(tmp_path, monkeypatch):
    snap_dir = tmp_path / "snap"
    p = snap_dir / "revisions" / "national_tr" / "date=2026-12-10"
    p.mkdir(parents=True)
    pd.DataFrame({"x": [42]}).to_parquet(p / "r.parquet", index=False)

    seen = {}

    class FakeApi:
        def snapshot_download(self, repo_id, repo_type, allow_patterns):
            seen["patterns"] = allow_patterns
            return str(snap_dir)

    st = HubStore("owner/repo")
    st.api = FakeApi()
    out = read_parquet_tree(st, "revisions/national_tr/", since_date=date(2026, 12, 10))
    assert out["x"].tolist() == [42]
    assert any("date=2026-12-10/*" in pat for pat in seen["patterns"])


def test_compact_archive_dry_run_and_atomic_replace(tmp_path):
    store = LocalStore(tmp_path / "archive")
    t1 = pd.Timestamp("2025-01-10 01:00", tz="UTC")
    t2 = pd.Timestamp("2025-01-10 02:00", tz="UTC")
    df1 = pd.DataFrame({"ts_utc": [t1], "val": [1.0]})
    df2 = pd.DataFrame({"ts_utc": [t1, t2], "val": [1.0, 2.0]})
    store.commit(
        {
            "revisions/national_tr/date=2025-01-10/h01.parquet": to_parquet_bytes(df1),
            "revisions/national_tr/date=2025-01-10/h02.parquet": to_parquet_bytes(df2),
            "revisions/national_tr/date=2999-01-01/h01.parquet": to_parquet_bytes(df1),
            "revisions/national_tr/date=2999-01-01/h02.parquet": to_parquet_bytes(df2),
        },
        "seed",
    )
    dry = jobs.compact_archive(f"local:{tmp_path / 'archive'}", older_than_days=30, dry_run=True)
    assert dry["partitions_compacted"] == 1 and dry["files_removed"] == 2
    assert len(store.list("revisions/national_tr/date=2025-01-10/")) == 2

    res = jobs.compact_archive(f"local:{tmp_path / 'archive'}", older_than_days=30, dry_run=False)
    assert res["partitions_compacted"] == 1 and res["files_removed"] == 2
    files = store.list("revisions/national_tr/date=2025-01-10/")
    assert files == ["revisions/national_tr/date=2025-01-10/compacted.parquet"]
    merged = read_parquet(store, files[0])
    assert len(merged) == 2 and merged["val"].tolist() == [1.0, 2.0]
    # Recent partition is untouched.
    assert len(store.list("revisions/national_tr/date=2999-01-01/")) == 2


def test_weather_recent_cache_hit_and_stale_fallback(tmp_path, monkeypatch):
    store = LocalStore(tmp_path / "archive")
    now = datetime(2026, 12, 11, 11, 0, tzinfo=UTC)
    ts = pd.date_range("2026-11-10", "2026-12-11 10:00", freq="h", tz="UTC")
    df_obs = pd.DataFrame(
        {
            "station_id": "75114001",
            "ts_utc": ts,
            "temp_c": 9.0,
            "rel_humidity_pct": 80.0,
            "wind_ms": 3.0,
        }
    )

    fetch_calls = 0

    def fake_fetch(start, end, http=None, st=None):
        nonlocal fetch_calls
        fetch_calls += 1
        return df_obs

    monkeypatch.setattr(weather, "fetch_observations", fake_fetch)
    meta = weather.cache_recent_observations(store, days=30, now=now)
    assert meta["path"] == weather.RECENT_OBS_PATH and fetch_calls == 1

    # Fresh cache hit: does not call fetch_observations again.
    t0 = pd.Timestamp("2026-12-11 11:00", tz="UTC")
    got = weather.load_cached_observations(store, date(2026, 11, 25), date(2026, 12, 11), t0)
    assert fetch_calls == 1 and not got.empty

    # Stale t0 beyond cache coverage: falls back to fetch_observations.
    weather.load_cached_observations(
        store, date(2026, 11, 25), date(2026, 12, 20), t0 + pd.Timedelta(days=5)
    )
    assert fetch_calls == 2


def test_hub_store_read_tree_filters_cached_stale_files_and_compact_rejects_weather(tmp_path):
    import pytest

    snap_dir = tmp_path / "snap"
    old_p = snap_dir / "revisions" / "national_tr" / "date=2026-10-01"
    new_p = snap_dir / "revisions" / "national_tr" / "date=2026-12-10"
    old_p.mkdir(parents=True)
    new_p.mkdir(parents=True)
    pd.DataFrame({"x": [1]}).to_parquet(old_p / "r.parquet", index=False)
    pd.DataFrame({"x": [2]}).to_parquet(new_p / "r.parquet", index=False)

    class FakeApi:
        def snapshot_download(self, repo_id, repo_type, allow_patterns):
            return str(snap_dir)

    st = HubStore("owner/repo")
    st.api = FakeApi()
    out = read_parquet_tree(st, "revisions/national_tr/", since_date=date(2026, 12, 1))
    assert out["x"].tolist() == [2]

    with pytest.raises(ValueError, match="weather/openmeteo_live"):
        jobs.compact_archive(f"local:{tmp_path}", prefixes=("weather/openmeteo_live/",))

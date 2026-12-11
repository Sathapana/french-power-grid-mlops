"""Postgres loader tests. Run with: pytest -m postgres (needs GRIDCAST_PG_DSN)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import psycopg
import pytest
from conftest import raw_national

from gridcast import pg
from gridcast.ingest import revision_log as rl
from gridcast.ingest.normalize import normalize

pytestmark = pytest.mark.postgres


@pytest.fixture
def table():
    name = f"t_{uuid.uuid4().hex[:8]}"
    yield name
    with psycopg.connect(pg.dsn_from_env()) as conn:
        conn.execute(f"DROP TABLE IF EXISTS raw.{name}")


def _count(table: str) -> int:
    with psycopg.connect(pg.dsn_from_env()) as conn:
        return conn.execute(f"SELECT count(*) FROM raw.{table}").fetchone()[0]


def test_full_refresh_replaces_rows(table, quarter_hours):
    df = normalize(raw_national(quarter_hours("2024-10-26T22:00Z", 100)), "national")
    assert pg.load_full_refresh(pg.dsn_from_env(), table, df) == 100
    assert pg.load_full_refresh(pg.dsn_from_env(), table, df.head(10)) == 10
    assert _count(table) == 10


def test_append_is_idempotent_and_adds_new_columns(table, quarter_hours):
    ts = quarter_hours("2026-12-09T00:00Z", 4)
    at = datetime(2026, 12, 9, 12, tzinfo=UTC)
    rows = rl.stamp(rl.with_row_hash(normalize(raw_national(ts), "national")), at)
    dsn = pg.dsn_from_env()
    assert pg.load_append_idempotent(dsn, table, rows) == 4
    assert pg.load_append_idempotent(dsn, table, rows) == 0
    later = rl.stamp(
        rl.with_row_hash(normalize(raw_national(ts, new_field=[1.0] * 4), "national")),
        datetime(2026, 12, 9, 13, tzinfo=UTC),
    )
    assert pg.load_append_idempotent(dsn, table, later) == 4
    assert _count(table) == 8


def test_upsert_updates_only_changed_rows(table):
    import pandas as pd

    ts = pd.date_range("2026-12-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({"station_id": "75114001", "ts_utc": ts, "temp_c": [1.0, 2.0, 3.0]})
    dsn = pg.dsn_from_env()
    assert pg.load_upsert(dsn, table, df, ["station_id", "ts_utc"]) == 3
    assert pg.load_upsert(dsn, table, df, ["station_id", "ts_utc"]) == 0  # unchanged: no-op
    df.loc[1, "temp_c"] = 2.5  # Météo-France corrected one hour
    assert pg.load_upsert(dsn, table, df, ["station_id", "ts_utc"]) == 1
    with psycopg.connect(dsn) as conn:
        got = conn.execute(f"SELECT temp_c FROM raw.{table} ORDER BY ts_utc").fetchall()
    assert [r[0] for r in got] == [1.0, 2.5, 3.0]

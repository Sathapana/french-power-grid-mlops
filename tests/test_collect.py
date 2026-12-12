from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from conftest import FakeOdre, raw_national, raw_regional

from gridcast.ingest.backfill import backfill
from gridcast.ingest.collect import collect
from gridcast.ingest.odre import since_filter
from gridcast.store import LocalStore, read_parquet

T0 = datetime(2026, 12, 9, 12, 5, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path / "archive")


def _client(quarter_hours, consommation=None):
    ts = quarter_hours("2026-12-09T00:00Z", 4)
    return FakeOdre(
        {
            "eco2mix-national-tr": raw_national(ts, consommation=consommation),
            "eco2mix-regional-tr": raw_regional(ts),
        }
    )


def test_collect_writes_revisions_state_and_heartbeat(store, quarter_hours):
    client = _client(quarter_hours)
    results = collect(client, store, now=T0)

    assert [r.dataset for r in results] == ["national_tr", "regional_tr"]
    assert results[0].new_keys == 4 and results[1].new_keys == 8
    assert client.calls[0] == (
        "eco2mix-national-tr",
        since_filter(T0.replace(second=0) - timedelta(days=7)),
    )
    assert len(store.list("revisions/national_tr/")) == 1
    assert len(store.list("revisions/regional_tr/")) == 1
    beat = json.loads(store.read_bytes(store.list("runs/collect/")[0]))
    assert beat["results"][0]["quota_remaining"] == 49_000


def test_collect_is_idempotent_and_captures_revisions(store, quarter_hours):
    collect(_client(quarter_hours), store, now=T0)
    second = collect(_client(quarter_hours), store, now=T0 + timedelta(hours=1))
    assert all(r.changed_rows == 0 for r in second)
    assert len(store.list("revisions/national_tr/")) == 1  # nothing new => no file
    assert len(store.list("runs/collect/")) == 2  # but the heartbeat always lands

    revised = [60000.0, 60500.0, 60000.0, 60000.0]
    third = collect(_client(quarter_hours, revised), store, now=T0 + timedelta(hours=2))
    assert third[0].revised_keys == 1 and third[0].new_keys == 0
    files = store.list("revisions/national_tr/")
    assert len(files) == 2
    log = read_parquet(store, files[-1])
    assert log["consommation"].tolist() == [60500.0]


def test_collect_rejects_cons_def(store, quarter_hours):
    with pytest.raises(ValueError, match="provisional"):
        collect(_client(quarter_hours), store, datasets=("national_cons_def",), now=T0)


def test_backfill_rejects_tr(tmp_path):
    with pytest.raises(ValueError, match="revision log"):
        backfill(object(), "national_tr", tmp_path)  # type: ignore[arg-type]


def test_since_filter_requires_tz():
    assert since_filter(T0) == "date_heure >= date'2026-12-09T12:05:00Z'"
    with pytest.raises(ValueError):
        since_filter(T0.replace(tzinfo=None))


def test_since_filter_converts_non_utc_to_utc():
    from zoneinfo import ZoneInfo

    paris_dt = datetime(2026, 7, 14, 14, 5, tzinfo=ZoneInfo("Europe/Paris"))
    assert since_filter(paris_dt) == "date_heure >= date'2026-07-14T12:05:00Z'"


def test_odre_client_fails_fast_on_400_and_retries_503(monkeypatch):
    import httpx

    from gridcast.ingest.odre import OdreClient, OdreClientError

    monkeypatch.setattr("gridcast.ingest.odre.time.sleep", lambda _: None)
    attempts = 0

    def bad_request(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, content=b"bad query")

    with (
        OdreClient(retries=3, http=httpx.Client(transport=httpx.MockTransport(bad_request))) as c,
        pytest.raises(OdreClientError, match="HTTP 400"),
    ):
        c.export_parquet("eco2mix-national-tr")
    assert attempts == 1

    attempts = 0

    def flaky(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            return httpx.Response(503, content=b"unavailable")
        return httpx.Response(200, content=b"ok")

    with OdreClient(retries=3, http=httpx.Client(transport=httpx.MockTransport(flaky))) as c:
        data, _ = c.export_parquet("eco2mix-national-tr")
    assert attempts == 2 and data == b"ok"

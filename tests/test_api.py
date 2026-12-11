from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FIXTURE = Path(__file__).parent / "fixtures" / "api"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{FIXTURE / 'archive'}")
    monkeypatch.setenv("GRIDCAST_MODEL_CARD", str(FIXTURE / "model.json"))
    monkeypatch.delenv("GRIDCAST_PG_DSN", raising=False)
    from gridcast.serve import api

    api._cache.clear()
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model"] == "persistence_168h-fixture"


def test_predict_returns_48_banded_slots(client):
    r = client.get("/predict", params={"date": "2026-12-10", "region": "FR"})
    assert r.status_code == 200
    body = r.json()
    assert body["n_slots"] == 48 and body["model_version"] == "persistence_168h-fixture"
    assert body["issue_at_utc"].startswith("2026-12-09T11:00")
    s = body["slots"][20]
    assert s["q05"] < s["q50"] < s["q95"]


def test_predict_unknown_date_or_region(client):
    assert client.get("/predict", params={"date": "2026-12-11"}).status_code == 404
    assert client.get("/predict", params={"date": "2026-12-10", "region": "11"}).status_code == 404
    assert client.get("/predict", params={"date": "not-a-date"}).status_code == 422


def test_metrics_exposed(client):
    client.get("/predict", params={"date": "2026-12-10"})
    text = client.get("/metrics").text
    assert "http_requests_total" in text and "gridcast_forecast_age_hours" in text


def test_health_degraded_without_model(client, monkeypatch):
    from gridcast.serve import api

    monkeypatch.setenv("GRIDCAST_MODEL_CARD", "does/not/exist.json")
    api._cache.clear()
    assert client.get("/health").status_code == 503


def test_empty_hf_token_means_anonymous(monkeypatch):
    # docker-compose passes HF_TOKEN="" when unset; that must not become "Bearer ".
    monkeypatch.setenv("HF_TOKEN", "")
    from gridcast.store import HubStore

    assert HubStore("owner/repo").api.token is None


def test_lightgbm_card_serves_regions_from_its_own_forecast(tmp_path, monkeypatch):
    """With a LightGBM card the API serves its 13 series, not another model's file."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_issue_gbm import NOW, SNAP, TARGET, hourly_temps, make_card, observations, revisions

    from gridcast.issue import issue
    from gridcast.store import LocalStore, to_parquet_bytes

    store = LocalStore(tmp_path / "archive")
    nat, reg = revisions()
    store.commit(
        {
            "revisions/national_tr/date=a/r.parquet": to_parquet_bytes(nat),
            "revisions/regional_tr/date=a/r.parquet": to_parquet_bytes(reg),
            SNAP: to_parquet_bytes(hourly_temps("2026-12-09", 72)),
        },
        "seed",
    )
    card = make_card(tmp_path / "model")
    issue(store, card, TARGET, now=NOW, observations=observations)
    # A later file from another model for the same date must not be served.
    path = store.list(f"forecasts/date={TARGET}/")[0]
    other = path.replace("lgbm-fixture__", "zz-other__").replace("T1140", "T2359")
    store.commit({other: store.read_bytes(path)}, "other")

    monkeypatch.setenv("GRIDCAST_STORE", f"local:{tmp_path / 'archive'}")
    monkeypatch.setenv("GRIDCAST_MODEL_CARD", str(tmp_path / "model" / "model.json"))
    from gridcast.serve import api

    api._cache.clear()
    client = TestClient(api.app)
    r = client.get("/predict", params={"date": str(TARGET), "region": "11"})
    assert r.status_code == 200
    body = r.json()
    assert body["region"] == "11" and body["n_slots"] == 48
    assert body["model_version"] == "lgbm-fixture"
    assert client.get("/predict", params={"date": str(TARGET), "region": "94"}).status_code == 404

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

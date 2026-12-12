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
    assert body["is_fallback"] is False
    assert client.get("/predict", params={"date": str(TARGET), "region": "94"}).status_code == 404


def test_predict_does_not_negative_cache_missing_forecast(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_issue_gbm import NOW, SNAP, TARGET, hourly_temps, make_card, observations, revisions

    from gridcast.issue import issue
    from gridcast.serve import api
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
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{tmp_path / 'archive'}")
    monkeypatch.setenv("GRIDCAST_MODEL_CARD", str(tmp_path / "model" / "model.json"))
    api._cache.clear()
    c = TestClient(api.app)

    assert c.get("/predict", params={"date": str(TARGET), "region": "FR"}).status_code == 404
    issue(store, card, TARGET, now=NOW, observations=observations)
    # Without clearing cache, the newly issued forecast must be served immediately.
    r = c.get("/predict", params={"date": str(TARGET), "region": "FR"})
    assert r.status_code == 200 and r.json()["is_fallback"] is False


def test_fallback_does_not_poison_production_or_regions(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_issue_gbm import NOW, SNAP, TARGET, hourly_temps, make_card, observations, revisions

    from gridcast.issue import issue
    from gridcast.serve import api
    from gridcast.store import LocalStore, read_parquet, to_parquet_bytes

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
    # Seed a fallback FR-only forecast first (simulating failed LightGBM + succeeded MSTL).
    fx_store = LocalStore(FIXTURE / "archive")
    api_fixture_fc = read_parquet(fx_store, fx_store.list("forecasts/date=2026-12-10/")[0])
    fb_path = f"forecasts/date={TARGET}/mstl-fallback__20261209T110500Z.parquet"
    store.commit({fb_path: to_parquet_bytes(api_fixture_fc)}, "fallback")
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{tmp_path / 'archive'}")
    monkeypatch.setenv("GRIDCAST_MODEL_CARD", str(tmp_path / "model" / "model.json"))
    api._cache.clear()
    c = TestClient(api.app)

    r1 = c.get("/predict", params={"date": str(TARGET), "region": "FR"})
    assert r1.status_code == 200 and r1.json()["is_fallback"] is True

    # Now production LightGBM is issued: regional & FR queries must pick up production immediately.
    issue(store, card, TARGET, now=NOW, observations=observations)
    r_reg = c.get("/predict", params={"date": str(TARGET), "region": "11"})
    r_fr = c.get("/predict", params={"date": str(TARGET), "region": "FR"})
    assert r_reg.status_code == 200 and r_reg.json()["is_fallback"] is False
    assert r_fr.status_code == 200 and r_fr.json()["is_fallback"] is False


def test_load_card_metadata_only_skips_snapshot_download(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    import huggingface_hub
    from test_issue_gbm import make_card

    card = make_card(tmp_path / "model")
    model_json = tmp_path / "model" / "model.json"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(model_json))

    def fail_snapshot(*a, **kw):
        raise AssertionError("snapshot_download must not be called when load_weights=False")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_snapshot)

    from gridcast.hub import load_card

    loaded = load_card("hf:owner/repo", load_weights=False)
    assert loaded.version == card.version
    with pytest.raises(ValueError, match="not loaded"):
        loaded.forecaster()


def test_health_caches_store_check_and_predict_returns_503_on_broken_card(client, monkeypatch):
    from gridcast.serve import api

    calls = 0
    orig_store = api._store()
    orig_list = orig_store.list

    def counting_list(prefix):
        nonlocal calls
        calls += 1
        return orig_list(prefix)

    monkeypatch.setattr(orig_store, "list", counting_list)
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    assert calls == 1

    monkeypatch.setenv("GRIDCAST_MODEL_CARD", "does/not/exist.json")
    api._cache.clear()
    assert client.get("/predict", params={"date": "2026-12-10"}).status_code == 503


def test_metrics_use_bounded_region_label(client):
    client.get("/predict", params={"date": "2026-12-10", "region": "FR"})
    text = client.get("/metrics").text
    assert 'gridcast_forecast_age_hours{region="FR"}' in text
    assert 'date="2026-12-10"' not in text


def test_forecast_age_gauge_not_overwritten_by_older_date(tmp_path, monkeypatch):
    import pandas as pd

    from gridcast.serve import api
    from gridcast.store import LocalStore, read_parquet, to_parquet_bytes

    fx_store = LocalStore(FIXTURE / "archive")
    df_new = read_parquet(fx_store, fx_store.list("forecasts/date=2026-12-10/")[0])
    df_old = df_new.assign(
        target_date=pd.Timestamp("2020-01-01"),
        issued_at_utc=pd.Timestamp("2019-12-31 11:30", tz="UTC"),
    )
    store = LocalStore(tmp_path / "archive")
    p_new = "forecasts/date=2026-12-10/persistence_168h-fixture__20261209T110500Z.parquet"
    p_old = "forecasts/date=2020-01-01/persistence_168h-fixture__20191231T113000Z.parquet"
    store.commit(
        {p_new: to_parquet_bytes(df_new), p_old: to_parquet_bytes(df_old)},
        "seed",
    )
    monkeypatch.setenv("GRIDCAST_STORE", f"local:{tmp_path / 'archive'}")
    monkeypatch.setenv("GRIDCAST_MODEL_CARD", str(FIXTURE / "model.json"))
    api._cache.clear()
    c = TestClient(api.app)

    assert c.get("/predict", params={"date": "2026-12-10", "region": "FR"}).status_code == 200
    age_after_new = api.FORECAST_AGE.labels(region="FR")._value.get()
    assert c.get("/predict", params={"date": "2020-01-01", "region": "FR"}).status_code == 200
    assert api.FORECAST_AGE.labels(region="FR")._value.get() == age_after_new

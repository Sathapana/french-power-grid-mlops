"""Forecast API: serves what the daily issuer wrote; it never trains or refits.

- ``GET /predict?date=YYYY-MM-DD&region=FR``: the latest forecast the production model
  issued for that Paris date (any model's latest if the production model issued none):
  46/48 slots with q05/q50/q95, the model version, the issue time and the data as-of time.
  Regions: ``FR`` and, for a LightGBM card, the 12 INSEE region codes.
- ``GET /health``: 200 when the forecast store and the model card are readable; the
  warehouse is checked too when ``GRIDCAST_PG_DSN`` is set, but only reported.
- ``GET /metrics``: Prometheus metrics (request latency and counts, plus forecast age).

Config (env): ``GRIDCAST_STORE`` (local:<dir> or hf:<owner>/<repo>),
``GRIDCAST_MODEL_CARD`` (model.json path or hf:<owner>/<repo>[@rev]), optional
``GRIDCAST_PG_DSN``. Store reads are cached for ``CACHE_SECONDS`` so a hot /predict is a
dictionary lookup.
"""

from __future__ import annotations

import os
import time
from datetime import date
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from prometheus_client import Gauge
from prometheus_fastapi_instrumentator import Instrumentator

from gridcast.issue import latest_forecast
from gridcast.store import open_store

CACHE_SECONDS = 300

app = FastAPI(title="gridcast", version="0.3.0", description=__doc__)
Instrumentator().instrument(app).expose(app, include_in_schema=False)
FORECAST_AGE = Gauge(
    "gridcast_forecast_age_hours", "Hours since the served forecast was issued", ["date"]
)

_cache: dict[str, tuple[float, object]] = {}


def _cached(key: str, load):
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1]
    value = load()
    _cache[key] = (time.monotonic(), value)
    return value


def _store():
    return _cached(
        "store", lambda: open_store(os.environ.get("GRIDCAST_STORE", "local:data/archive"))
    )


def _card():
    from gridcast.hub import load_card

    return _cached(
        "card", lambda: load_card(os.environ.get("GRIDCAST_MODEL_CARD", "data/model/model.json"))
    )


@app.get("/health")
def health() -> JSONResponse:
    checks: dict[str, str] = {}
    ok = True
    try:
        _store().list("forecasts/")
        checks["store"] = "ok"
    except Exception as e:  # noqa: BLE001 - report any backend failure
        checks["store"], ok = f"error: {e.__class__.__name__}", False
    try:
        checks["model"] = _card().version
    except Exception as e:  # noqa: BLE001
        checks["model"], ok = f"error: {e.__class__.__name__}", False
    dsn = os.environ.get("GRIDCAST_PG_DSN")
    if dsn:
        try:
            import psycopg

            with psycopg.connect(dsn, connect_timeout=3) as conn:
                conn.execute("select 1")
            checks["warehouse"] = "ok"
        except Exception as e:  # noqa: BLE001
            checks["warehouse"] = f"error: {e.__class__.__name__}"  # reported, not fatal
    else:
        checks["warehouse"] = "not configured"
    return JSONResponse({"status": "ok" if ok else "degraded", **checks}, 200 if ok else 503)


@app.get("/predict")
def predict(
    target: Annotated[date, Query(alias="date", description="Paris date D, YYYY-MM-DD")],
    region: Annotated[str, Query(description="FR or an INSEE region code, e.g. 11")] = "FR",
) -> dict:
    card = _card()
    regions = set(getattr(card, "regions", ["FR"]))
    if region not in regions:
        raise HTTPException(404, f"region {region!r} not served (served: {sorted(regions)})")

    def load():
        df = latest_forecast(_store(), target, version=card.version)
        return df if df is not None else latest_forecast(_store(), target)

    df = _cached(f"fc:{target}", load)
    if df is not None:
        df = df[df["region_code"] == region]
    if df is None or df.empty:
        raise HTTPException(404, f"no forecast issued for {target} and region {region}")
    first = df.iloc[0]
    issued = pd.Timestamp(first["issued_at_utc"])
    FORECAST_AGE.labels(str(target)).set(
        (pd.Timestamp.now(tz="UTC") - issued).total_seconds() / 3600
    )
    slots = [
        {
            "ts_utc": r.ts_utc.isoformat(),
            "ts_paris": r.ts_paris.isoformat(),
            "q05": round(float(r.q05), 1),
            "q50": round(float(r.q50), 1),
            "q95": round(float(r.q95), 1),
        }
        for r in df.sort_values("ts_utc").itertuples()
    ]
    return {
        "date": str(target),
        "region": region,
        "unit": "MW",
        "model_version": first["model_version"],
        "issue_at_utc": pd.Timestamp(first["issue_at_utc"]).isoformat(),
        "data_as_of_utc": pd.Timestamp(first["data_as_of_utc"]).isoformat(),
        "issued_at_utc": issued.isoformat(),
        "n_slots": len(slots),
        "slots": slots,
    }

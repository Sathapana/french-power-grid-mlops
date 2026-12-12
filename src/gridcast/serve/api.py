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
import threading
import time
from collections import OrderedDict
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from prometheus_client import Gauge
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

from gridcast.issue import latest_forecast
from gridcast.store import HubStore, open_store

CACHE_SECONDS = 300
HEALTH_CACHE_SECONDS = 60
FALLBACK_CACHE_SECONDS = 60
CACHE_MAX_SIZE = 128


def _pkg_version() -> str:
    try:
        return version("gridcast")
    except PackageNotFoundError:
        return "0.1.0"


class SlotForecast(BaseModel):
    ts_utc: str
    ts_paris: str
    q05: float
    q50: float
    q95: float


class PredictResponse(BaseModel):
    date: str
    region: str
    unit: str
    model_version: str
    is_fallback: bool
    issue_at_utc: str
    data_as_of_utc: str
    issued_at_utc: str
    n_slots: int
    slots: list[SlotForecast]


class HealthResponse(BaseModel):
    status: str
    store: str
    model: str
    warehouse: str


app = FastAPI(title="gridcast", version=_pkg_version(), description=__doc__)
Instrumentator().instrument(app).expose(app, include_in_schema=False)
FORECAST_AGE = Gauge(
    "gridcast_forecast_age_hours", "Hours since the served forecast was issued", ["region"]
)

_cache: OrderedDict[str, tuple[float, object]] = OrderedDict()
_cache_lock = threading.Lock()


def _cached(key: str, load, *, ttl: float = CACHE_SECONDS, cache_none: bool = False):
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            if hit[0] > now:
                _cache.move_to_end(key)
                return hit[1]
            _cache.pop(key, None)

    value = load()
    if value is None and not cache_none:
        return None

    with _cache_lock:
        now_write = time.monotonic()
        expired = [k for k, (exp, _) in _cache.items() if exp <= now_write]
        for k in expired:
            _cache.pop(k, None)
        _cache[key] = (now_write + ttl, value)
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAX_SIZE:
            _cache.popitem(last=False)
    return value


def _store():
    return _cached(
        "store", lambda: open_store(os.environ.get("GRIDCAST_STORE", "local:data/archive"))
    )


def _card():
    from gridcast.hub import load_card

    return _cached(
        "card",
        lambda: load_card(
            os.environ.get("GRIDCAST_MODEL_CARD", "data/model/model.json"), load_weights=False
        ),
    )


def _check_store_health() -> str:
    def _probe() -> str:
        st = _store()
        if isinstance(st, HubStore):
            st.api.dataset_info(st.repo_id)
        else:
            st.list("forecasts/")
        return "ok"

    return _cached("health:store", _probe, ttl=HEALTH_CACHE_SECONDS)


def _check_warehouse_health(dsn: str) -> str:
    def _probe() -> str:
        import psycopg

        with psycopg.connect(dsn, connect_timeout=3) as conn:
            conn.execute("select 1")
        return "ok"

    return _cached(f"health:warehouse:{dsn}", _probe, ttl=HEALTH_CACHE_SECONDS)


@app.get("/health", response_model=HealthResponse)
def health() -> JSONResponse:
    checks: dict[str, str] = {}
    ok = True
    try:
        checks["store"] = _check_store_health()
    except Exception as e:  # noqa: BLE001 - report any backend failure
        checks["store"], ok = f"error: {e.__class__.__name__}", False
    try:
        checks["model"] = _card().version
    except Exception as e:  # noqa: BLE001
        checks["model"], ok = f"error: {e.__class__.__name__}", False
    dsn = os.environ.get("GRIDCAST_PG_DSN")
    if dsn:
        try:
            checks["warehouse"] = _check_warehouse_health(dsn)
        except Exception as e:  # noqa: BLE001
            checks["warehouse"] = f"error: {e.__class__.__name__}"  # reported, not fatal
    else:
        checks["warehouse"] = "not configured"
    return JSONResponse({"status": "ok" if ok else "degraded", **checks}, 200 if ok else 503)


@app.get("/predict", response_model=PredictResponse)
def predict(
    target: Annotated[date, Query(alias="date", description="Paris date D, YYYY-MM-DD")],
    region: Annotated[str, Query(description="FR or an INSEE region code, e.g. 11")] = "FR",
) -> PredictResponse:
    try:
        card = _card()
        store = _store()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"service unavailable: {e.__class__.__name__}") from None

    regions = set(getattr(card, "regions", ["FR"]))
    if region not in regions:
        raise HTTPException(404, f"region {region!r} not served (served: {sorted(regions)})")

    is_fallback = False
    try:
        df = _cached(
            f"fc:prod:{card.version}:{target}",
            lambda: latest_forecast(store, target, version=card.version),
        )
        if df is None:
            df = _cached(
                f"fc:fallback:{target}",
                lambda: latest_forecast(store, target),
                ttl=FALLBACK_CACHE_SECONDS,
            )
            is_fallback = df is not None
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"forecast store unavailable: {e.__class__.__name__}") from None

    if df is not None:
        df = df[df["region_code"] == region]
    if df is None or df.empty:
        raise HTTPException(404, f"no forecast issued for {target} and region {region}")
    first = df.iloc[0]
    issued = pd.Timestamp(first["issued_at_utc"])
    gauge_key = f"gauge:latest_date:{region}"
    with _cache_lock:
        prev_hit = _cache.get(gauge_key)
        prev_date = prev_hit[1] if prev_hit is not None else None
        should_update = prev_date is None or target >= prev_date
        if should_update:
            _cache[gauge_key] = (time.monotonic() + 86400 * 30, target)
    if should_update:
        FORECAST_AGE.labels(region=region).set(
            (pd.Timestamp.now(tz="UTC") - issued).total_seconds() / 3600
        )
    slots = [
        SlotForecast(
            ts_utc=r.ts_utc.isoformat(),
            ts_paris=r.ts_paris.isoformat(),
            q05=round(float(r.q05), 1),
            q50=round(float(r.q50), 1),
            q95=round(float(r.q95), 1),
        )
        for r in df.sort_values("ts_utc").itertuples()
    ]
    return PredictResponse(
        date=str(target),
        region=region,
        unit="MW",
        model_version=first["model_version"],
        is_fallback=is_fallback,
        issue_at_utc=pd.Timestamp(first["issue_at_utc"]).isoformat(),
        data_as_of_utc=pd.Timestamp(first["data_as_of_utc"]).isoformat(),
        issued_at_utc=issued.isoformat(),
        n_slots=len(slots),
        slots=slots,
    )

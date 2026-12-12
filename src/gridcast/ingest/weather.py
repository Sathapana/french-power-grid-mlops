"""Weather covariates: Météo-France hourly observations and Open-Meteo forecasts (ADR-0008).

One station per region (``dbt/seeds/weather_stations.csv``): the main airport or synoptic
station of the region's largest city. The national value is a population-weighted mean,
computed in dbt.

Three sources, three uses:

- **Météo-France observations** (data.gouv.fr, Etalab 2.0): hourly, UTC, one ``.csv.gz`` per
  department and period. Used for training, never at issue time.
- **Open-Meteo Previous Runs** (CC BY 4.0, non-commercial): what the models forecast 1 and 2
  days before each hour, from mid-January 2024. Used for the honest backtest.
- **Open-Meteo forecast snapshots**: the forecast as served at each collector run, stamped
  with the fetch time, so the live track can rebuild what was known at issue time. Same
  revision-log idea as ``tr`` (ADR-0001).
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import shutil
import tempfile
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STATIONS_CSV = Path(
    os.environ.get("GRIDCAST_STATIONS_CSV", REPO_ROOT / "dbt" / "seeds" / "weather_stations.csv")
)

MF_DATASET_API = "https://www.data.gouv.fr/api/1/datasets/6569b4473bedf2e7abad3b72/"
_MF_TITLE = re.compile(r"HOR_departement_(\d[\dAB]?)_periode_(\d{4})-(\d{4})")
_MF_COLUMNS = {"T": "temp_c", "U": "rel_humidity_pct", "FF": "wind_ms"}

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OM_VARIABLES = {
    "temperature_2m": "temp_c",
    "wind_speed_10m": "wind_ms",
    "cloud_cover": "cloud_cover_pct",
}
LEADS = (1, 2)
PREVIOUS_RUNS_START = date(2024, 1, 1)
OBS_COLUMNS = ["station_id", "ts_utc", *_MF_COLUMNS.values()]
FORECAST_COLUMNS = ["station_id", "ts_utc", *OM_VARIABLES.values()]
RECENT_OBS_PATH = "weather/meteofrance_recent/latest.parquet"


def _client(http: httpx.Client | None) -> httpx.Client:
    return http or httpx.Client(
        timeout=120, follow_redirects=True, headers={"User-Agent": "gridcast/0.1"}
    )


def _client_ctx(http: httpx.Client | None):
    return contextlib.nullcontext(http) if http is not None else _client(None)


def _request_with_retry(fn, *, retries: int = 4, base_delay: float = 2.0):
    for attempt in range(retries):
        try:
            return fn()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code == 429 and attempt < retries - 1:
                time.sleep(65)
                continue
            if code >= 500 and attempt < retries - 1:
                time.sleep(base_delay * (2**attempt) + random.uniform(0, 0.5))
                continue
            raise
        except httpx.TransportError:
            if attempt < retries - 1:
                time.sleep(base_delay * (2**attempt) + random.uniform(0, 0.5))
                continue
            raise
    raise RuntimeError("unreachable")


def _empty_obs() -> pd.DataFrame:
    df = pd.DataFrame(columns=OBS_COLUMNS)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    for c in _MF_COLUMNS.values():
        df[c] = df[c].astype("float64")
    return df


def stations(path: Path = STATIONS_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"region_code": str, "station_id": str, "department": str})


# --- Météo-France observations ------------------------------------------------------------
def mf_files(resources: Iterable[dict], departments: Iterable[str], start: date, end: date):
    """(department, url) for every hourly file that overlaps [start, end]."""
    wanted = set(departments)
    out = []
    for r in resources:
        m = _MF_TITLE.fullmatch(r.get("title", ""))
        if not m:
            continue
        dept, first, last = m.group(1), int(m.group(2)), int(m.group(3))
        if dept in wanted and first <= end.year and last >= start.year:
            out.append((dept, r["url"]))
    missing = wanted - {d for d, _ in out}
    if missing:
        raise ValueError(f"no Météo-France hourly file for departments {sorted(missing)}")
    return sorted(out)


def parse_mf(fileobj, station_ids: Iterable[str]) -> pd.DataFrame:
    """Rows of the wanted stations from one gzipped Météo-France hourly CSV (times are UTC)."""
    ids = set(station_ids)
    parts = []
    reader = pd.read_csv(
        fileobj,
        sep=";",
        compression="gzip",
        encoding="latin-1",
        usecols=["NUM_POSTE", "AAAAMMJJHH", *_MF_COLUMNS],
        dtype={"NUM_POSTE": str, "AAAAMMJJHH": str},
        chunksize=500_000,
    )
    for chunk in reader:
        chunk = chunk[chunk["NUM_POSTE"].isin(ids)]
        if not chunk.empty:
            parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=OBS_COLUMNS)
    df = pd.concat(parts, ignore_index=True).rename(
        columns={"NUM_POSTE": "station_id", **_MF_COLUMNS}
    )
    df["ts_utc"] = pd.to_datetime(df.pop("AAAAMMJJHH"), format="%Y%m%d%H", utc=True)
    for c in _MF_COLUMNS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df[OBS_COLUMNS]


def fetch_observations(
    start: date, end: date, http: httpx.Client | None = None, st: pd.DataFrame | None = None
) -> pd.DataFrame:
    st = stations() if st is None else st
    with _client_ctx(http) as client:

        def _get_meta():
            r = client.get(MF_DATASET_API)
            r.raise_for_status()
            return r.json()

        meta = _request_with_retry(_get_meta)
        files = mf_files(meta["resources"], st["department"], start, end)
        parts = []
        with tempfile.TemporaryDirectory() as tmp:
            for dept, url in files:
                path = Path(tmp) / f"H_{dept}.csv.gz"

                def _download(u=url, dest=path):
                    with client.stream("GET", u) as resp, dest.open("wb") as fh:
                        resp.raise_for_status()
                        for block in resp.iter_bytes(1 << 20):
                            fh.write(block)

                _request_with_retry(_download)
                with path.open("rb") as fh:
                    part = parse_mf(fh, st["station_id"])
                    if not part.empty:
                        parts.append(part)
                path.unlink()
    if not parts:
        return _empty_obs()
    df = pd.concat(parts, ignore_index=True)
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    df = df[(df["ts_utc"] >= lo) & (df["ts_utc"] < hi)]
    if df.empty:
        return _empty_obs()
    return df.drop_duplicates(["station_id", "ts_utc"], keep="last").sort_values(
        ["station_id", "ts_utc"], ignore_index=True
    )


# --- Open-Meteo ---------------------------------------------------------------------------
def _locations(payload) -> list[dict]:
    if isinstance(payload, dict) and payload.get("error"):
        raise ValueError(f"Open-Meteo: {payload.get('reason')}")
    return payload if isinstance(payload, list) else [payload]


def parse_previous_runs(payload, station_ids: list[str], leads=LEADS) -> pd.DataFrame:
    """Long frame: one row per (station, hour, lead_days). Locations come back in request order."""
    locs = _locations(payload)
    if len(locs) != len(station_ids):
        raise ValueError(f"expected {len(station_ids)} locations, got {len(locs)}")
    parts = []
    for sid, loc in zip(station_ids, locs, strict=True):
        h = loc["hourly"]
        ts = pd.to_datetime(h["time"], utc=True)
        for lead in leads:
            df = pd.DataFrame({"station_id": sid, "ts_utc": ts, "lead_days": lead})
            for var, col in OM_VARIABLES.items():
                df[col] = pd.to_numeric(pd.Series(h[f"{var}_previous_day{lead}"]), errors="coerce")
            parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=list(OM_VARIABLES.values()), how="all")


def _get_json(client: httpx.Client, url: str, params: dict, retries: int = 4):
    def _do():
        r = client.get(url, params=params)
        r.raise_for_status()
        return r.json()

    return _request_with_retry(_do, retries=retries)


def _coords(st: pd.DataFrame) -> dict:
    return {
        "latitude": ",".join(f"{x:.4f}" for x in st["lat"]),
        "longitude": ",".join(f"{x:.4f}" for x in st["lon"]),
    }


def fetch_previous_runs(
    start: date,
    end: date,
    http: httpx.Client | None = None,
    st: pd.DataFrame | None = None,
    chunk_days: int = 61,
) -> pd.DataFrame:
    st = stations() if st is None else st
    hourly = ",".join(f"{v}_previous_day{lead}" for v in OM_VARIABLES for lead in LEADS)
    parts = []
    lo = max(start, PREVIOUS_RUNS_START)
    with _client_ctx(http) as client:
        while lo <= end:
            hi = min(lo + timedelta(days=chunk_days - 1), end)
            payload = _get_json(
                client,
                PREVIOUS_RUNS_URL,
                {
                    **_coords(st),
                    "hourly": hourly,
                    "start_date": lo.isoformat(),
                    "end_date": hi.isoformat(),
                    "timezone": "UTC",
                    "wind_speed_unit": "ms",
                },
            )
            parts.append(parse_previous_runs(payload, list(st["station_id"])))
            lo = hi + timedelta(days=1)
    if not parts:
        cols = ["station_id", "ts_utc", "lead_days", *OM_VARIABLES.values()]
        empty = pd.DataFrame(columns=cols)
        empty["ts_utc"] = pd.to_datetime(empty["ts_utc"], utc=True)
        return empty
    return pd.concat(parts, ignore_index=True).sort_values(
        ["station_id", "lead_days", "ts_utc"], ignore_index=True
    )


def parse_forecast(payload, station_ids: list[str], fetched_at: datetime) -> pd.DataFrame:
    locs = _locations(payload)
    if len(locs) != len(station_ids):
        raise ValueError(f"expected {len(station_ids)} locations, got {len(locs)}")
    parts = []
    for sid, loc in zip(station_ids, locs, strict=True):
        h = loc["hourly"]
        df = pd.DataFrame({"station_id": sid, "ts_utc": pd.to_datetime(h["time"], utc=True)})
        for var, col in OM_VARIABLES.items():
            df[col] = pd.to_numeric(pd.Series(h[var]), errors="coerce")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["fetched_at_utc"] = pd.Timestamp(fetched_at).tz_convert("UTC")
    return out.dropna(subset=list(OM_VARIABLES.values()), how="all")


def fetch_forecast(
    now: datetime | None = None, http: httpx.Client | None = None, st: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The forecast Open-Meteo serves right now, today through the next 2 days."""
    st = stations() if st is None else st
    now = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    with _client_ctx(http) as client:
        payload = _get_json(
            client,
            FORECAST_URL,
            {
                **_coords(st),
                "hourly": ",".join(OM_VARIABLES),
                "forecast_days": 3,
                "timezone": "UTC",
                "wind_speed_unit": "ms",
            },
        )
    return parse_forecast(payload, list(st["station_id"]), now)


def snapshot_forecast(store, now: datetime | None = None, http=None) -> dict:
    """Append the current forecast to ``weather/openmeteo_live/date=D/<stamp>.parquet``."""
    from gridcast.store import to_parquet_bytes

    now = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    df = fetch_forecast(now, http)
    path = f"weather/openmeteo_live/date={now:%Y-%m-%d}/{now:%Y%m%dT%H%M%SZ}.parquet"
    store.commit({path: to_parquet_bytes(df)}, f"weather snapshot {now.isoformat()}")
    return {
        "path": path,
        "rows": len(df),
        "stations": int(df["station_id"].nunique()),
        "min_ts_utc": str(df["ts_utc"].min()),
        "max_ts_utc": str(df["ts_utc"].max()),
    }


def write_raw(df: pd.DataFrame, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    shutil.move(tmp, dest)
    return dest


def cache_recent_observations(
    store,
    days: int = 30,
    now: datetime | None = None,
    http: httpx.Client | None = None,
    st: pd.DataFrame | None = None,
) -> dict:
    """Cache trailing ``days`` of Météo-France observations (12 stations) in ``store``."""
    from gridcast.store import to_parquet_bytes

    now_utc = (now or datetime.now(UTC)).astimezone(UTC)
    end = now_utc.date()
    start = end - timedelta(days=days)
    df = fetch_observations(start, end, http=http, st=st)
    store.commit({RECENT_OBS_PATH: to_parquet_bytes(df)}, f"cache meteofrance obs {start}..{end}")
    return {
        "path": RECENT_OBS_PATH,
        "rows": len(df),
        "stations": int(df["station_id"].nunique()) if not df.empty else 0,
        "min_ts_utc": str(df["ts_utc"].min()) if not df.empty else None,
        "max_ts_utc": str(df["ts_utc"].max()) if not df.empty else None,
    }


def load_cached_observations(
    store,
    start: date,
    end: date,
    t0: pd.Timestamp,
    http: httpx.Client | None = None,
    st: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Read recent Météo-France observations from ``store`` when fresh; else download."""
    from gridcast.store import read_parquet

    cached = read_parquet(store, RECENT_OBS_PATH)
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    if cached is not None and not cached.empty:
        cached["ts_utc"] = pd.to_datetime(cached["ts_utc"], utc=True)
        min_ts, max_ts = cached["ts_utc"].min(), cached["ts_utc"].max()
        if min_ts <= lo + pd.Timedelta(days=1) and max_ts >= t0 - pd.Timedelta(hours=6):
            return cached[(cached["ts_utc"] >= lo) & (cached["ts_utc"] < hi)].reset_index(drop=True)
    return fetch_observations(start, end, http=http, st=st)

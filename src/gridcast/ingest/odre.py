"""ODRE (Opendatasoft Explore API v2.1) client for RTE eCO2mix datasets.

All data pulls use ``/exports/parquet``: one call per request against the per-dataset
quota (50,000/month), with no 100-row ``/records`` page cap and no 10,000-row offset cap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

BASE_URL = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"


@dataclass(frozen=True)
class Dataset:
    key: str
    dataset_id: str
    scope: str  # "national" | "regional"
    vintage: str  # "tr" (provisional real-time) | "cons_def" (consolidated / definitive)


DATASETS: dict[str, Dataset] = {
    d.key: d
    for d in (
        Dataset("national_tr", "eco2mix-national-tr", "national", "tr"),
        Dataset("regional_tr", "eco2mix-regional-tr", "regional", "tr"),
        Dataset("national_cons_def", "eco2mix-national-cons-def", "national", "cons_def"),
        Dataset("regional_cons_def", "eco2mix-regional-cons-def", "regional", "cons_def"),
    )
}


class OdreError(RuntimeError):
    pass


class OdreClientError(OdreError):
    """Non-retryable 4xx HTTP response from ODRE (except 429)."""


class QuotaExceeded(OdreError):
    pass


@dataclass(frozen=True)
class QuotaInfo:
    dataset_remaining: int | None
    dataset_limit: int | None

    @classmethod
    def from_headers(cls, headers: httpx.Headers) -> QuotaInfo:
        def _int(name: str) -> int | None:
            v = headers.get(name)
            return int(v) if v is not None and v.isdigit() else None

        return cls(_int("X-RateLimit-dataset-Remaining"), _int("X-RateLimit-dataset-Limit"))


def since_filter(start_utc: datetime) -> str:
    """ODSQL ``where`` clause selecting rows at or after ``start_utc`` (tz-aware)."""
    if start_utc.tzinfo is None:
        raise ValueError("start_utc must be timezone-aware")
    utc = start_utc.astimezone(UTC)
    return f"date_heure >= date'{utc.strftime('%Y-%m-%dT%H:%M:%SZ')}'"


class OdreClient:
    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: float = 300.0,
        retries: int = 3,
        backoff_s: float = 5.0,
        http: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self.backoff_s = backoff_s
        self._owns_http = http is None
        self._http = http or httpx.Client(
            timeout=timeout, follow_redirects=True, headers={"User-Agent": "gridcast/0.1"}
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> OdreClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _export_url(self, dataset_id: str) -> str:
        return f"{self.base_url}/{dataset_id}/exports/parquet"

    def _request(self, dataset_id: str, where: str | None, dest: Path | None):
        params = {"where": where} if where else {}
        last_exc: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                with self._http.stream("GET", self._export_url(dataset_id), params=params) as r:
                    if r.status_code == 429:
                        raise QuotaExceeded(f"{dataset_id}: HTTP 429 (ODRE quota exhausted)")
                    if r.status_code >= 500:
                        raise OdreError(f"{dataset_id}: HTTP {r.status_code}")
                    if r.status_code != 200:
                        body = r.read()[:500]
                        raise OdreClientError(f"{dataset_id}: HTTP {r.status_code}: {body!r}")
                    quota = QuotaInfo.from_headers(r.headers)
                    if dest is None:
                        return r.read(), quota
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with tmp.open("wb") as fh:
                        for chunk in r.iter_bytes(1 << 20):
                            fh.write(chunk)
                    tmp.replace(dest)
                    return dest, quota
            except (QuotaExceeded, OdreClientError):
                raise
            except (httpx.TransportError, OdreError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(self.backoff_s * attempt)
        raise OdreError(f"{dataset_id}: failed after {self.retries} attempts") from last_exc

    def export_parquet(self, dataset_id: str, where: str | None = None) -> tuple[bytes, QuotaInfo]:
        """Download a (filtered) Parquet export into memory. Costs one dataset-quota call."""
        return self._request(dataset_id, where, None)

    def export_parquet_to_file(
        self, dataset_id: str, dest: Path, where: str | None = None
    ) -> tuple[Path, QuotaInfo]:
        """Stream a (filtered) Parquet export to ``dest`` atomically. One dataset-quota call."""
        return self._request(dataset_id, where, dest)

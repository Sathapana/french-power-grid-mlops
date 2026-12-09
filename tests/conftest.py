from __future__ import annotations

import io

import pandas as pd
import pytest

from gridcast.ingest.odre import QuotaInfo


def raw_national(ts_utc: pd.DatetimeIndex, consommation=None, **extra) -> pd.DataFrame:
    """Mimic an eco2mix-national-tr export, warts included (text-typed numerics, column_NN)."""
    n = len(ts_utc)
    paris = ts_utc.tz_convert("Europe/Paris")
    df = pd.DataFrame(
        {
            "perimetre": "France",
            "nature": "Données temps réel",
            "date": paris.strftime("%Y-%m-%d"),
            "heure": paris.strftime("%H:%M"),
            "date_heure": ts_utc,
            "consommation": consommation if consommation is not None else [60000.0] * n,
            "prevision_j1": [61000] * n,
            "hydraulique_fil_eau_eclusee": ["4200"] * n,  # text-typed upstream
            "column_68": [None] * n,
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df


def raw_regional(ts_utc: pd.DatetimeIndex, codes=("11", "24")) -> pd.DataFrame:
    frames = []
    for c in codes:
        frames.append(
            pd.DataFrame(
                {
                    "code_insee_region": c,
                    "libelle_region": f"Region {c}",
                    "nature": "Données temps réel",
                    "date_heure": ts_utc,
                    "consommation": 5000.0,
                    "pompage": "12",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def to_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


class FakeOdre:
    """Stands in for OdreClient: serves a fixed raw frame per dataset id, records calls."""

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames
        self.calls: list[tuple[str, str | None]] = []

    def export_parquet(self, dataset_id: str, where: str | None = None):
        self.calls.append((dataset_id, where))
        return to_bytes(self.frames[dataset_id]), QuotaInfo(49_000, 50_000)


@pytest.fixture
def quarter_hours():
    def _make(start: str, periods: int) -> pd.DatetimeIndex:
        return pd.date_range(start, periods=periods, freq="15min", tz="UTC")

    return _make

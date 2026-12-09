"""Write tests/fixtures/api: a model card and one issued forecast for 2026-12-10.

Used by tests/test_api.py and by the CI Docker smoke test, which mounts the folder into
the API container. Synthetic load with a persistence card, so it needs no network, no
warehouse and no statsforecast. Rerun after changing the forecast file schema.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "api"
TARGET = "2026-12-10"
NOW = pd.Timestamp("2026-12-09 11:40", tz="UTC")


def synthetic_revisions(end: pd.Timestamp, days: int = 30) -> pd.DataFrame:
    idx = pd.date_range((end - pd.Timedelta(days=days)).floor("30min"), end, freq="15min")
    local = idx.tz_convert("Europe/Paris")
    hour = local.hour + local.minute / 60
    load = 60000 + 9000 * np.sin((hour - 8) / 24 * 2 * np.pi) - 5000 * (local.day_of_week >= 5)
    return pd.DataFrame(
        {
            "region_code": "FR",
            "ts_utc": idx,
            "nature": "Données temps réel",
            "consommation": load.round(),
            "ingested_at_utc": idx + pd.Timedelta(minutes=20),
            "row_hash": "x",
        }
    )


def card():
    from gridcast.hub import ModelCard

    return ModelCard(
        model="persistence_168h",
        params={},
        version="persistence_168h-fixture",
        band_lo=-0.05,
        band_hi=0.05,
        band_n=1344,
        band_window="fixture",
        backtest={"id": "fixture"},
        created_at_utc="2026-12-09T00:00:00+00:00",
    )


def build(out: Path = OUT) -> dict:
    from gridcast.issue import issue
    from gridcast.store import LocalStore, to_parquet_bytes

    store = LocalStore(out / "archive")
    store.commit(
        {
            "revisions/national_tr/date=fixture/r.parquet": to_parquet_bytes(
                synthetic_revisions(NOW)
            )
        },
        "fixture",
    )
    c = card()
    (out / "model.json").write_text(c.to_json())
    result = issue(store, c, pd.Timestamp(TARGET).date(), now=NOW)
    # The API only needs the forecast; drop the revision log to keep the fixture small.
    for p in (out / "archive" / "revisions").rglob("*"):
        if p.is_file():
            p.unlink()
    return result


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    print(build())

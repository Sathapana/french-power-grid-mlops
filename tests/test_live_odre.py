"""Contract test against the real ODRE API. Run with: pytest -m live (costs 2 quota calls)."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from gridcast.ingest.normalize import normalize
from gridcast.ingest.odre import DATASETS, OdreClient, since_filter

pytestmark = pytest.mark.live


@pytest.mark.parametrize("key", ["national_tr", "regional_tr"])
def test_tr_export_contract(key):
    ds = DATASETS[key]
    where = since_filter(datetime.now(UTC) - timedelta(hours=6))
    raw, quota = OdreClient().export_parquet(ds.dataset_id, where=where)
    df = normalize(pd.read_parquet(io.BytesIO(raw)), ds.scope)
    assert len(df) > 0
    assert "consommation" in df.columns
    assert quota.dataset_limit == 50_000
    if ds.scope == "regional":
        assert df["region_code"].nunique() == 12
    else:
        # the national tr window already carries RTE's day-ahead forecast for future slots
        assert df.loc[df["consommation"].isna(), "prevision_j1"].notna().any()

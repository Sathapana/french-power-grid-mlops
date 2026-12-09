"""Full-history backfill of consolidated/definitive eCO2mix via one bulk export per dataset."""

from __future__ import annotations

from pathlib import Path

from gridcast.ingest.odre import DATASETS, OdreClient, QuotaInfo


def backfill(client: OdreClient, dataset_key: str, out_dir: Path) -> tuple[Path, QuotaInfo]:
    ds = DATASETS[dataset_key]
    if ds.vintage != "cons_def":
        raise ValueError(
            f"backfill is for cons_def datasets; {dataset_key} is provisional and must be "
            "collected through the revision log"
        )
    return client.export_parquet_to_file(ds.dataset_id, out_dir / f"{dataset_key}.parquet")

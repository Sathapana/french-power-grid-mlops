"""Job entry points shared by the CLI, GitHub Actions and Prefect flows (ADR-0003).

Each function does one unit of pipeline work and returns plain data. Orchestrators only
schedule, retry and log these jobs; none of them contain pipeline logic of their own.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pandas as pd

from gridcast.ingest.odre import DATASETS, OdreClient

REPO_ROOT = Path(__file__).resolve().parents[2]
# Editable installs find the project next to src/; containers can point elsewhere.
DBT_DIR = Path(os.environ.get("GRIDCAST_DBT_DIR", REPO_ROOT / "dbt"))
CONS_DEF_KEYS = ("national_cons_def", "regional_cons_def")
TR_KEYS = ("national_tr", "regional_tr")


def collect(store_uri: str, datasets: tuple[str, ...] = TR_KEYS, lookback_hours: int = 168):
    from gridcast.ingest.collect import collect as run_collect
    from gridcast.store import open_store

    results = run_collect(
        OdreClient(), open_store(store_uri), tuple(datasets), timedelta(hours=lookback_hours)
    )
    return [asdict(r) for r in results]


def backfill(datasets: tuple[str, ...] = CONS_DEF_KEYS, out_dir: Path = Path("data/raw")):
    from gridcast.ingest.backfill import backfill as run_backfill

    client = OdreClient()
    out = []
    for key in datasets:
        path, quota = run_backfill(client, key, out_dir)
        out.append(
            {
                "dataset": key,
                "path": str(path),
                "mb": round(path.stat().st_size / 1e6, 1),
                "quota_remaining": quota.dataset_remaining,
            }
        )
    return out


def load_cons_def(datasets: tuple[str, ...] = CONS_DEF_KEYS, raw_dir: Path = Path("data/raw")):
    from gridcast import pg
    from gridcast.ingest.normalize import normalize

    out = {}
    for key in datasets:
        df = normalize(pd.read_parquet(raw_dir / f"{key}.parquet"), DATASETS[key].scope)
        out[f"raw.odre_{key}"] = pg.load_full_refresh(pg.dsn_from_env(), f"odre_{key}", df)
    return out


def load_revisions(store_uri: str, datasets: tuple[str, ...] = TR_KEYS):
    from gridcast import pg
    from gridcast.store import open_store, read_parquet

    st = open_store(store_uri)
    out = {}
    for key in datasets:
        paths = st.list(f"revisions/{key}/")
        frames = [read_parquet(st, p) for p in paths]
        frames = [f for f in frames if f is not None and not f.empty]
        table = f"odre_{key}_revisions"
        out[f"raw.{table}"] = (
            pg.load_append_idempotent(
                pg.dsn_from_env(), table, pd.concat(frames, ignore_index=True)
            )
            if frames
            else 0
        )
    return out


def fetch_holidays(dest: Path = DBT_DIR / "seeds" / "french_public_holidays.csv") -> int:
    from gridcast.ingest.holidays import fetch_holidays as _fetch
    from gridcast.ingest.holidays import write_seed

    return write_seed(_fetch(), dest)


def dbt(*args: str) -> bool:
    """Run a dbt command in-process against the repo's dbt project. Returns success."""
    from dbt.cli.main import dbtRunner

    result = dbtRunner().invoke(
        [*args, "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR)]
    )
    if result.exception is not None:
        raise result.exception
    return bool(result.success)

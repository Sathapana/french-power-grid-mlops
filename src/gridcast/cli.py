"""gridcast CLI: the single entry point that GitHub Actions and Prefect flows both call."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from gridcast.ingest.odre import DATASETS, OdreClient

app = typer.Typer(no_args_is_help=True, add_completion=False)

StoreOpt = Annotated[
    str,
    typer.Option(
        "--store",
        envvar="GRIDCAST_STORE",
        help="Archive URI: local:<dir> or hf:<owner>/<repo> (HF_TOKEN from env).",
    ),
]


@app.command()
def collect(
    store: StoreOpt = "local:data/archive",
    dataset: Annotated[list[str] | None, typer.Option(help="tr dataset key(s)")] = None,
    lookback_hours: Annotated[int, typer.Option(min=1, max=24 * 31)] = 168,
) -> None:
    """Snapshot provisional tr data into the revision log (1 ODRE call per dataset)."""
    from gridcast.ingest.collect import DEFAULT_DATASETS
    from gridcast.ingest.collect import collect as run_collect
    from gridcast.store import open_store

    results = run_collect(
        OdreClient(),
        open_store(store),
        tuple(dataset or DEFAULT_DATASETS),
        timedelta(hours=lookback_hours),
    )
    typer.echo(json.dumps([asdict(r) for r in results], indent=2))


@app.command()
def backfill(
    dataset: Annotated[list[str] | None, typer.Option(help="cons_def dataset key(s)")] = None,
    out_dir: Path = Path("data/raw"),
) -> None:
    """Download full cons-def history via /exports/parquet (1 ODRE call per dataset)."""
    from gridcast.ingest.backfill import backfill as run_backfill

    client = OdreClient()
    for key in dataset or ["national_cons_def", "regional_cons_def"]:
        path, quota = run_backfill(client, key, out_dir)
        size_mb = path.stat().st_size / 1e6
        typer.echo(f"{key}: {path} ({size_mb:.1f} MB), quota left {quota.dataset_remaining}")


@app.command("load-cons-def")
def load_cons_def(
    dataset: Annotated[list[str] | None, typer.Option()] = None,
    raw_dir: Path = Path("data/raw"),
) -> None:
    """Full-refresh raw.odre_<dataset> in Postgres from the backfill Parquet."""
    from gridcast import pg
    from gridcast.ingest.normalize import normalize

    for key in dataset or ["national_cons_def", "regional_cons_def"]:
        df = normalize(pd.read_parquet(raw_dir / f"{key}.parquet"), DATASETS[key].scope)
        n = pg.load_full_refresh(pg.dsn_from_env(), f"odre_{key}", df)
        typer.echo(f"raw.odre_{key}: {n:,} rows")


@app.command("load-revisions")
def load_revisions(
    store: StoreOpt = "local:data/archive",
    dataset: Annotated[list[str] | None, typer.Option()] = None,
) -> None:
    """Append the archive's revision log into raw.odre_<dataset>_revisions (idempotent)."""
    from gridcast import pg
    from gridcast.store import open_store, read_parquet

    st = open_store(store)
    for key in dataset or ["national_tr", "regional_tr"]:
        paths = st.list(f"revisions/{key}/")
        frames = [read_parquet(st, p) for p in paths]
        frames = [f for f in frames if f is not None and not f.empty]
        if not frames:
            typer.echo(f"{key}: no revision files")
            continue
        df = pd.concat(frames, ignore_index=True)
        n = pg.load_append_idempotent(pg.dsn_from_env(), f"odre_{key}_revisions", df)
        typer.echo(f"raw.odre_{key}_revisions: +{n:,} rows (from {len(paths)} files)")


if __name__ == "__main__":
    app()

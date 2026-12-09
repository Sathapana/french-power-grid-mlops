"""gridcast CLI: the single entry point that GitHub Actions and Prefect flows both call."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from gridcast import jobs

app = typer.Typer(no_args_is_help=True, add_completion=False)

StoreOpt = Annotated[
    str,
    typer.Option(
        "--store",
        envvar="GRIDCAST_STORE",
        help="Archive URI: local:<dir> or hf:<owner>/<repo> (HF_TOKEN from env).",
    ),
]
DatasetOpt = Annotated[list[str] | None, typer.Option("--dataset", help="Dataset key(s).")]


def _echo(obj) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


@app.command()
def collect(
    store: StoreOpt = "local:data/archive",
    dataset: DatasetOpt = None,
    lookback_hours: Annotated[int, typer.Option(min=1, max=24 * 120)] = 168,
) -> None:
    """Snapshot provisional tr data into the revision log (1 ODRE call per dataset)."""
    _echo(jobs.collect(store, tuple(dataset or jobs.TR_KEYS), lookback_hours))


@app.command()
def backfill(dataset: DatasetOpt = None, out_dir: Path = Path("data/raw")) -> None:
    """Download full cons-def history via /exports/parquet (1 ODRE call per dataset)."""
    _echo(jobs.backfill(tuple(dataset or jobs.CONS_DEF_KEYS), out_dir))


@app.command("load-cons-def")
def load_cons_def(dataset: DatasetOpt = None, raw_dir: Path = Path("data/raw")) -> None:
    """Full-refresh raw.odre_<dataset> in Postgres from the backfill Parquet."""
    _echo(jobs.load_cons_def(tuple(dataset or jobs.CONS_DEF_KEYS), raw_dir))


@app.command("load-revisions")
def load_revisions(store: StoreOpt = "local:data/archive", dataset: DatasetOpt = None) -> None:
    """Append the archive's revision log into raw.odre_<dataset>_revisions (idempotent)."""
    _echo(jobs.load_revisions(store, tuple(dataset or jobs.TR_KEYS)))


@app.command("fetch-holidays")
def fetch_holidays() -> None:
    """Refresh the public-holiday dbt seed from calendrier.api.gouv.fr (1 keyless call)."""
    typer.echo(f"{jobs.fetch_holidays()} holidays written to the dbt seed")


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def dbt(ctx: typer.Context) -> None:
    """Run dbt against the repo project, e.g. `gridcast dbt build --select marts`."""
    raise typer.Exit(0 if jobs.dbt(*ctx.args) else 1)


if __name__ == "__main__":
    app()

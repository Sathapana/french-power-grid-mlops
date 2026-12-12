"""gridcast CLI: the single entry point that GitHub Actions and Prefect flows both call."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import typer

from gridcast import jobs

app = typer.Typer(no_args_is_help=True, add_completion=False)

# Windows consoles default to a legacy code page (cp874 here); MLflow prints emoji and
# eCO2mix names carry accents. Never let console encoding fail a pipeline run.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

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


def _date(value: str | None) -> date | None:
    return None if value is None else date.fromisoformat(value)


@app.command()
def backtest(
    start: Annotated[str, typer.Option(help="First target date, YYYY-MM-DD.")] = "2024-01-01",
    end: Annotated[str, typer.Option(help="Last target date, YYYY-MM-DD.")] = "2026-08-31",
    model: Annotated[list[str] | None, typer.Option("--model")] = None,
    workers: Annotated[int | None, typer.Option(min=1)] = None,
    mlflow_uri: Annotated[
        str | None, typer.Option(envvar="MLFLOW_TRACKING_URI", help="Skip MLflow if unset.")
    ] = None,
) -> None:
    """Rolling-origin backtest (issue at D-1 12:00 Paris), national, historical track."""
    _echo(jobs.backtest(_date(start), _date(end), model, workers, mlflow_uri))


@app.command("log-backtest")
def log_backtest(
    backtest_dir: Annotated[Path | None, typer.Option(help="Default: latest backtest.")] = None,
    mlflow_uri: Annotated[
        str, typer.Option(envvar="MLFLOW_TRACKING_URI")
    ] = "http://localhost:5000",
) -> None:
    """Log a saved backtest to MLflow (one run per model)."""
    _echo(jobs.log_backtest(backtest_dir or jobs.latest_backtest(), mlflow_uri))


@app.command("export-model")
def export_model(
    repo: Annotated[
        str | None, typer.Option(envvar="GRIDCAST_MODEL_REPO", help="HF model repo id.")
    ] = None,
    backtest_dir: Annotated[Path | None, typer.Option(help="Default: latest backtest.")] = None,
    model: Annotated[str | None, typer.Option(help="Default: the backtest champion.")] = None,
    local_path: Annotated[Path | None, typer.Option(help="Also write model.json here.")] = None,
) -> None:
    """Build the champion's model card; push it to the HF model repo as `production`."""
    if not repo and not local_path:
        raise typer.BadParameter("give --repo (or GRIDCAST_MODEL_REPO) and/or --local-path")
    _echo(jobs.export_model(repo, backtest_dir, model, local_path))


@app.command()
def promote(
    card: Annotated[Path, typer.Option(help="Committed model card.")] = Path(
        "models/production/model.json"
    ),
    repo: Annotated[str, typer.Option(envvar="GRIDCAST_MODEL_REPO", help="HF model repo id.")] = "",
    keep_previous_as: Annotated[
        str | None, typer.Option(help="Tag the current production card with this name first.")
    ] = None,
    tag: Annotated[
        str | None, typer.Option(help="Tag to move (default production; challenger = shadow).")
    ] = None,
) -> None:
    """Push a model card to the HF model repo and move its `production` tag.

    A LightGBM card needs its boosters next to it (``lgbm/`` beside model.json).
    """
    if not repo:
        raise typer.BadParameter("give --repo or set GRIDCAST_MODEL_REPO")
    _echo(jobs.promote(card, repo, keep_previous_as, tag))


@app.command()
def site(
    store: StoreOpt = "local:data/archive",
    model: Annotated[
        str | None,
        typer.Option(envvar="GRIDCAST_MODEL_CARD", help="Card for the production version."),
    ] = None,
    out: Annotated[Path, typer.Option(help="Where to write the page.")] = Path("site/index.html"),
    space: Annotated[
        str | None, typer.Option(envvar="GRIDCAST_SPACE", help="Static Space to push it to.")
    ] = None,
    now: Annotated[str | None, typer.Option(help="Build as of this UTC time (ISO).")] = None,
) -> None:
    """Build the static dashboard page; push it to the Space if one is given (ADR-0012)."""
    _echo(jobs.site(store, model, str(out), space, now=now))


@app.command()
def publish_backtest(
    store: StoreOpt = "local:data/archive",
    backtest_dir: Annotated[
        Path | None, typer.Option(help="Backtest run; default: the latest LightGBM one.")
    ] = None,
) -> None:
    """Publish a backtest's points and summary to the archive for the dashboard."""
    _echo(jobs.publish_backtest(store, backtest_dir))


@app.command()
def seed_supply_history(
    store: StoreOpt = "local:data/archive",
    days: Annotated[int | None, typer.Option(help="Days of history (default 400).")] = None,
) -> None:
    """Seed the live supply detector's consolidated history (needs Postgres; ADR-0014)."""
    _echo(jobs.seed_supply_history(store, days))


@app.command()
def publish_supply_replay(
    store: StoreOpt = "local:data/archive",
    first: Annotated[str, typer.Option(help="First Paris day scored.")] = "2022-01-01",
    last: Annotated[str | None, typer.Option(help="Last Paris day (default: latest).")] = None,
) -> None:
    """Replay the nuclear supply detector over history for the dashboard (needs Postgres)."""
    _echo(jobs.publish_supply_replay(store, first, last))


@app.command()
def reconcile(
    store: StoreOpt = "local:data/archive",
    month: Annotated[
        list[str] | None, typer.Option(help="YYYY-MM; default: every month newly consolidated.")
    ] = None,
) -> None:
    """tr vs RTE's consolidated data: revisions, scores, alerts (ADR-0016)."""
    _echo(jobs.reconcile(store, month))


@app.command()
def drift(
    store: StoreOpt = "local:data/archive",
    model: Annotated[
        str,
        typer.Option(
            envvar="GRIDCAST_MODEL_CARD", help="Production card (model.json or hf:<repo>)."
        ),
    ] = "data/model/lgbm/model.json",
    now: Annotated[str | None, typer.Option(help="Check as of this UTC time (ISO).")] = None,
    open_issue: Annotated[
        bool, typer.Option(help="Open a GitHub issue if retraining is recommended.")
    ] = False,
) -> None:
    """Weekly drift check by weather regime; writes reports/drift/ to the store (ADR-0015)."""
    _echo(jobs.drift(store, model, now, open_issue))


@app.command()
def gate(
    store: StoreOpt = "local:data/archive",
    candidate: Annotated[Path, typer.Option(help="Card to promote.")] = Path(
        "models/production/model.json"
    ),
    production: Annotated[
        str, typer.Option(help="Current production card (hf:<repo> or a model.json).")
    ] = "",
    min_days: Annotated[int | None, typer.Option(help="Shadow days needed.")] = None,
) -> None:
    """Promotion gate (ADR-0015): exit 1 unless the candidate beats production live."""
    if not production:
        raise typer.BadParameter("give --production (e.g. hf:<repo>)")
    out = jobs.gate(store, candidate, production, min_days)
    _echo(out)
    if not out["passed"]:
        raise typer.Exit(1)


@app.command("train-gbm")
def train_gbm(
    backtest_dir: Annotated[
        Path | None, typer.Option(help="gbm backtest to calibrate from (default: latest).")
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="Writes model.json and lgbm/ here.")] = Path(
        "data/model/lgbm"
    ),
    train_end: Annotated[str | None, typer.Option(help="Last training date.")] = None,
) -> None:
    """Fit the production LightGBM on the whole mart; freeze its calibration (ADR-0010)."""
    _echo(jobs.train_gbm(backtest_dir, out_dir, train_end))


@app.command()
def issue(
    store: StoreOpt = "local:data/archive",
    model: Annotated[
        str,
        typer.Option(
            envvar="GRIDCAST_MODEL_CARD", help="model.json path or hf:<owner>/<repo>[@rev]."
        ),
    ] = "data/model/model.json",
    target_date: Annotated[str | None, typer.Option(help="Default: tomorrow (Paris).")] = None,
    force: Annotated[bool, typer.Option(help="Reissue even if this version already did.")] = False,
) -> None:
    """Issue the day-ahead forecast for D from tr data as known at D-1 12:00 Paris."""
    from gridcast.issue import TooEarly

    try:
        result = jobs.issue(store, model, _date(target_date), force)
    except TooEarly as e:  # GitHub's schedule often fires hours early: a skip, not a failure
        typer.echo(f"issue skipped: {e}", err=True)
        raise typer.Exit(0) from None
    except ValueError as e:  # refusals (stale or missing inputs): one clear line
        typer.echo(f"issue refused: {e}", err=True)
        raise typer.Exit(1) from None
    _echo(result)


@app.command("golden-gbm")
def golden_gbm(
    build: Annotated[bool, typer.Option(help="Re-cut fixtures (backtest + warehouse).")] = False,
    key: Annotated[list[str] | None, typer.Option(help="Only these events.")] = None,
) -> None:
    """Golden-event replays of the served LightGBM pipeline, 13 series (ADR-0011)."""
    _echo(jobs.golden_gbm(build, key))


@app.command()
def alert(
    store: StoreOpt = "local:data/archive",
    model: Annotated[
        str | None,
        typer.Option(
            envvar="GRIDCAST_MODEL_CARD",
            help="Production card (model.json or hf:<repo>[@rev]); its forecasts are judged.",
        ),
    ] = None,
    now: Annotated[str | None, typer.Option(help="Replay at this UTC time (ISO).")] = None,
) -> None:
    """Judge today's and yesterday's forecasts against the actuals; record new alerts."""
    _echo(jobs.alert(store, model, now))


@app.command("golden-supply")
def golden_supply(
    build: Annotated[bool, typer.Option(help="Re-cut fixtures from the warehouse.")] = False,
) -> None:
    """Golden replays of the nuclear supply detector (ADR-0014)."""
    _echo(jobs.golden_supply(build))


@app.command("open-issues")
def open_issues(
    store: StoreOpt = "local:data/archive",
    space: Annotated[
        str | None, typer.Option(envvar="GRIDCAST_SPACE", help="Dashboard Space to link.")
    ] = None,
) -> None:
    """Open one GitHub Issue per new alert incident (needs GITHUB_TOKEN, GITHUB_REPOSITORY)."""
    _echo(jobs.open_issues(store, space))


@app.command("sync-labels")
def sync_labels(store: StoreOpt = "local:data/archive") -> None:
    """Copy alert issues' verdict labels to labels/incidents.parquet."""
    _echo(jobs.sync_labels(store))


@app.command("alert-report")
def alert_report(
    store: StoreOpt = "local:data/archive",
    by: Annotated[str, typer.Option(help="Period: M (month) or W (week).")] = "M",
) -> None:
    """Alert precision and false alarms per 30 days, from the labels."""
    _echo(jobs.alert_report(store, by))


@app.command()
def golden(
    build: Annotated[bool, typer.Option(help="Re-cut fixtures from the warehouse.")] = False,
    event: Annotated[list[str] | None, typer.Option("--event")] = None,
) -> None:
    """Replay the golden events through the forecaster and the alert rule."""
    results = jobs.golden(build, event)
    _echo(results)
    raise typer.Exit(0 if all(r["passed"] for r in results) else 1)


@app.command("fetch-weather")
def fetch_weather(
    start: Annotated[str, typer.Option(help="First day (UTC).")] = "2020-01-01",
    end: Annotated[str | None, typer.Option(help="Last day (UTC); default today.")] = None,
    source: Annotated[
        list[str] | None, typer.Option(help="obs and/or previous_runs (default both).")
    ] = None,
    out_dir: Path = jobs.WEATHER_RAW,
) -> None:
    """Download Météo-France hourly obs and Open-Meteo 1-/2-day-lead forecasts to Parquet."""
    _echo(
        jobs.fetch_weather(
            _date(start),
            _date(end) or datetime.now(UTC).date(),
            out_dir,
            tuple(source or ("obs", "previous_runs")),
        )
    )


@app.command("load-weather")
def load_weather(
    raw_dir: Path = jobs.WEATHER_RAW,
    store: Annotated[
        str | None, typer.Option(help="Also load live forecast snapshots from this archive.")
    ] = None,
) -> None:
    """Upsert weather Parquet (and optional archive snapshots) into Postgres raw.*."""
    _echo(jobs.load_weather(raw_dir, store))


@app.command("weather-snapshot")
def weather_snapshot(store: StoreOpt = "local:data/archive") -> None:
    """Archive the Open-Meteo forecast as served now (live track, ADR-0008)."""
    _echo(jobs.weather_snapshot(store))


@app.command("backtest-gbm")
def backtest_gbm(
    start: Annotated[str, typer.Option(help="First scored Paris date.")] = "2024-02-01",
    end: Annotated[str, typer.Option(help="Last scored Paris date.")] = "2026-11-30",
    refit_months: Annotated[int, typer.Option(min=1, max=12)] = 3,
    num_boost_round: Annotated[int, typer.Option(min=10)] = 400,
    mlflow_uri: Annotated[str | None, typer.Option(envvar="MLFLOW_TRACKING_URI")] = None,
    mstl_dir: Annotated[
        Path | None, typer.Option(help="MSTL backtest to compare with (default: latest).")
    ] = None,
    reuse_points: Annotated[
        Path | None,
        typer.Option(help="Re-run only the post-processing on this gbm backtest's points."),
    ] = None,
) -> None:
    """LightGBM quantile backtest with honest weather, all regions + France (ADR-0009/0010)."""
    _echo(
        jobs.backtest_gbm(
            _date(start),
            _date(end),
            refit_months,
            num_boost_round,
            mlflow_uri,
            mstl_dir,
            reuse_points,
        )
    )


@app.command("compact-archive")
def compact_archive(
    store: StoreOpt = "local:data/archive",
    older_than_days: Annotated[int, typer.Option(min=1)] = 30,
    dry_run: Annotated[bool, typer.Option(help="Report partitions without modifying.")] = False,
) -> None:
    """Compact hourly archive fragments older than ``older_than_days`` to one file per day."""
    _echo(jobs.compact_archive(store, older_than_days, dry_run))


@app.command("cache-weather-obs")
def cache_weather_obs(
    store: StoreOpt = "local:data/archive",
    days: Annotated[int, typer.Option(min=7, max=90)] = 30,
) -> None:
    """Cache trailing Météo-France observations (12 stations) in the archive store."""
    _echo(jobs.cache_weather_obs(store, days))


@app.command("verify-card")
def verify_card(
    card: Annotated[str, typer.Option(help="model.json path or hf:<repo>[@rev].")] = (
        "models/production/model.json"
    ),
    max_mae_ratio: Annotated[float, typer.Option(help="Max allowed MAE / RTE ratio.")] = 1.0,
) -> None:
    """Validate a candidate model card (weights, backtest gates, and GBM smoke replays)."""
    res = jobs.verify_card(card, max_mae_ratio_vs_rte=max_mae_ratio)
    _echo(res)
    raise typer.Exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    app()

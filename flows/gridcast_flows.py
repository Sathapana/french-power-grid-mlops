"""Prefect flows for the local stack. Thin wrappers over gridcast.jobs (ADR-0003).

    uv run python flows/gridcast_flows.py serve      # register schedules, keep serving
    uv run python flows/gridcast_flows.py ingest     # one-off runs (no server needed)
    uv run python flows/gridcast_flows.py warehouse
    uv run python flows/gridcast_flows.py backfill
    uv run python flows/gridcast_flows.py issue
    uv run python flows/gridcast_flows.py monitor

Schedules (Europe/Paris):
  ingest     every 15 min: national+regional tr snapshot + weather snapshot -> raw -> vintages.
  warehouse  daily 06:30: load weather -> full dbt build (all models + tests) + source freshness.
  issue      daily 12:30: issue day-ahead forecast from local store & production card.
  monitor    daily 13:00: evaluate live load/DQ/supply alerts against latest tr actuals.
  backfill   manual: cons-def + weather bulk exports -> raw -> holidays seed -> warehouse.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime

from prefect import flow, get_run_logger, serve, task

from gridcast import jobs

LOCAL_STORE = os.environ.get("GRIDCAST_LOCAL_STORE", "local:data/archive")
MODEL_CARD = os.environ.get("GRIDCAST_MODEL_CARD", "models/production/model.json")


@task(retries=2, retry_delay_seconds=60)
def collect_task(datasets: tuple[str, ...], lookback_hours: int) -> list[dict]:
    return jobs.collect(LOCAL_STORE, datasets, lookback_hours)


@task(retries=1, retry_delay_seconds=30)
def weather_snapshot_task() -> dict:
    return jobs.weather_snapshot(LOCAL_STORE)


@task(retries=1, retry_delay_seconds=30)
def load_revisions_task(datasets: tuple[str, ...]) -> dict:
    return jobs.load_revisions(LOCAL_STORE, datasets)


@task(retries=2, retry_delay_seconds=120)
def backfill_task() -> list[dict]:
    return jobs.backfill()


@task
def load_cons_def_task() -> dict:
    return jobs.load_cons_def()


@task(retries=2, retry_delay_seconds=120)
def fetch_weather_task(start_year: int = 2020) -> dict:
    from datetime import date

    return jobs.fetch_weather(date(start_year, 1, 1), datetime.now(UTC).date())


@task
def load_weather_task() -> dict:
    return jobs.load_weather(store_uri=LOCAL_STORE)


@task(retries=1, retry_delay_seconds=60)
def holidays_task() -> int:
    return jobs.fetch_holidays()


@task
def dbt_task(*args: str) -> None:
    if not jobs.dbt(*args):
        raise RuntimeError(f"dbt {' '.join(args)} failed")


@flow(name="ingest")
def ingest(datasets: tuple[str, ...] = jobs.TR_KEYS, lookback_hours: int = 48) -> None:
    log = get_run_logger()
    for r in collect_task(datasets, lookback_hours):
        log.info("%s: +%s new / %s revised", r["dataset"], r["new_keys"], r["revised_keys"])
    try:
        log.info("weather snapshot: %s", weather_snapshot_task())
    except Exception as exc:  # noqa: BLE001 - weather outage must not block tr ingest
        log.warning("weather snapshot skipped: %s", exc)
    log.info("loaded %s", load_revisions_task(datasets))
    # Only the vintage layer: keeps the 15-min cycle short. Marts rebuild in `warehouse`.
    dbt_task("build", "--select", "+int_grid_latest")


@flow(name="warehouse")
def warehouse(full_refresh: bool = False) -> None:
    log = get_run_logger()
    log.info("loaded weather: %s", load_weather_task())
    dbt_task("seed")
    dbt_task("build", "--full-refresh") if full_refresh else dbt_task("build")
    dbt_task("source", "freshness")


@flow(name="issue")
def issue_flow() -> dict:
    log = get_run_logger()
    res = jobs.issue(LOCAL_STORE, MODEL_CARD)
    log.info("issued: %s", res)
    return res


@flow(name="monitor")
def monitor_flow() -> dict:
    log = get_run_logger()
    alerted = jobs.alert(LOCAL_STORE, MODEL_CARD)
    log.info(
        "new_alerts=%s new_incidents=%s",
        alerted["new_alerts"],
        alerted["new_incidents"],
    )
    return alerted


@flow(name="backfill")
def backfill() -> None:
    log = get_run_logger()
    log.info("downloaded %s", backfill_task())
    log.info("loaded %s", load_cons_def_task())
    log.info("weather fetched %s", fetch_weather_task())
    log.info("holidays: %s", holidays_task())
    warehouse(full_refresh=True)


def serve_all() -> None:
    serve(
        ingest.to_deployment(
            name="every-15-min",
            cron="*/15 * * * *",
            timezone="Europe/Paris",
            concurrency_limit=1,
        ),
        warehouse.to_deployment(name="daily", cron="30 6 * * *", timezone="Europe/Paris"),
        issue_flow.to_deployment(name="daily-issue", cron="30 12 * * *", timezone="Europe/Paris"),
        monitor_flow.to_deployment(
            name="daily-monitor", cron="0 13 * * *", timezone="Europe/Paris"
        ),
        backfill.to_deployment(name="manual"),
    )


if __name__ == "__main__":
    actions = {
        "serve": serve_all,
        "ingest": ingest,
        "warehouse": warehouse,
        "backfill": backfill,
        "issue": issue_flow,
        "monitor": monitor_flow,
    }
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if cmd not in actions:
        print(f"unknown command {cmd!r}; expected one of: {', '.join(actions)}", file=sys.stderr)
        raise SystemExit(2)
    actions[cmd]()

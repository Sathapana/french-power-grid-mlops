"""Prefect flows for the local stack. Thin wrappers over gridcast.jobs (ADR-0003).

    uv run python flows/gridcast_flows.py serve      # register schedules, keep serving
    uv run python flows/gridcast_flows.py ingest     # one-off runs (no server needed)
    uv run python flows/gridcast_flows.py warehouse
    uv run python flows/gridcast_flows.py backfill

Schedules (Europe/Paris):
  ingest     every 15 min: national tr snapshot -> raw -> vintage models. This is the
             < 5 min freshness demo; the always-on hourly collector runs on GitHub Actions.
  warehouse  daily 06:30: full dbt build (all models + tests) + source freshness.
  backfill   manual: cons-def bulk exports -> raw -> holidays seed -> dbt build.
"""

from __future__ import annotations

import os
import sys

from prefect import flow, get_run_logger, serve, task

from gridcast import jobs

LOCAL_STORE = os.environ.get("GRIDCAST_LOCAL_STORE", "local:data/archive")


@task(retries=2, retry_delay_seconds=60)
def collect_task(datasets: tuple[str, ...], lookback_hours: int) -> list[dict]:
    return jobs.collect(LOCAL_STORE, datasets, lookback_hours)


@task(retries=1, retry_delay_seconds=30)
def load_revisions_task(datasets: tuple[str, ...]) -> dict:
    return jobs.load_revisions(LOCAL_STORE, datasets)


@task(retries=2, retry_delay_seconds=120)
def backfill_task() -> list[dict]:
    return jobs.backfill()


@task
def load_cons_def_task() -> dict:
    return jobs.load_cons_def()


@task(retries=1, retry_delay_seconds=60)
def holidays_task() -> int:
    return jobs.fetch_holidays()


@task
def dbt_task(*args: str) -> None:
    if not jobs.dbt(*args):
        raise RuntimeError(f"dbt {' '.join(args)} failed")


@flow(name="ingest")
def ingest(datasets: tuple[str, ...] = ("national_tr",), lookback_hours: int = 48) -> None:
    log = get_run_logger()
    for r in collect_task(datasets, lookback_hours):
        log.info("%s: +%s new / %s revised", r["dataset"], r["new_keys"], r["revised_keys"])
    log.info("loaded %s", load_revisions_task(datasets))
    # Only the vintage layer: keeps the 15-min cycle short. Marts rebuild in `warehouse`.
    dbt_task("build", "--select", "+int_grid_latest")


@flow(name="warehouse")
def warehouse() -> None:
    dbt_task("seed")
    dbt_task("build")
    dbt_task("source", "freshness")


@flow(name="backfill")
def backfill() -> None:
    log = get_run_logger()
    log.info("downloaded %s", backfill_task())
    log.info("loaded %s", load_cons_def_task())
    log.info("holidays: %s", holidays_task())
    warehouse()


def serve_all() -> None:
    serve(
        ingest.to_deployment(name="every-15-min", cron="*/15 * * * *", timezone="Europe/Paris"),
        warehouse.to_deployment(name="daily", cron="30 6 * * *", timezone="Europe/Paris"),
        backfill.to_deployment(name="manual"),
    )


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"
    {"serve": serve_all, "ingest": ingest, "warehouse": warehouse, "backfill": backfill}[cmd]()

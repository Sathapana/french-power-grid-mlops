# ADR-0003: Postgres warehouse, Prefect locally, GitHub Actions always-on, one shared CLI

**Status:** accepted (2026-12-09)

## Context
- The warehouse must take writes from ingestion while the API and dashboard read from it.
- DuckDB allows a single writer and locks its file.
- An always-on Airflow needs a VM with 6–8 GB of RAM, and free VMs of that size all require
  a credit card (see ADR-0006).

## Decision
- **Warehouse: Postgres 16 with `dbt-postgres`.** It also holds MLflow and Prefect metadata.
  The dbt models are ANSI SQL, portable to Snowflake. DuckDB is only for ad-hoc local
  notebooks.
- **Raw layer:**
  - `raw.odre_{national,regional}_cons_def`: full refresh per backfill.
  - `raw.odre_{national,regional}_tr_revisions`: append-only, primary key
    `(region_code, ts_utc, ingested_at_utc)`, so reloading is a no-op.
  - Columns are added when the upstream schema grows. Nothing is ever dropped.
- **Orchestration:**
  - **Prefect** runs the local stack (backfill, 15-min ingestion for the demo, dbt, training).
  - **GitHub Actions** runs the always-on jobs (hourly collect, daily issuance, and later the
    nightly label sync and monthly reconciliation).
- **One CLI (`gridcast …`):** GitHub Actions jobs and Prefect flows are thin wrappers around
  it, so the two orchestrators can't drift apart.

## Consequences
- The dossier's A2 note changes from "Airflow" to "Prefect + GitHub Actions scheduling". That
  shows the same orchestration skills: schedules, retries, idempotent backfills.
- With no shared message bus, the local stack reads the archive the GitHub lane writes
  (`gridcast load-revisions --store hf:…`).

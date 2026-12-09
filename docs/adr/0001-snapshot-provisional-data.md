# ADR-0001: Snapshot provisional data into an append-only revision log

**Status:** accepted (2026-12-09)

## Context
- `eco2mix-national-tr` and `eco2mix-regional-tr` keep a rolling window of about 3 months.
  RTE overwrites rows in place. The records carry no version, and the only `nature` value is
  "Données temps réel".
- Consolidated values replace them in `*-cons-def` about **3 months** later, not the ~1 month
  the documentation suggests.
- `cons-def` keeps only the final `prevision_j1`, so RTE's day-ahead forecast as actually
  published is lost too.

Consequence: provisional vintages, the as-of view a model really had at forecast time,
**exist only if we record them ourselves**. Any day we don't collect is lost for good.

## Decision
- **Hourly collector on GitHub Actions** (`gridcast collect`). It makes one filtered
  `/exports/parquet` call per `tr` dataset with a 7-day lookback window, which is about
  744 of the 50,000 monthly calls per dataset.
- **Only changed rows are stored.** Each row is hashed over its non-null values plus
  `nature`; rows whose hash changed since the last run are appended with `ingested_at_utc`.
  Rows with no published value yet are skipped. Future national rows are kept because they
  already carry `prevision_j1`.
- **Archive layout** (identical locally and on the HF Hub dataset repo; one atomic commit
  per run):
  - `revisions/<dataset>/date=…/<run>.parquet`
  - `state/<dataset>.parquet`
  - a heartbeat file per run, under `runs/collect/`
- **As-of view:** for each `(region_code, ts_utc)`, take the row with the latest
  `ingested_at_utc <= t0`. This becomes the `as_of` macro in dbt (weekend 2).
- **Keepalive:** a workflow pushes an empty commit if the repo has been idle for 45 days, so
  GitHub never disables the schedule.

## Consequences
- An honest, leakage-free evaluation track only starts on the day the collector first runs.
- GitHub cron delays of 10–30 min cost only timing precision. The 7-day window re-captures
  anything missed.
- A brand-new all-null upstream column doesn't re-log rows. A newly *filled* column does, once.

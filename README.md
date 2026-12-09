# gridcast — French Power Grid Warehouse, Day-Ahead Forecast & Anomaly Service

Day-ahead probabilistic load forecasting and anomaly alerting for the French grid, built on
RTE éCO2mix open data (ODRÉ). It also serves as an end-to-end MLOps portfolio project:
revision-aware ingestion, a dbt warehouse, tracked models, a served API, and a monitoring
loop driven by delayed ground truth.

**Status:** Level 1, weekend 2 done. The collector runs hourly. The dbt warehouse is built:
vintages, `as_of`, features, the three baselines, and 46 data tests on real data. Prefect
flows run the local stack. Next: models, MLflow and the API (see the [roadmap](#roadmap)).

## Why the collector comes first

RTE's real-time datasets (`eco2mix-*-tr`) keep a rolling window of about 3 months and
**overwrite rows in place**, with no version history. The consolidated datasets replace those
values about 3 months later. So if you train or backtest on consolidated history, you leak
future revisions, and the only way to know *what was published when* is to snapshot it
yourself. Every day you don't collect is lost for good. That includes RTE's day-ahead
forecast (`prevision_j1`) as it was actually published.

`gridcast collect` runs every hour on GitHub Actions. It fetches the last 7 days of national
and regional `tr` data, costing **1 ODRÉ call per dataset** via a filtered `/exports/parquet`,
which is about 744 of the 50,000 monthly calls per dataset. It hashes each row and appends
**only new or changed rows**, each stamped with `ingested_at_utc`, to an append-only log:

```
revisions/<dataset>/date=YYYY-MM-DD/<run>.parquet   # changed rows only
state/<dataset>.parquet                             # last hash per (region_code, ts_utc)
runs/collect/date=YYYY-MM-DD/<run>.json             # heartbeat + stats every run
```

To get the data exactly as known at any time `t0`, take the row with the latest
`ingested_at_utc <= t0` for each key. That is the dbt macro `as_of(relation, t0)`.

## Warehouse (dbt on Postgres)

```
raw.*                       loader output: cons-def full refresh + append-only tr revisions
staging.stg_odre__*         30-min grain, canonical English measures, impossible values nulled + flagged
staging.stg_reference__calendar   Paris days 2012-2031: day type, holidays, DST shape
intermediate.int_grid_vintages    every version of every value (tr / consolidated / definitive)
intermediate.int_grid_latest      most mature value per key: labels, historical track
marts.mart_grid_features    day-ahead features, all available at issue time (D-1 12:00 Paris)
marts.mart_baselines        actuals vs persistence t-168h, RTE prevision_j1, calendar q05/q50/q95
```

The tests encode what the data really looks like, and each quirk was found by a test:
- Autumn DST days have 48 half-hours in every éCO2mix dataset: the first 02:00 hour is
  never published.
- Spring DST days carry phantom rows labelled 02:xx. The loader keeps the row whose label
  matches the timestamp.
- Regions sum to the national figure everywhere in cons-def. `tr` is looser, so that check
  only warns.
- `as_of` has a hand-built unit test and a no-leakage test on real revisions.
- Features are checked to be available at issue time. There is a flat-line guard, a
  whole-missing-day check, and a slot count per day.
- Real upstream defects are allowed through only via a reasoned `known_data_gaps` seed
  (e.g. Île-de-France at 0 MW on 2026-08-23 18:00).

Reference numbers (national, historical track, 2023–2025): RTE day-ahead MAE is about
1.3 GW (MAPE about 2.7%), persistence (t-168h) about 3.4 GW, and calendar band median about
3.1 GW. The nominal 90% calendar band covers only 65–90%, which is why Level 2 calibrates
its intervals.

## Quickstart (local)

```bash
uv sync                                        # all groups: dev, dbt, flows
uv run pytest                                  # unit tests (no network, no DB)
docker compose -f docker/docker-compose.yml up -d   # Postgres :5433 + Prefect UI :4200
uv run gridcast backfill                       # 2 bulk exports: national + regional cons-def
uv run gridcast load-cons-def                  # -> raw.odre_{national,regional}_cons_def
uv run gridcast collect --store local:data/archive --lookback-hours 2400   # whole tr window
uv run gridcast load-revisions --store local:data/archive
uv run gridcast dbt seed && uv run gridcast dbt build    # ~5 min on full history
uv run pytest -m postgres                      # loader tests against the running Postgres
uv run pytest -m live                          # contract test vs the real API (2 calls)

# Prefect: ingest every 15 min, warehouse daily, backfill on demand
PREFECT_API_URL=http://localhost:4200/api uv run python flows/gridcast_flows.py serve
```

`docker/postgres-init` creates the `prefect` and `mlflow` databases on a **fresh** volume.
On an existing volume, create them once:
`docker compose -f docker/docker-compose.yml exec postgres psql -U gridcast -c "CREATE DATABASE prefect" -c "CREATE DATABASE mlflow"`.
CI runs the same `dbt build` on a small real-data slice (`tests/fixtures/ci`,
regenerated by `scripts/make_ci_fixture.py`).

## Turning on the always-on collector (one-time)

1. Create a free Hugging Face account and a **dataset** repo, e.g. `<you>/fr-grid-archive`.
2. Create an HF access token with **write** access to that repo.
3. In the GitHub repo, go to Settings → Secrets and variables → Actions:
   - secret `HF_TOKEN` = the token
   - variable `GRIDCAST_STORE` = `hf:<you>/fr-grid-archive`
4. Run **Actions → collect → Run workflow** once by hand, then check the files in the HF repo.
   The hourly schedule takes over after that.

GitHub disables scheduled workflows after 60 days with no repo activity. The `keepalive`
workflow prevents that.

## Layout

```
src/gridcast/   ingest/ (odre, normalize, revision_log, collect, backfill, holidays),
                store.py, pg.py, jobs.py (shared job entry points), cli.py
dbt/            models (staging / intermediate / marts), macros (as_of), seeds, tests
flows/          Prefect flows (thin wrappers over gridcast.jobs)
tests/          unit tests; -m postgres and -m live suites; fixtures/ci for CI's dbt build
docker/         docker-compose.yml (Postgres + Prefect; MLflow, API and dashboard later)
docs/           project brief, framing dossier, research, ADRs (docs/adr)
```

## Roadmap

| Level | Weekends | Scope |
|---|---|---|
| L1 | 1–3 | Collector + backfill → dbt warehouse (staging / intermediate / marts, `as_of`) → 3 baselines + MSTL in MLflow → FastAPI `/health` `/predict` `/metrics` → daily forecast issuance → golden-event replays |
| L2 | 4–8 | 12 regions, weather (Météo-France observations; Open-Meteo 1-day-lead forecasts), LightGBM quantile models + MinT + MAPIE conformal intervals, alerting, Streamlit dashboard on an HF Space |
| L3 | 9–12 | Monthly reconciliation of `tr` against cons-def, ACI coverage, Evidently drift checks, alert labelling via GitHub Issues, per-fuel supply detector, promotion gates |

The design decisions are recorded in [docs/adr](docs/adr).

## Data & licences

Data: RTE éCO2mix via ODRÉ, under the Etalab Open Licence 2.0. Code: MIT.

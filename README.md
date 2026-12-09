# gridcast — French Power Grid Warehouse, Day-Ahead Forecast & Anomaly Service

Day-ahead probabilistic load forecasting and anomaly alerting for the French grid, built on
RTE éCO2mix open data (ODRÉ). It also serves as an end-to-end MLOps portfolio project:
revision-aware ingestion, a dbt warehouse, tracked models, a served API, and a monitoring
loop driven by delayed ground truth.

**Status:** Level 1, weekend 1. The provisional-data collector and the cons-def backfill work.
See the [roadmap](#roadmap).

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
`ingested_at_utc <= t0` for each key.

## Quickstart (local)

```bash
uv sync
uv run pytest                                  # unit tests (no network, no DB)
uv run gridcast collect --store local:data/archive
docker compose -f docker/docker-compose.yml up -d postgres
uv run gridcast backfill                       # 2 bulk exports: national + regional cons-def
uv run gridcast load-cons-def                  # -> raw.odre_{national,regional}_cons_def
uv run gridcast load-revisions --store local:data/archive
uv run pytest -m postgres                      # loader tests against the running Postgres
uv run pytest -m live                          # contract test vs the real API (2 calls)
```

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
src/gridcast/   ingest/ (odre, normalize, revision_log, collect, backfill), store.py, pg.py, cli.py
tests/          unit tests; -m postgres and -m live suites
docker/         docker-compose.yml (Postgres now; Prefect, MLflow, API and dashboard later)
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

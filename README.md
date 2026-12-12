# gridcast — French Power Grid Warehouse, Day-Ahead Forecast & Anomaly Service

Day-ahead probabilistic load forecasting and anomaly alerting for the French grid, built on
RTE éCO2mix open data (ODRÉ). It also serves as an end-to-end MLOps portfolio project:
revision-aware ingestion, a dbt warehouse, tracked models, a served API, and a monitoring
loop driven by delayed ground truth.

**Status:** Level 1, weekend 3 done. The collector archives revisions hourly; the dbt
warehouse holds vintages, `as_of` and baselines; MSTL is backtested over 974 days and
tracked in MLflow; a daily job issues forecasts to the Hub; a FastAPI service serves them;
7 golden-event replays run in CI. Open item for the L1 exit gate: 2 weeks of collector
history. Level 2, weekend 4 done: hourly weather for 12 regional stations (observations since
2020, archived 1-/2-day-lead forecasts since 2024, live snapshots every collector run) is in
the warehouse and the feature mart ([ADR-0008](docs/adr/0008-weather-covariates.md)).
Weekend 5 done: LightGBM quantile models with honest weather reach **0.88 × RTE's MAE** for
France over 2024-02 .. 2026-11, against MSTL's 1.14 ([ADR-0009](docs/adr/0009-lightgbm-quantile-models.md)).
Weekend 6 done: per-region conformal bands and WLS reconciliation give **0.87 × RTE's MAE with
88% coverage** for France (every region 88–89%), which meets the Level 2 bar. The LightGBM card
is the production model and issues France and the 12 regions daily; MSTL keeps issuing as
the baseline ([ADR-0010](docs/adr/0010-calibration-reconciliation-serving.md)).
Weekend 7 done: `gridcast alert` judges the issued forecasts of all 13 series every hour after
`collect`, groups alerts into incidents and appends them to the Hub. Golden replays of the
served LightGBM cover Storm Ciarán, where only Brittany pages
([ADR-0011](docs/adr/0011-regional-alerting-and-golden-replays.md)).
Retrain (Dec 2026): 6 more features, led by the issue day's morning load, give **879 MW,
0.68 × RTE's MAE** on the same backtest (from 1,115). The new card is on the shadow track
until the promotion gate ([ADR-0017](docs/adr/0017-retrain-with-morning-load-and-weather-features.md)).
Weekend 8 done: a public dashboard shows each issued day's band, median, actuals and RTE
for any of the 13 series, plus live scores and the alert log. It reads the Hub only. Since
Docker Spaces now need a paid plan, it is a static page on a free Hugging Face Space,
rebuilt every hour. The Streamlit app, with the whole 2024-2026 backtest to browse, runs
on Streamlit Community Cloud ([ADR-0012](docs/adr/0012-public-dashboard-space.md)):
[static page](https://sathapanac-gridcast.static.hf.space),
[interactive app](https://french-gridcast.streamlit.app), which lists the 108 incidents the live
alert rule raises over the backtest and the 12 nuclear supply incidents of 2022-2026
(including the January 2023 strike); select one to see it.
Level 3, weekend 9 done: every alert incident opens a GitHub Issue. Its verdict label
(`true_outage`, `weather_regime`, `upstream_data_glitch`, `false_alarm`) syncs to the Hub,
where alert precision is computed. The served band now tracks its own misses online, which
cuts region-months below 80% coverage from 14% to 2.4% on the backtest
([ADR-0013](docs/adr/0013-alert-labels-and-band-tracking.md)).
Weekend 10 done: a nuclear supply detector models what nuclear *should* produce from its
availability and residual demand, and flags weekday shortfalls. It catches the 19 Jan 2023
strike, which per-fuel z-scores could not separate from ordinary days, and flags about 2.7
incidents a year ([ADR-0014](docs/adr/0014-nuclear-supply-detector.md)).
Weekend 11 done: a weekly drift check splits live errors by weather regime and season, so a
cold month reads as covariate drift, not as model degradation. A new card earns production
only through a gate on 28 days of live shadow track against the current one
([ADR-0015](docs/adr/0015-drift-by-regime-and-promotion-gate.md)).
Weekend 12 done: once RTE publishes a month of consolidated data (about 3 months late), a
weekly job reconciles it with the tr log. It reports revisions, forecast scores on tr vs
consolidated, and alerts that vanish on consolidated data
([ADR-0016](docs/adr/0016-tr-vs-consolidated-reconciliation.md)).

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
staging.stg_meteofrance__*, stg_openmeteo__*   hourly weather per station (UTC)
intermediate.int_weather_*  regional + population-weighted France, 30-min grid, honest forecast lead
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

## Models and forecasts

Backtest, national, historical track (consolidated inputs up to the issue time, so
optimistic), 2024-01-01 to 2026-08-31, one forecast per day issued at D-1 12:00 Paris:

| Model | MAE | MAPE | Pinball (q05/q50/q95) | 90% coverage | MAE / RTE |
|---|---|---|---|---|---|
| RTE `prevision_j1` | 1,363 MW | 2.73% | - | - | 1.00 |
| **MSTL + holidays** | **1,535 MW** | **2.93%** | **420 MW** | **87.6%** | **1.13** |
| Calendar band | 3,070 MW | 5.86% | 799 MW | 83.8% | 2.25 |
| Persistence t-168h | 3,292 MW | 6.15% | 908 MW | 82.4% | 2.42 |

- **MSTL** (daily + weekly seasonality, naive trend) is refit at every issue on 8 weeks of
  history, on a Paris wall-clock grid so DST days come out at 46/48 slots. Public holidays
  are cleaned from the history and forecast with a shrunk Sunday profile.
- **Bands** are the 5%/95% quantiles of each model's own relative errors over the 28 days
  before the issue (rolling split conformal).
- **No leakage:** setting every value at or after the issue time to 1e6 changes no forecast.
- **Alerts** (ADR-0005, amended): 2 consecutive slots outside the 90% band *and* at least
  one band width beyond it. Over the backtest that is 0.9 alerts per 30 ordinary days and
  none on DST days or holidays, while the 18 Nov 2025 cold onset still pages.
- **Golden replays** (`tests/test_golden.py`): DST days, Assumption Day, the COVID lockdown
  (a known L1 miss), a sudden and a persistent cold spell, and a synthetic frozen feed.
  Findings and criteria: [ADR-0007](docs/adr/0007-level1-models-and-promotion.md).

Promotion is a git change. `gridcast train-gbm` writes the LightGBM **model card**:
- `model.json`, holding the reconciliation matrix, the per-region conformal corrections and
  the backtest metrics;
- one booster per quantile in `lgbm/`.

Copy both into `models/production/` and commit. `promote.yml` then pushes them to the HF
model repo with a `production` tag. The Level 1 MSTL card stays issuable as
`mstl-baseline`.

`issue.yml` forecasts D every day after 12:00 Paris with both cards. Each uses only what was
known at the issue time:
- the `tr` revision logs;
- Météo-France observations;
- the newest Open-Meteo snapshot.

It writes `forecasts/date=D/<version>__*.parquet` to the Hub. The API serves the production
card's forecast for `FR` and each region code.

## Quickstart (local)

```bash
uv sync                                        # all groups: dev, dbt, flows, models, tracking, serve
uv run pytest                                  # unit tests + golden replays (no network, no DB)
docker compose -f docker/docker-compose.yml up -d   # Postgres :5433, Prefect :4200, MLflow :5000, API :8000
uv run gridcast backfill                       # 2 bulk exports: national + regional cons-def
uv run gridcast load-cons-def                  # -> raw.odre_{national,regional}_cons_def
uv run gridcast collect --store local:data/archive --lookback-hours 2400   # whole tr window
uv run gridcast load-revisions --store local:data/archive
uv run gridcast fetch-weather                  # Météo-France obs 2020+, Open-Meteo 1-/2-day leads 2024+ (~10 min)
uv run gridcast load-weather                   # -> raw.meteofrance_hourly_obs, raw.openmeteo_previous_runs
uv run gridcast dbt seed && uv run gridcast dbt build    # ~8 min on full history
uv run python scripts/weather_signal.py        # how much of MSTL's error is weather (ADR-0008)
uv run pytest -m postgres                      # loader tests against the running Postgres
uv run pytest -m live                          # contract test vs the real API (2 calls)

# Prefect: ingest every 15 min, warehouse daily, backfill on demand
PREFECT_API_URL=http://localhost:4200/api uv run python flows/gridcast_flows.py serve

# Models: backtest (~10 min on 7 cores), MLflow runs, model card, golden replays
MLFLOW_TRACKING_URI=http://localhost:5000 uv run gridcast backtest --start 2024-01-01 --end 2026-08-31
uv run gridcast export-model --local-path models/production/model.json
uv run gridcast golden                         # add --build to re-cut fixtures from the warehouse
uv run gridcast backtest-gbm                   # LightGBM, 12 quarterly refits, CQR + WLS (~40 min)
uv run gridcast backtest-gbm --reuse-points data/backtest/<id>   # post-processing only (~2 min)
uv run python scripts/gbm_report.py            # error and coverage by season, holidays, Christmas
uv run gridcast train-gbm                      # production boosters + frozen calibration -> data/model/lgbm
uv run gridcast golden-gbm                     # served-LightGBM replays, 13 series (--build re-cuts)
uv run gridcast alert --model data/model/lgbm/model.json   # judge today's/yesterday's forecasts
uv run pytest -m warehouse                     # live feature rebuild == dbt mart
uv run python scripts/band_tracking.py         # frozen vs rolling vs tracked bands (ADR-0013)
uv run gridcast golden-supply                  # nuclear supply detector replays (--build re-cuts)
uv run gridcast drift --store hf:<you>/fr-grid-archive --model hf:<you>/fr-grid-model
uv run gridcast gate --store hf:<you>/fr-grid-archive --production hf:<you>/fr-grid-model
uv run gridcast reconcile --store hf:<you>/fr-grid-archive   # months newly consolidated
uv run gridcast alert-report --store hf:<you>/fr-grid-archive   # alert precision from labels

# Dashboard (reads the Hub archive; GRIDCAST_STORE=local:data/archive for a local one)
uv run --extra dashboard streamlit run app/streamlit_app.py   # live track + backtest pages
uv run gridcast publish-backtest --store hf:<you>/fr-grid-archive  # backtest for the app
uv run gridcast publish-supply-replay --store hf:<you>/fr-grid-archive  # needs Postgres
uv run gridcast seed-supply-history --store hf:<you>/fr-grid-archive    # once; needs Postgres
uv run gridcast site --store hf:<you>/fr-grid-archive --model hf:<you>/fr-grid-model  # static page

# Issue a forecast into a local archive, then serve it
uv run gridcast issue --store local:data/archive --model data/model/lgbm/model.json
curl "localhost:8000/predict?date=2026-12-11&region=11"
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
5. For forecasts:
   - create a **model** repo (e.g. `<you>/fr-grid-model`);
   - set the variable `GRIDCAST_MODEL_REPO` to it;
   - commit `models/production/`.

   `promote.yml` then tags it `production`, and `issue.yml` uses it daily.

6. For the public dashboard:
   - pick a **static Space** name (e.g. `<you>/gridcast`); the first deploy creates it;
   - give `HF_TOKEN` write access to it;
   - set the variable `GRIDCAST_SPACE` to it.

   `collect.yml` then rebuilds the page every hour, and `space.yml` on each push that
   changes the page's code. Static Spaces are free; Docker and Gradio Spaces need HF PRO.

7. For the Streamlit app (free, Streamlit Community Cloud):
   - run `gridcast publish-backtest` once;
   - sign in at share.streamlit.io with GitHub;
   - create an app from this repository: branch `main`, file `app/streamlit_app.py`.

   It installs `app/requirements.txt` and reads the public archive, so it needs no secrets.

GitHub disables scheduled workflows after 60 days with no repo activity. The `keepalive`
workflow prevents that.

GitHub's `schedule` trigger is best-effort, and for this repo it did not fire at all on day
one. An external cron service calls `workflow_dispatch` every hour (collect) and daily
(issue) instead; both workflows tolerate double triggers. Setup:
[docs/runbooks/external-trigger.md](docs/runbooks/external-trigger.md).

## Layout

```
src/gridcast/   ingest/ (odre, normalize, revision_log, collect, backfill, holidays, weather),
                models/ (persistence, MSTL, LightGBM, bands, conformal, reconcile),
                eval/ (metrics, backtest, gbm_backtest, golden, gbm_golden, supply_golden),
                features.py (day-ahead features), live_features.py (the same rows from the Hub),
                forecast.py (the one forecast path), issue.py, alerts.py (rule), monitor.py
                (hourly alert job), supply.py (nuclear supply detector), drift.py (drift by regime), consolidation.py (tr vs cons-def),
                gate.py (promotion gate), tracker.py (alert issues, labels, precision), hub.py (model card),
                serve/api.py (FastAPI), dashboard.py (dashboard data), timegrid.py, holidays.py,
                store.py, pg.py, jobs.py, cli.py
app/            streamlit_app.py (router), views/ (live track, backtest), requirements.txt
                (Streamlit Community Cloud); the hourly static page is gridcast/site.py
space/          card (README.md) of the static HF Space
dbt/            models (staging / intermediate / marts), macros (as_of), seeds, tests
flows/          Prefect flows (thin wrappers over gridcast.jobs)
models/         production/ (LightGBM card, boosters, drift reference), challenger/ (shadow track,
                when there is one), mstl-baseline/ (Level 1 card, for the record)
tests/          unit tests, golden replays; -m postgres and -m live suites; fixtures/
docker/         docker-compose.yml (Postgres, Prefect, MLflow, API), Dockerfile, mlflow.Dockerfile
docs/           project brief, framing dossier, research, ADRs (docs/adr)
```

## Roadmap

| Level | Weekends | Scope |
|---|---|---|
| L1 | 1–3 | Collector + backfill → dbt warehouse (staging / intermediate / marts, `as_of`) → 3 baselines + MSTL in MLflow → FastAPI `/health` `/predict` `/metrics` → daily forecast issuance → golden-event replays |
| L2 | 4–8 | 12 regions, weather (Météo-France observations; Open-Meteo 1-day-lead forecasts), LightGBM quantile models + MinT + MAPIE conformal intervals, alerting, public dashboard on an HF Space |
| L3 | 9–12 | Monthly reconciliation of `tr` against cons-def, ACI coverage, Evidently drift checks, alert labelling via GitHub Issues, per-fuel supply detector, promotion gates |

The design decisions are recorded in [docs/adr](docs/adr).

## Data & licences

Data: RTE éCO2mix via ODRÉ, and Météo-France hourly observations via data.gouv.fr, both
under the Etalab Open Licence 2.0. Weather forecasts:
[Open-Meteo](https://open-meteo.com/) (CC BY 4.0, free tier for non-commercial use). Code: MIT.

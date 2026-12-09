# Technical Framing Dossier: French Power Grid Analytics Warehouse & Live Forecast/Anomaly Service

> **Revised 2026-12-09.** Checking the live APIs corrected several assumptions in this
> dossier. Where it conflicts with the [ADRs](adr/README.md), the ADRs win. Corrections:
> - **Forecast:** day-ahead, issued at D-1 12:00 Paris, **48 × 30-min** slots ([ADR-0002](adr/0002-day-ahead-30min-grain.md)).
> - **Stack:** Postgres + `dbt-postgres`; **Prefect** replaces Airflow; GitHub Actions runs the always-on lane ([ADR-0003](adr/0003-warehouse-and-orchestration.md)).
> - **Provisional data:** `tr` is overwritten in place and consolidated about **3 months** later, so we snapshot it ourselves ([ADR-0001](adr/0001-snapshot-provisional-data.md)).
> - **Quota:** 50,000 calls **per dataset** per month.
> - **Weather:** Open-Meteo Previous Runs (1-day lead) for honest evaluation and serving ([ADR-0004](adr/0004-leakage-policy.md)).
> - **Success bar:** within 15% of RTE MAE plus calibrated intervals ([ADR-0005](adr/0005-success-bar-and-alerting.md)).
> - **Hosting:** no AWS; a Hugging Face Space ([ADR-0006](adr/0006-zero-card-hosting.md)).

## 1. Executive Framing
- **Track & Difficulty**: `MLOps (with Analytics Warehouse & Data Engineering)` — `07/10`
- **Operational Objective**: Deliver an end-to-end, containerized analytics warehouse, probabilistic load forecasting & residual anomaly service, and interactive decision dashboard for the French electricity grid, targeting `< 5 min` ingestion freshness latency on 15-minute telemetry, `< 200 ms` p95 `/predict` latency, and `87%–93%` empirical coverage for nominal `90%` prediction intervals.
- **Free-Access & Open-Source Guarantee**: 100% Open Data / Free APIs (zero credit cards, zero paid tiers) + Open-Access literature + OSI-approved OSS stack runnable locally via Docker Compose.
- **Career-Gap Traceability (`skills_to_develop.md`)**:
  - **A1 (Production ML Service):** Dockerized FastAPI (`/health`, `/predict`, `/metrics`), GitHub Actions CI (`pytest`, `dbt test`, container build), MLflow tracking/registry, and Prometheus/Evidently monitoring.
  - **A2 (SQL + Warehouse + Orchestration):** `dbt-core` medallion layers (`staging` -> `intermediate` -> `marts`) with analytical window SQL and DQ tests over ANSI-compatible `PostgreSQL` (1:1 portable to Snowflake), orchestrated by `Prefect` flows locally and GitHub Actions schedules for the always-on lane.
  - **A6 (Decision UI) + Domain:** Interactive `Streamlit` + `Plotly` dashboard with regional filters and calibrated uncertainty bands grounded in French electricity-market fundamentals.

## 2. Data Dictionary & Ingestion Blueprint
- **Live vs. Backfill Strategy**:
  - **Historical Backfill (14 years, 2013–2026):** Execute 2 single HTTP GET calls to `/exports/parquet` on `eco2mix-national-cons-def` (`~490,560` rows) and `eco2mix-regional-cons-def` (`~2,943,360` rows), bypassing Opendatasoft Explore API v2.1's `10,000`-row `/records` `offset` pagination cap. Total compressed Parquet footprint is `~114.6 MB`. *(Revised: cons-def consumption is effectively 30-min; national spans 2012–2026.)*
  - **Live Incremental Polling:** *(Revised.)* GitHub Actions runs `gridcast collect` hourly: one filtered `/exports/parquet` call per `tr` dataset over a 7-day window, appending only changed rows to a revision log (ADR-0001). The local Prefect stack can also poll national `tr` every 15 min for the freshness demo. `/records` returns at most 100 rows per call and isn't used.
  - **Covariate Ingestion:** Daily download of 12 representative department `.csv.gz` files from Météo-France `data.gouv.fr` (`372` files/month, keyless `Etalab Open Licence 2.0`) plus annual fetch of `https://calendrier.api.gouv.fr/jours-feries/metropole.json`.
- **Schema & Cadence Summary**:
  - **Canonical Keys:** `(ts_utc, region_code)` with `region_code = 'FR'` for national rows and INSEE codes for the 12 metropolitan regions. Derive `ts_paris = ts_utc AT TIME ZONE 'Europe/Paris'` for calendar features so 23h spring-forward and 25h autumn-fallback DST transitions never collide.
  - **Core Measures:** `consommation` (MW), `prevision_j1` (day-ahead RTE forecast, MW), `prevision_j` (intraday RTE forecast, MW), generation mix (`nucleaire`, `eolien`, `solaire`, `hydraulique`, `gaz`, `fioul`, `charbon`, `bioenergies`), `taux_co2` (gCO2eq/kWh), and cross-border exchanges (`ech_comm_*`).
  - **Vintage Snapshotting (`as_of_timestamp`):** Real-time `tr` rows are provisional and reconciled ~3 months later in `cons-def` (observed 2026-12; documented as mid-M+1). Store `source_vintage` (`tr` vs `cons_def`) and `ingested_at_utc` in `raw` and `int_grid_vintages` so backtests query only data known as of forecast time `t_0`.
- **dbt Medallion Layers**:
  - `stg_odre_national` / `stg_odre_regional`: Deduplicate on `(ts_utc, region_code, source_vintage)`, enforce non-null `ts_utc` and positive `consommation` tests.
  - `int_grid_weather_joined`: Left-join hourly Météo-France temperature/wind and statutory holiday flags; compute 7-day (`t - 672` slots) and 24-hour (`t - 96` slots) lags and rolling 28-day MAD via SQL `LAG(...) OVER (PARTITION BY region_code ORDER BY ts_utc)` window functions.
  - `mart_grid_features` & `mart_forecast_reconciliation`: Feature mart for training/serving and delayed reconciliation mart joining provisional `tr` predictions against consolidated `cons-def` actuals.
- **Verified Quota Math (`research/quota_check.py`, exit `0`)**:
  - *(Revised.)* The quota is 50,000 calls **per dataset** per month. Worst case `eco2mix-national-tr` = `3,920` calls/month (`7.8%`): hourly collector + 15-min local demo + ad-hoc.
  - Naive 1-second polling = `2,678,400` calls/month, exhausting the cap in **`13.89` hours**.

## 3. Baseline-to-SOTA Selection Matrix
| Stage | Selected Method / OSS Tool | License & Health | Why Selected (and What Was Rejected) |
| :--- | :--- | :--- | :--- |
| **Zero-ML Baselines** | `t - 168h` Seasonal Persistence, RTE `prevision_j1` Residual, Calendar Quantile Band | N/A (SQL / Python) | Mandatory leakage-free benchmarks; `prevision_j1` provides RTE's real operational bar. |
| **Orchestration & Warehouse** | `PrefectHQ/prefect` + `dbt-labs/dbt-core` + `postgres/postgres` | `OSS (Apache-2.0)` / `OSS (MIT)` / `ACTIVE` | Zero-cost local ANSI SQL stack portable 1:1 to Snowflake; avoids proprietary SaaS lock-in. |
| **Level 1 Statistical** | `Nixtla/statsforecast` (`MSTL`, `AutoETS`) + `mlflow/mlflow` + `fastapi/fastapi` | `OSS (Apache-2.0)` / `OSS (MIT)` / `ACTIVE` | Fast multi-seasonal decomposition; rejects `LEGACY_UNMAINTAINED` `linkedin/luminol` and `facebookresearch/Kats`. |
| **Level 2 Quantile + Conformal** | `microsoft/LightGBM` + `Nixtla/hierarchicalforecast` (`MinT`) + `scikit-learn-contrib/MAPIE` | `OSS (MIT)` / `OSS (BSD-3-Clause)` / `ACTIVE` | Captures nonlinear electric-heating thermosensitivity, guarantees regional-to-national coherence, and calibrates intervals. |
| **Level 3 Observability & UI** | `evidentlyai/evidently` + `streamlit/streamlit` + `plotly/plotly.py` | `OSS (Apache-2.0)` / `OSS (MIT)` / `ACTIVE` | Segmented drift vs. regime-shift diagnostics and interactive operator dashboard. |
| **Level 2/3 Deep Benchmark** | `N-HiTS` / `TFT` (via `Nixtla/neuralforecast`) | `OSS (Apache-2.0)` / `ACTIVE` | Optional benchmark evaluated only if it beats LightGBM + MinT on out-of-time pinball loss. |

## 4. Core Trap & Evaluation Protocol
- **Central Methodological Trap**: Training on consolidated `cons-def` actuals and realized weather without `as_of_timestamp` vintage snapshots leaks future RTE revisions, while France's ~2.4 GW/°C winter heating gradient and multi-scale calendar/DST cycles cause naive residual thresholds to trigger false alert storms during cold snaps and summer holidays.
- **Quantitative Baselines & Metrics**:
  - **Point & Quantile Accuracy:** MAE (MW), MAPE (%), and mean Pinball Loss across `q10`, `q50`, `q90` compared directly against RTE `prevision_j1` and `t - 168h`.
  - **Uncertainty Calibration:** Empirical coverage of `90%` intervals (target `87%–93%`) and Winkler Interval Score.
  - **Operational Alerting:** Alert precision, false-alert rate per month (`<= 2` unverified false alerts/month), and `tr` vs. `cons-def` vintage revision MAE.
- **Golden Reference Events**:
  | Event / Regime | Window | Expected Behavior & Pass Criterion |
  | :--- | :--- | :--- |
  | **Storm Ciarán** | `2023-11-01` to `2023-11-03` | Regional residual alert triggers in Brittany/Normandy (~1.2M outages) + wind spike (~15.9 GW) captured. |
  | **Pension-Reform Strikes** | `2023-03-07` to `2023-03-23` | Supply-mix anomaly flags ~3.3 GW (~5%) generation drop across nuclear/hydro/thermal. |
  | **Dec 2022 Cold Snap & Sobriety** | `2022-12-01` to `2022-12-20` | Diagnostic separates −8.5% to −9% structural demand shift from sensor failure; ACI widens intervals and recovers coverage. |
  | **COVID-19 Lockdown Onset** | `2020-03-17` to `2020-04-15` | Structural break detected; retraining gate triggers cleanly. |
  | **Assumption Day Trough** | `2024-08-15` | **Zero outage alerts** despite annual demand trough. |
  | **DST Transitions (23h / 25h)** | `2024-03-31` & `2024-10-27` | **Zero duplicate-PK errors** and **zero false residual spikes**. |
  | **Synthetic Telemetry Flatline** | Controlled replay | `dbt` freshness/uniqueness test fails and raises DQ alert before `/predict` serves stale data. |

## 5. Progressive Architecture (Levels 1-3)

```mermaid
flowchart LR
    A["ODRE eco2mix (tr + cons-def) & Meteo-France + Holidays"] --> B["GitHub Actions (hourly collect, daily issue) + Prefect flows"]
    B --> C["Postgres + dbt-core (stg -> int -> marts)"]
    C --> D["MLflow Training & Registry (Baselines, LightGBM, MinT, MAPIE)"]
    D --> E["Dockerized FastAPI (/health, /predict, /metrics)"]
    C --> F["Evidently Drift & Vintage Reconciliation"]
    E --> G["Streamlit + Plotly Decision Dashboard"]
    F --> G
```

- **ADR-1 (Level 1 Thin Slice — Local Docker Compose + National E2E):**
  - *Decision:* Run Prefect, PostgreSQL, `dbt-core`, MLflow, and FastAPI in a single local Docker Compose stack, starting exclusively with national `eco2mix-national-cons-def` + `eco2mix-national-tr` and GitHub Actions CI (`pytest`, `dbt test`, Docker image build).
  - *Consequences:* Delivers a testable, deployable ML service in Weekend 1–2 without cloud spend; ANSI SQL in `dbt` remains 1:1 portable to Snowflake or AWS RDS.
- **ADR-2 (Level 2 Scale & Storage — Partitioned Regional Marts + MinT + Conformal + Dashboard):**
  - *Decision:* Partition Parquet/warehouse tables by `(year, month, region_code)` with `as_of_timestamp` vintage keys; train a global pooled `LightGBM` quantile model reconciled across the 12 regions via `HierarchicalForecast` (`MinTrace`), wrapped with `MAPIE` conformal intervals, an alert cooldown (`>= 2h` suppression window), and a `Streamlit`/`Plotly` UI.
  - *Consequences:* Prevents regional-to-national forecast incoherence and eliminates cold-snap alert storms while keeping CPU training under 2 minutes.
- **ADR-3 (Level 3 Observability & Retraining — Delayed Truth Reconciliation + ACI + Registry Gates):**
  - *Decision:* Add a monthly reconciliation job (GitHub Actions) comparing `tr` forecasts against newly published `cons-def` actuals, online Adaptive Conformal Inference (ACI) coverage tracking, segmented `Evidently` drift reports, a human alert-qualification table, and automated MLflow Model Registry promotion gates (public demo on a Hugging Face Space; AWS dropped per ADR-0006).
  - *Consequences:* Closes the feedback loop between provisional real-time operations and consolidated ground truth.

## 6. Risk & Failure-Mode Register
| Risk | Trigger | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| **ODRÉ Quota Exhaustion** | Tight-loop polling or unbatched per-region calls | HTTP 429 / IP block within hours | One export call per dataset per hourly run (`744/50,000` per dataset), asserted in `quota_check.py`. |
| **`/records` 10k Offset Truncation** | Attempting historical backfill via `/records` | Silent data truncation after 10,000 rows | Mandate `/exports/parquet` for all historical backfills. |
| **DST Duplicate / Missing Hour Crash** | Joining or indexing on naive `Europe/Paris` timestamps | Primary-key collision on `2024-10-27` or missing `02:00` on `2024-03-31` | Store canonical `ts_utc` PKs; derive local calendar features via timezone projection. |
| **Vintage Revision Backtest Leakage** | Training on `cons-def` without `as_of` filtering | Over-optimistic offline MAE that degrades in live `tr` serving | Maintain `source_vintage` + `ingested_at_utc` columns and evaluate live `tr` separately from `cons-def`. |
| **Cold-Snap Alert Storm** | Static residual thresholds during −1°C/+2.4 GW winter drops | Operator alert fatigue | Condition quantile models on Météo-France temperature + ACI intervals + 2h alert cooldown. |
| **Stale Upstream Telemetry** | ODRÉ feed stalls or repeats last MW value | Corrupt `/predict` features and false flatline alerts | Run `dbt` freshness and zero-variance window checks upstream of `/predict`. |

## 7. Day-1 Implementation Kickoff Checklist
- [ ] Run `python research/quota_check.py` and verify exit code `0` (`QUOTA_OK: ...`).
- [ ] Initialize repository with `uv`, `Dockerfile`, `docker-compose.yml` (Prefect, Postgres, MLflow, FastAPI, Streamlit), and GitHub Actions CI (`pytest`, `ruff`, `dbt test`).
- [ ] Download `eco2mix-national-cons-def` and `eco2mix-regional-cons-def` via `/exports/parquet` into `data/raw/` and load into `PostgreSQL`; start the hourly `tr` revision-log collector first.
- [ ] Scaffold `dbt-core` project (`stg_odre_*`, `int_grid_weather_joined`, `mart_grid_features`) with `ts_utc` DST normalization and schema/freshness tests.
- [ ] Implement the 3 zero-ML baselines (`t - 168h`, `prevision_j1` residual, calendar quantile band) + `statsforecast` MSTL logged to MLflow.
- [ ] Replay the 7 Golden Reference Events and verify DST/Assumption Day non-alert behavior and Storm Ciarán/Strike detection.
- [ ] Ship `/health`, `/predict`, `/metrics` in FastAPI + Streamlit/Plotly dashboard, then register the completed repository card in `library/`.

# French Power Grid Analytics Warehouse & Live Forecast/Anomaly Service

> **Revised 2026-12-09:** see [framing-dossier.md](framing-dossier.md) and the [ADRs](adr/README.md) for corrected scope: day-ahead with 48 × 30-min slots, Prefect instead of Airflow, a per-dataset quota, a ~3-month consolidation lag, and no AWS.

**Track**: MLOps (with Analytics Warehouse & Data Engineering)

**Difficulty**: 07/10

---

## Detailed Description

Build an automated, production-grade analytics warehouse, probabilistic forecasting API, and anomaly monitoring service for the French electricity grid. Using live 15-minute national telemetry, hourly regional series across 12 metropolitan regions, and multi-year consolidated historical archives from RTE via Open Data Réseaux Énergies (ODRÉ), the system must ingest continuous grid streams into a tested SQL warehouse, serve calibrated load forecasts and residual alerts through a containerized REST endpoint, and expose an interactive decision dashboard for grid operators.

Unlike static notebook forecasting exercises, real-world energy operations demand strict pipeline engineering: scheduled orchestration with retries, idempotent backfills, experiment tracking, and automated data-quality gates. A forecasting model that looks accurate on a clean historical CSV will fail in production if it ignores how provisional telemetry is revised or how upstream weather and calendar covariates behave in real time.

The **Central Methodological Trap** is **vintage/revision leakage compounded by multi-scale seasonality and French electric-heating thermosensitivity**. First, ODRÉ's real-time feeds emit provisional values that RTE retroactively reconciles roughly one month later in consolidated datasets; training or backtesting on consolidated truth without preserving as-of snapshots silently leaks future revisions. Second, France's steep winter heating gradient (~2.4 GW per °C) layered over intraday, weekly, annual, public-holiday, and Daylight Saving Time (23h/25h) cycles causes naive detectors to mistake an August holiday for a grid outage and flood operators with false alerts during cold snaps or structural demand shifts.

## Exploration Tracks by Difficulty

**Level 1 — Thin End-to-End Slice (National Warehouse, Baselines & Served API)**
* Ingest multi-year consolidated national history via bulk export and schedule incremental 15-minute real-time polling into a local SQL warehouse (`staging`, `intermediate`, and `marts` layers with window-function features and data-quality tests).
* Implement three mandatory zero-ML baselines (weekly `t - 168h` persistence, RTE's own day-ahead `prevision_j1` forecast residual, and calendar-matched empirical quantile bands) alongside a fast statistical baseline tracked in an experiment registry.
* Mitigate Daylight Saving Time (`Europe/Paris` 23h/25h) and provisional-revision traps through canonical UTC storage and explicit as-of timestamps.
* Containerize and serve `/health`, `/predict`, and `/metrics` behind automated CI tests, and replay the pipeline against a curated set of Golden Reference Events (Storm Ciarán, 2023 energy strikes, Dec 2022 cold snap/sobriety shift, COVID-19 lockdown, Assumption Day, DST transitions, and synthetic telemetry dropouts).

**Level 2 — Multi-Region Scale, Weather Covariates & Calibrated Quantiles**
* Scale the warehouse and modeling pipeline from national aggregates to all 12 metropolitan regions, evaluating a global pooled model against per-region fleets.
* Enrich models with Météo-France hourly temperature observations and French statutory public-holiday calendars, enforcing coherent regional-to-national hierarchical reconciliation.
* Produce distribution-free prediction intervals via conformal calibration, enforce idempotent partitioned storage with alert deduplication/cooldown policies, and ship an interactive decision dashboard with regional filters and uncertainty bands.

**Level 3 — Closed-Loop Observability, Vintage Reconciliation & Automated Retraining**
* Implement a human-in-the-loop alert qualification workflow distinguishing true grid/supply anomalies from weather regimes and upstream telemetry glitches.
* Monitor empirical prediction-interval coverage online and segment drift diagnostics to separate weather-driven regime shifts from genuine model degradation.
* Automate a monthly delayed ground-truth reconciliation job joining provisional real-time predictions against consolidated actuals, plus drift-triggered retraining and model-registry promotion gates.

## Data

* [ODRÉ National Real-Time (`eco2mix-national-tr`)](https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-national-tr/) — 15-minute national consumption, generation mix, CO2 intensity, and RTE forecasts; Open Data (`Etalab Open Licence 2.0`), keyless.
* [ODRÉ National Consolidated (`eco2mix-national-cons-def`)](https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-national-cons-def/) — Consolidated and definitive historical national series since 2012; Open Data (`Etalab Open Licence 2.0`), bulk Parquet export.
* [ODRÉ Regional Real-Time (`eco2mix-regional-tr`) & Consolidated (`eco2mix-regional-cons-def`)](https://opendata.reseaux-energies.fr/explore/dataset/eco2mix-regional-tr/) — Hourly/15-minute regional telemetry across 12 metropolitan regions since 2013; Open Data (`Etalab Open Licence 2.0`).
* [Opendatasoft Explore API v2.1 Documentation](https://help.opendatasoft.com/apis/ods-explore-v2/) — Official query (`/records`) and bulk export (`/exports/parquet`) specification.
* [Météo-France Hourly Climatological Observations (`data.gouv.fr`)](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires/) — Department-level hourly weather archives updated daily for the rolling 2-year window; Open Data (`Etalab Open Licence 2.0`), keyless `.csv.gz`.
* [French Public Holidays API (`calendrier.api.gouv.fr`)](https://calendrier.api.gouv.fr/jours-feries/metropole.json) — Official statutory holidays for metropolitan France; Open Data (`Etalab Open Licence 2.0`), keyless.

Note: ODRÉ enforces a fair-use quota of 50,000 API calls per month. Polling national data every 15 minutes (96 calls per day) and batched regional data hourly (24 calls per day) consumes 3,720 calls per month (7.44% of the monthly quota), whereas a naive 1-second tight loop exhausts the cap in under 14 hours. Additionally, `/records` caps `offset` pagination at 10,000 rows, so multi-year backfills (490,000+ national rows and 2.94M+ regional rows) must use `/exports/parquet`.

---

## Bibliography

* [Forecasting: Principles and Practice (3rd ed., FPP3)](https://otexts.com/fpp3/) : Open-access textbook covering MSTL multi-seasonal decomposition, hierarchical reconciliation, and probabilistic forecast evaluation.
* [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170) : Open-access paper introducing online conformal interval calibration under non-stationary regime shifts.
* [HierarchicalForecast: A Reference Framework for Hierarchical Forecasting](https://arxiv.org/abs/2207.03517) : Open-access paper detailing MinT and coherent regional-to-national reconciliation.
* [N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting](https://arxiv.org/abs/2201.12886) : Open-access deep-learning forecasting benchmark for multi-horizon series.
* [How We Structure Our dbt Projects](https://docs.getdbt.com/best-practices/how-we-structure/1-guide-overview) : Open-access production guide for staging, intermediate, and marts SQL warehouse architecture.
* [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) : Open-access engineering guide on baseline-first iteration and preventing training-serving skew.
* [Nixtla/statsforecast](https://github.com/Nixtla/statsforecast) : Actively maintained statistical forecasting library for MSTL and seasonal baselines (Apache-2.0 license).
* [scikit-learn-contrib/MAPIE](https://github.com/scikit-learn-contrib/MAPIE) : Actively maintained conformal prediction library for distribution-free uncertainty intervals (BSD-3-Clause license).
* [apache/airflow](https://github.com/apache/airflow) & [dbt-labs/dbt-core](https://github.com/dbt-labs/dbt-core) : Actively maintained orchestration and SQL warehouse transformation engines (Apache-2.0 license).

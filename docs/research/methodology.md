# Methodology & Progressive Scoping: French Power Grid Analytics Warehouse & Live Forecast/Anomaly Service

- **Track**: MLOps (with Analytics Warehouse & Data Engineering)
- **Difficulty**: 07/10

## Central Methodological Trap

**Vintage/revision leakage compounded by multi-scale seasonality and French electric-heating thermosensitivity.**

A naive forecasting or anomaly-detection pipeline fails on French electricity grid data for two coupled reasons:
1. **Provisional-to-Consolidated Vintage Leakage:** ODRÉ's real-time streams (`eco2mix-national-tr`, `eco2mix-regional-tr`) publish provisional telemetry that RTE retroactively revises roughly one month later (and finalizes annually) in `eco2mix-national-cons-def` / `eco2mix-regional-cons-def`. Training or backtesting on consolidated actuals and realized weather—without preserving `as_of_timestamp` vintage snapshots—silently leaks future revisions and overstates live production accuracy.
2. **Multi-Scale Seasonality & Thermosensitivity Non-Stationarity:** France's high share of residential electric heating creates a steep winter temperature gradient (~2.4 GW per °C below 15°C) layered atop 15-minute intraday, weekly, annual, public-holiday, and Daylight Saving Time (23h/25h) cycles. Naive rolling-window or static-threshold detectors either treat an August public holiday as a grid collapse or flood operators with weeks of false alerts during winter cold snaps and structural sobriety shifts.

## Mandatory Zero-ML Baselines

Every statistical or machine-learning model must prove incremental operational value against three deterministic, parameter-free baselines:

1. **Baseline 1 (`seasonal_persistence_168h`):** Same 15-minute slot one week earlier (`y_hat(t) = y(t - 672 steps)`), paired with a rolling Median Absolute Deviation (MAD) residual band for anomaly flagging.
2. **Baseline 2 (`rte_provider_forecast_residual`):** Direct residual against RTE's own published day-ahead forecast (`r(t) = consommation(t) - prevision_j1(t)` and intraday `prevision_j(t)`), establishing the real-world operational benchmark for point accuracy (MAE/RMSE) and residual alerting.
3. **Baseline 3 (`calendar_quantile_band`):** Deterministic empirical 5th–95th percentile band conditioned on `(month, day_type in {weekday, weekend, public_holiday}, slot_of_day)` computed over the trailing 3 years in SQL.

## Golden Reference Events

All pipelines must be replayed against these 7 curated real-world French grid events and operational edge cases:

| Event / Regime | Date / Window | Expected Ground-Truth Behavior | Why It Tests the Trap |
| :--- | :--- | :--- | :--- |
| **Storm Ciarán** | `2023-11-01` to `2023-11-03` | **True Positive (Regional Outage & Wind Spike):** ~1.2M households disconnected in Brittany/Normandy; wind generation spikes to ~15.9 GW. | Tests whether regional-to-national hierarchical reconciliation isolates localized load loss masked in national aggregates. |
| **Pension-Reform Energy Strikes** | `2023-03-07` to `2023-03-23` | **True Positive (Supply-Mix Anomaly):** Targeted ~3.3 GW (~5%) generation drops across nuclear/hydro/thermal with net-import shift. | Tests multi-variate generation-mix residual detection rather than load-only monitoring. |
| **Dec 2022 Cold Snap & Sobriety Shift** | `2022-12-01` to `2022-12-20` | **Regime Shift / Hard Confounder:** −8.5% to −9% structural demand drop + 2.5 GW midday water-heater shift despite winter cold. | Tests separating structural demand regime shifts from sensor faults or model collapse. |
| **COVID-19 Lockdown Onset** | `2020-03-17` to `2020-04-15` | **True Positive (Structural Break):** ~15–20% weekday consumption drop and flattened morning ramp. | Tests adaptive interval widening (ACI) and retraining triggers under abrupt distribution shift. |
| **Assumption Day Summer Trough** | `2024-08-15` | **Hard Negative (No Alert):** Lowest annual weekday/holiday load; must not trigger outage alerts. | Tests public-holiday calendar joins (`calendrier.api.gouv.fr`) and summer seasonality. |
| **Spring & Autumn DST Transitions** | `2024-03-31` (23h) & `2024-10-27` (25h) | **Hard Negative (Zero Crashes / Zero Spikes):** Clean UTC primary keys without duplicate-row failures or false residual spikes. | Tests `Europe/Paris` civil-time vs. `ts_utc` warehouse normalization. |
| **Synthetic Telemetry Flatline / Dropout** | Controlled fault replay | **True Positive (DQ / Freshness Alert):** Identical repeated values or missing 15-min slots trigger pipeline DQ alert, not `/predict` garbage. | Tests `dbt` freshness/uniqueness gates and upstream telemetry health monitoring. |

## Progressive Exploration Tracks

### Level 1 — Thin End-to-End Slice (National Warehouse + Baselines + Served API)
- Backfill `eco2mix-national-cons-def` via `/exports/parquet` and schedule incremental 15-minute `eco2mix-national-tr` polling via `Apache Airflow` (respecting the `3,720/50,000` steady-state quota ceiling).
- Build `dbt-core` `staging -> intermediate -> marts` SQL models in `DuckDB`/`PostgreSQL` with `ts_utc` DST normalization, analytical window-function lag features, and automated schema/freshness tests.
- Benchmark the 3 zero-ML baselines plus a `statsforecast` MSTL model logged in `MLflow`; deploy a Dockerized `FastAPI` service (`/health`, `/predict`, `/metrics`) with GitHub Actions CI (`pytest`, `dbt test`, container build) and replay the 7 Golden Reference Events.

### Level 2 — Multi-Region Scale, Weather Covariates & Calibrated Quantiles
- Expand ingestion to `eco2mix-regional-tr` / `eco2mix-regional-cons-def` (12 metropolitan regions), Météo-France hourly temperature (`data.gouv.fr`), and Etalab public holidays.
- Compare a global pooled `LightGBM` quantile model against per-region models; apply `Nixtla/hierarchicalforecast` (MinT) so regional predictions reconcile coherently with national totals.
- Wrap point forecasts with `MAPIE` conformal prediction intervals, enforce idempotent partitioned storage with `as_of_timestamp` vintage snapshots, implement an alert cooldown/deduplication policy, and ship an interactive `Streamlit`/`Plotly` decision dashboard.

### Level 3 — Closed-Loop Observability, Vintage Reconciliation & Automated Retraining
- Run a monthly delayed ground-truth reconciliation DAG joining provisional `tr` predictions against consolidated `cons-def` actuals to measure vintage revision bias.
- Track empirical 90% interval coverage online via Adaptive Conformal Inference (ACI) and configure segmented `Evidently` monitoring to distinguish weather-driven regime shifts from true model degradation.
- Add a human-in-the-loop alert qualification log (`true_outage`, `weather_regime`, `upstream_data_glitch`), wire drift-triggered `MLflow` Model Registry promotion gates (Staging -> Production), and document optional AWS ECS Fargate container deployment.

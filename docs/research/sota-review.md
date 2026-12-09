# SOTA & Open-Access Reference Review: French Power Grid Analytics Warehouse & Live Forecast/Anomaly Service

## 4-Pillar Open-Access Bibliography

| Pillar | Reference | Access & License | Repo Health | Why It Matters |
| :--- | :--- | :--- | :--- | :--- |
| Foundational | [Forecasting: Principles and Practice (3rd ed., FPP3)](https://otexts.com/fpp3/) — Hyndman & Athanasopoulos | `OPEN_ACCESS` | N/A | Canonical open textbook for multi-seasonal decomposition (MSTL), hierarchical reconciliation (Ch. 11), and probabilistic interval scoring (Ch. 5). |
| SOTA Paper | [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170) — Gibbs & Candès (2021) | `OPEN_ACCESS` | N/A | Distribution-free online calibration of prediction intervals under non-exchangeable grid regime shifts (cold snaps, sobriety shifts). |
| SOTA Paper | [HierarchicalForecast: A Reference Framework for Hierarchical Forecasting](https://arxiv.org/abs/2207.03517) — Olivares et al. (2022) | `OPEN_ACCESS` | N/A | Coherent bottom-up and MinT trace-minimization reconciliation ensuring 12 regional load forecasts sum to the national total. |
| SOTA Paper | [N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting](https://arxiv.org/abs/2201.12886) — Challu et al. (2022) | `OPEN_ACCESS` | N/A | Fast multi-rate hierarchical neural forecaster serving as a Level 2/3 deep-learning benchmark against tabular/statistical baselines. |
| SOTA Paper | [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) — Lim et al. (2021) | `OPEN_ACCESS` | N/A | Attention-based quantile forecasting architecture handling known future covariates (calendar, weather forecasts) with variable importance. |
| Production Guide | [How We Structure Our dbt Projects](https://docs.getdbt.com/best-practices/how-we-structure/1-guide-overview) — dbt Labs | `OPEN_ACCESS` | N/A | Warehouse modeling standard separating `staging`, `intermediate`, and `marts` layers with automated SQL schema and freshness tests. |
| Production Guide | [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml) — Google | `OPEN_ACCESS` | N/A | Operational discipline for shipping simple baselines first, preventing training-serving skew, and measuring live prediction quality. |
| Production Guide | [Evidently AI ML Monitoring & Drift Guide](https://docs.evidentlyai.com/) — Evidently AI | `OPEN_ACCESS` | N/A | Practical separation of input covariate drift (weather extremes) from target/residual degradation in production monitoring. |
| Active OSS | [`apache/airflow`](https://github.com/apache/airflow) | `OSS (Apache-2.0)` | `ACTIVE` | Scheduled DAG orchestration for 15-min/hourly ingestion, bulk backfills, retries, and delayed truth reconciliation. |
| Active OSS | [`dbt-labs/dbt-core`](https://github.com/dbt-labs/dbt-core) | `OSS (Apache-2.0)` | `ACTIVE` | SQL-first warehouse transformations, window-function feature engineering, lineage documentation, and data-quality assertions. |
| Active OSS | [`duckdb/duckdb`](https://github.com/duckdb/duckdb) & [`postgres/postgres`](https://github.com/postgres/postgres) | `OSS (MIT)` / `OSS (PostgreSQL)` | `ACTIVE` | Zero-cost local OLAP/OLTP warehouse engines using ANSI SQL that ports 1:1 to cloud warehouses such as Snowflake. |
| Active OSS | [`mlflow/mlflow`](https://github.com/mlflow/mlflow) | `OSS (Apache-2.0)` | `ACTIVE` | Reproducible experiment tracking, metric/artifact logging, and model registry staging-to-production promotion. |
| Active OSS | [`fastapi/fastapi`](https://github.com/fastapi/fastapi) | `OSS (MIT)` | `ACTIVE` | Typed, containerized REST inference API (`/health`, `/predict`, `/metrics`) with Pydantic input/output validation. |
| Active OSS | [`Nixtla/statsforecast`](https://github.com/Nixtla/statsforecast) | `OSS (Apache-2.0)` | `ACTIVE` | High-throughput statistical baselines (`SeasonalNaive`, `MSTL`, `AutoETS`) for Level 1 benchmarking. |
| Active OSS | [`Nixtla/hierarchicalforecast`](https://github.com/Nixtla/hierarchicalforecast) | `OSS (MIT)` | `ACTIVE` | Coherent regional-to-national forecast reconciliation (`BottomUp`, `MinTrace`) at Level 2. |
| Active OSS | [`microsoft/LightGBM`](https://github.com/microsoft/LightGBM) | `OSS (MIT)` | `ACTIVE` | Fast tabular quantile regression (`alpha` pinball loss) incorporating temperature lags, heating-degree-days, and calendar features. |
| Active OSS | [`scikit-learn-contrib/MAPIE`](https://github.com/scikit-learn-contrib/MAPIE) | `OSS (BSD-3-Clause)` | `ACTIVE` | Conformal prediction intervals (`EnbPI`, `ACI`) providing distribution-free empirical coverage guarantees. |
| Active OSS | [`evidentlyai/evidently`](https://github.com/evidentlyai/evidently) | `OSS (Apache-2.0)` | `ACTIVE` | Automated drift, residual, and segmented data-quality reports for Level 3 observability. |
| Active OSS | [`streamlit/streamlit`](https://github.com/streamlit/streamlit) & [`plotly/plotly.py`](https://github.com/plotly/plotly.py) | `OSS (Apache-2.0)` / `OSS (MIT)` | `ACTIVE` | Interactive decision dashboard displaying national/regional forecasts, calibrated uncertainty bands, and anomaly logs. |
| Legacy Watchlist | [`linkedin/luminol`](https://github.com/linkedin/luminol) | `OSS (Apache-2.0)` | `LEGACY_UNMAINTAINED` | Flagged as legacy unmaintained anomaly library; replaced by `Nixtla/statsforecast` + `evidentlyai/evidently`. |
| Legacy Watchlist | [`facebookresearch/Kats`](https://github.com/facebookresearch/Kats) | `OSS (MIT)` | `LEGACY_UNMAINTAINED` | Flagged as legacy unmaintained time-series toolkit; replaced by `Nixtla/statsforecast` + `microsoft/LightGBM` + `scikit-learn-contrib/MAPIE`. |

## Complexity vs. Operational ROI

| Approach | Data & Compute Needs | Interpretability | Level-1 Fit | Key Limitation |
| :--- | :--- | :--- | :--- | :--- |
| Zero-ML Baseline (`t - 168h` lag, RTE `prevision_j1` residual) | Minimal (CPU, SQL-only) | High | **Mandatory** | Cannot adapt to sudden temperature swings or calibrate multi-quantile uncertainty bands independently. |
| Classical Statistical (`MSTL` / `AutoETS` via `statsforecast`) | Low (CPU, seconds) | High | **Recommended** | Univariate formulations miss nonlinear French electric-heating thermosensitivity without exogenous regressors. |
| Tabular Quantile + Conformal (`LightGBM` + `MAPIE` + `MinT`) | Low-Moderate (CPU) | High (SHAP + pinball) | **Level 2 Core** | Requires clean lag/calendar/weather feature engineering and vintage-safe joins in `dbt`. |
| Deep Learning SOTA (`N-HiTS` / `TFT`) | High (GPU preferred) | Low-Moderate | **Level 2/3 Benchmark** | Higher training/retraining cost and operational complexity; justified only if it beats LightGBM + MinT on out-of-time pinball loss. |

# Architecture Decision Records

These decisions were settled on 2026-12-09, in a design review that checked the live ODRÉ,
data.gouv.fr and Open-Meteo APIs. Where they conflict with `docs/framing-dossier.md` or
`docs/project-brief.md`, **the ADRs win**.

| ADR | Decision |
|---|---|
| [0001](0001-snapshot-provisional-data.md) | Snapshot provisional `tr` data into an append-only revision log, from weekend 1 |
| [0002](0002-day-ahead-30min-grain.md) | Day-ahead forecast issued at D-1 12:00 Paris, 48 half-hour slots |
| [0003](0003-warehouse-and-orchestration.md) | Postgres + dbt-postgres; Prefect locally; GitHub Actions always-on; one shared CLI |
| [0004](0004-leakage-policy.md) | Weather and revision leakage: two evaluation tracks, inputs limited to what's known at issue time |
| [0005](0005-success-bar-and-alerting.md) | Success bar against RTE; alert rule (amended: severity >= 1), cooldown, DQ blocking, labelling |
| [0006](0006-zero-card-hosting.md) | No credit card: GitHub Actions + Hugging Face Hub and a Space; no AWS |
| [0007](0007-level1-models-and-promotion.md) | Level 1 models (MSTL + holidays), rolling relative bands, model-card promotion, golden replays |
| [0008](0008-weather-covariates.md) | Weather: one station per region, population-weighted France; honest forecast = nearest archived lead to what D-1 00 UTC can give |
| [0009](0009-lightgbm-quantile-models.md) | LightGBM quantile models, scale-free target, one global model for 12 regions + France; 0.88 × RTE MAE with honest weather, bands not yet calibrated |
| [0010](0010-calibration-reconciliation-serving.md) | Rolling CQR bands per region, WLS reconciliation (France = sum of regions), LightGBM served live from the Hub archive; 0.87 × RTE MAE, 88% coverage |
| [0011](0011-regional-alerting-and-golden-replays.md) | Hourly `gridcast alert` on 13 series, alerts grouped into incidents (3.2/30 days on the backtest), golden replays of the served LightGBM incl. Storm Ciarán |
| [0012](0012-public-dashboard-space.md) | Public dashboard on an HF Space: reads the Hub only, live-track scores. Amended: a static page rebuilt hourly (Docker Spaces need a paid plan); the Streamlit app with the backtest on Streamlit Community Cloud |
| [0013](0013-alert-labels-and-band-tracking.md) | One GitHub Issue per alert incident, verdict labels synced to the Hub for precision; online quantile tracking of the served band (η 0.02) |
| [0014](0014-nuclear-supply-detector.md) | Per-fuel z-scores cannot separate the 2023 strikes; a weekday nuclear shortfall model (availability + residual demand) flags them at 2.7 incidents/year |
| [0015](0015-drift-by-regime-and-promotion-gate.md) | Weekly drift by weather regime and season (novelty, within-regime error ratio; Evidently dropped), shadow track + promotion gate (28 days, pinball, coverage band) |
| [0016](0016-tr-vs-consolidated-reconciliation.md) | Monthly reconciliation of tr with consolidated data: revisions, scores on tr vs consolidated, alerts that vanish |
| [0017](0017-retrain-with-morning-load-and-weather-features.md) | Retrain on 23 features (D-1 morning load, heating degrees, wind, sun, earlier temperatures): 879 MW, 0.68 × RTE MAE on the same backtest; a partial live morning is completed with D-8's shape; on the shadow track until the gate |

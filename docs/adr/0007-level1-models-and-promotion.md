# ADR-0007: Level 1 models, bands, promotion and golden replays

**Status:** accepted (2026-12-10)

## Forecaster
- **MSTL** (daily 48 + weekly 336 seasonality) with a **naive trend**, refit at every issue
  on the trailing **8 weeks**. On a 39-day 2025 spot check, naive trend gave 1.61 GW MAE
  against 1.84 GW for AutoETS at the same cost: the STL decomposition dominates, about 3 s
  per fit.
- Models work on a **local wall-clock grid**, not UTC: demand follows Paris clock time. The
  spring DST day forecasts 46 slots; the autumn day forecasts the 48 labels eCO2mix
  publishes, with 02:00-02:30 mapped to the CET pass.
- **Public holidays** are cleaned out of the training history (same slot one week earlier),
  and a Monday-Saturday holiday is reshaped 80% of the way towards a Sunday profile. Over
  96 holidays since 2015, holiday load was 0.889 x the same weekday a week earlier, while
  Sunday was 0.861 x. This took 1 May 2025 from 7.0 to 1.0 GW MAE and 14 July 2025 from
  4.3 to 0.9 GW. Christmas and bridge days are not modelled (Level 2 features).
- Baselines: `t-168h` persistence (same local slot a week earlier), the calendar band from
  `mart_baselines`, and RTE `prevision_j1` as the reference.

## Bands: rolling split conformal on relative errors
MSTL's own intervals with a naive trend covered 62% instead of 90%, so every refit model is
banded the same way: the 5%/95% quantiles of its relative errors (y - q50) / q50 over the
28 days ending D-2 (D-1 is incomplete at issue time). Relative, because national load
nearly doubles from summer to winter. The live issuer freezes the last 28 days of the
backtest into the model card; online recalibration (ACI) is Level 3.

## Backtest result (historical track, 2024-01-01 .. 2026-08-31, 974 days)
| Model | MAE | MAPE | Pinball | 90% coverage | MAE / RTE |
|---|---|---|---|---|---|
| RTE `prevision_j1` | 1,363 MW | 2.73% | - | - | 1.00 |
| **MSTL** | **1,535 MW** | **2.93%** | **420 MW** | **87.6%** | **1.13** |
| Calendar band | 3,070 MW | 5.86% | 799 MW | 83.8% | 2.25 |
| Persistence t-168h | 3,292 MW | 6.15% | 908 MW | 82.4% | 2.42 |

This track feeds consolidated values right up to the issue time, so it is optimistic. A
perturbation test (every value at or after the issue time set to 1e6) leaves all forecasts
unchanged, so the edge over persistence is not leakage. The Level 2 honest track (2024+,
forecast weather) is the one held to the 15% / 87-93% bar.

The first production card (`mstl-20261209T232958Z`) comes from a rerun through
2026-12-08, whose last weeks use `tr` values: 1,073 days, MAE 1,523 MW (1.17 x RTE), 87.3%
coverage. Its band, fitted on 2026-11-11..2026-12-08, is [-5.6%, +9.2%]: wider and
skewed upwards in winter, against [-4.2%, +5.2%] from August.

## Promotion: the model card
MSTL is refit at every issue, so what gets promoted is a **recipe plus calibration**, not
a weights file: `models/production/model.json` (model, params, band, backtest metrics).
Promotion is a reviewed git change: `gridcast export-model --local-path
models/production/model.json` writes the backtest champion (lowest pinball among models
that can run live), a commit lands it on `main`, and `promote.yml` pushes it to the HF
model repo and moves the `production` tag. MLflow keeps every backtest run (one run per
model, tagged with track, weather type and `champion`); the HF tag is the deployment
pointer. Only GitHub Actions holds a Hub write token, which is why promotion goes through
a workflow.

## Daily issuance
`issue.yml` runs after D-1 12:00 Paris and forecasts D from the `tr` revision log **as
known at the issue time**, not at run time, so a late cron run stays honest; it refuses to
run before the issue time and fails on stale inputs (> 6 h). Output:
`forecasts/date=D/<version>__<issued>.parquet` on the Hub. The first forecast that can be
issued honestly is for 2026-12-11: the archive starts at 16:08 UTC on 2026-12-09, after
the issue time for 2026-12-10.

## Golden replays (national)
Each replay rebuilds the issue exactly: MSTL on the history before D-1 12:00, banded from
its own previous 28 days, then the alert rule. Fixtures are cut from the warehouse
(`gridcast golden --build`) and committed, so CI runs them without Postgres. Expectations
were checked against the data first:

| Event | Expectation | Data finding |
|---|---|---|
| Spring DST 2026-03-29 | 46 slots, no load alert | as planned |
| Autumn DST 2025-10-26 | 48 slots, **at most 1** load alert | evening lighting moves an hour earlier on the clock; 18:00 is under-forecast by 3.7 GW. A model with no daylight features misses it; Level 2 |
| Assumption 2025-08-15 (Friday) | no load alert | passes only with the holiday handling above |
| COVID lockdown 2020-03-17 | **known miss**, slot count only | not paged on 17, 18 or 19 March: the drop was about 8% (MAE 4.7 GW vs 1.5 GW usual) inside a +-7% winter band, so never one band width beyond it. The cost of the severity floor (ADR-0005 amendment); Level 2 must catch it with narrower, weather-aware bands |
| Cold onset 2025-11-18 | >= 1 load alert | added: the planned flat-line base day turned out to be a real cold onset (daily mean 45 -> 54 -> 61 GW) |
| Cold snap 2022-12-12 | no load alert | persistent cold is already in the inputs by D-1 noon; the plan's guess of an alert was wrong |
| Synthetic flat line | DQ alert, no load alert | moved to a calm day (2025-10-14) |

## L1 exit gate (status on 2026-12-10)
- CI green: yes (pytest incl. golden replays, dbt build, Docker build and smoke test).
- MSTL beats `t-168h`: yes, 1,535 vs 3,292 MW MAE.
- DST and Assumption Day replays raise zero alerts: spring DST and Assumption yes; autumn
  DST raises 1 (above).
- Collector has run >= 2 weeks: not yet (started 2026-12-09); GitHub's hourly schedule had
  not fired by 21:31 UTC on day one.

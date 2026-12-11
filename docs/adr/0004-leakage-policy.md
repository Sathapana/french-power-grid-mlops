# ADR-0004: Leakage policy for weather and revisions

**Status:** accepted (2026-12-09)

## Context
- **Revisions:** before the collector's first run (ADR-0001), no provisional vintages exist.
  History is consolidated only.
- **Weather:** observed temperatures (Météo-France hourly, 2020+ in the `previous-2020-2024`
  files) are not available at D-1 12:00.
  - The only free source of weather forecasts *as issued* is the Open-Meteo **Previous Runs
    API**: 1-day lead (`_previous_day1`), from 2024-01 for most models, non-commercial,
    CC BY 4.0.
  - Open-Meteo's "Historical Forecast" API is stitched from the first hours of each run, so it
    is effectively an analysis and leaks.

**Amended 2026-12-11:** [ADR-0008](0008-weather-covariates.md) fixes which forecast lead
each slot uses (the nearer of 1 and 2 days to the lead D-1 00 UTC can give) and adds live
forecast snapshots.

## Decision
1. **Availability rule:** features for day D use only data known at **D-1 12:00 Paris**.
   That means lags of at least about 36 h for consumption, and no realised weather when
   serving.
2. **Two evaluation tracks**, and every result carries its track label:
   - *historical*: backtests on `cons-def`, labelled **"consolidated inputs (optimistic)"**;
   - *live shadow*: forecasts issued daily from the revision log, scored once actuals arrive.
3. **Weather:** train on observations (long history). Serve live forecasts, and run the honest
   2024+ backtest, on Open-Meteo 1-day-lead forecasts. Golden events before 2024 (COVID
   2020, Dec 2022, 2023 events) are replayed with observed weather and labelled
   **"oracle weather"**.
4. **Measuring the gaps:** the monthly reconciliation (L3) measures revision MAE and the bias
   between the two tracks once `cons-def` covers the snapshot period, about 3 months after
   collection starts. Adding noise drawn from the measured revision distribution to the
   historical backtest is a Level 3 stretch.

## Consequences
- The headline numbers come from the honest track, so they look worse than the historical
  backtest. That gap is the trap the project is meant to expose, and it is reported, not
  hidden.

## Implementation notes (weekend 2)
- **`as_of(relation, t0)`** (`dbt/macros/as_of.sql`) returns, for each key, the version
  with the latest `known_from_utc <= t0`. It has a hand-built unit test
  (`assert_as_of_semantics`) and a no-leak/no-stale test on real revisions
  (`assert_as_of_no_leakage`).
- **`known_from_utc` for cons-def is an assumption.** RTE doesn't timestamp releases, so a
  month counts as known from its first day plus `var('cons_def_known_after_months')` = 4
  (the observed lag is about 3). It only affects as-of reconstructions.
- **Availability at issue time:** `mart_grid_features` carries `issue_at_utc` (D-1 12:00
  Paris), and `assert_features_available_at_issue` guards every input.
- **`prevision_j1`** is kept for baseline comparison only, never as a model input. Its
  publication time relative to our noon issue isn't documented.
- **Revisions are real:** 28, then 23, national `tr` rows were revised within hours on
  2026-12-09.

# ADR-0017: Retrain LightGBM with D-1 morning load and 5 weather features

**Status:** accepted (2026-12-12). The candidate is on the shadow track; promotion waits for
the gate (ADR-0015).

## Context
Commit 80c33ac added 6 features to `features.FEATURES` (17 → 23):

| Feature | What it is |
|---|---|
| `load_d1_morning_r` | Mean load of the issue day's morning (00:00–11:30 Paris), over the 9-day scale |
| `hdd` | Heating degree-hours, max(15 − temp, 0) |
| `temp_d1_morning` | Observed temperature of the issue day's early morning (00:00–06:30 Paris) |
| `temp_mean_d3` | Daily mean temperature 3 days before |
| `wind_ms` | Wind speed (observed for training, forecast at issue) |
| `solar_elev_sin` | Sine of the solar elevation at central France |

It also moved `temp_lag_168h` and the load lags to Paris wall-clock time. Before, they were
168 h in UTC, which differs in the week after each DST change.

The served card lists its own 17 features, so none of this reached production. Production
only saw the `temp_lag_168h` change, in the 8 days after each DST change.

## Decision
Retrain the champion (`lgbm_wls_cqr`) on all 23 features and ship it as the **challenger**
(`models/challenger/`, version `lgbm_wls_cqr-20261210-20261212T220758Z`). It is issued
daily next to production. Promotion to `models/production/` goes through the gate once
there are 28 shadow days.

## Evidence

### Backtest
The backtest config is identical to production's (`20261211T202638Z`):
- scored 2024-02-01 .. 2026-11-30 (1,018 days);
- refit every 3 months on data from 2021, 400 rounds;
- honest forecast weather, WLS reconciliation, 56-day CQR window.

France:

| Model | MAE 17 → 23 features | Pinball | Coverage 90% | Winkler |
|---|---|---|---|---|
| **lgbm_wls_cqr (served)** | **1,115 → 879 MW (−21%)** | 300 → 240 | 0.882 → 0.885 | 6,879 → 5,639 |
| lgbm_global_cqr | 1,135 → 928 (−18%) | 299 → 245 | 0.883 → 0.883 | 6,564 → 5,413 |
| lgbm_national | 1,155 → 984 (−15%) | 330 → 287 | 0.692 → 0.695 | 8,277 → 7,404 |
| RTE D-1 | 1,284 | — | — | — |

- **Against RTE:** 0.68 × RTE's MAE, from 0.87.
- **Regions:** every region improves by 11–17%, and each band covers 88.2–89.3%.
- **Feature importance:** `load_d1_morning_r` is the third most important feature, after the
  week-ago and 2-day-ago load.
- **Not separated:** this run doesn't split the 6 features from the Paris-time lags. Both
  ship together.

### No leakage
`load_d1_morning_mw` was checked over 645,138 mart rows:
- it equals the mean of slots 0–23 of the day *before* the target, exactly;
- it never equals the target day's own morning.

The issue day's morning is known when the forecast is issued, at 12:00 Paris.

### Live inputs
An issue for 13 December with as-of data (the inputs known at 11:00 UTC) gave:
- 624 rows and no missing feature;
- all 6 new features in their training ranges;
- France q50 averaging 54,968 MW, against production's 54,928 MW.

## The morning is partial at issue time
**The gap:** the issue uses the data known at 11:00 UTC. In winter that is 10:30 Paris, plus
publication delay, so the last 2–5 quarter-hours of the morning are never there. The mart,
and so training and the backtest, always has the whole morning. For 13 December, the plain
mean of the known slots was 56,843 MW against 57,352 MW for the full morning (−0.9%).

**The fix:** `live_features._d1_morning_load` completes a partial morning with the shape of
D-8 (the same weekday, a week earlier, complete):

`mean(known) × mean(D-8 morning) / mean(D-8 at the same Paris times)`

- A complete morning gives exactly the mart's value, DST mornings included (22 and 26 slots).
- No morning slot known: D-8's morning.
- Tests cover the complete, partial and missing cases and both DST days.
- The rows of the live rebuild still match the mart (`pytest -m warehouse`).

**Still optimistic:** the backtest saw the whole morning. The shadow track measures what
the completion costs.

## Consequences
**Shadow track:**
- The challenger is issued from the first issue after the push.
- The gate needs at least 28 days with actuals on both tracks. The earliest promotion is
  around 12 January 2027, by moving the card to `models/production/`.
- `skip_gate` is for emergency rollbacks only.

**What changes when it is promoted:**
- **Drift:** `reference.parquet` is the new backtest's, so drift checks compare against the
  23-feature model.
- **Alerts:** the alert rule and its band tracking work unchanged, on narrower bands.

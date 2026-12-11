# ADR-0010: Conformal bands, WLS reconciliation, and serving LightGBM live

**Status:** accepted (2026-12-11). Level 2, weekend 6.

## Context
ADR-0009 left two gaps. The raw LightGBM quantiles covered only 75% of France's slots instead
of 90%, and France was forecast separately from the 12 regions, so the two did not add up.
The daily issuer still used the Level 1 MSTL card. It runs in GitHub Actions, with the Hub
archive but no warehouse.

## Decision

### 1. Pipeline: base → reconcile → conformalize
1. `lgbm_global` predicts q05/q50/q95 for all 13 series.
2. **Reconciliation** (`models/reconcile.py`) makes the medians coherent: France = the sum of
   the regions. It projects them with `S P`, where `P = (S'W⁻¹S)⁻¹ S'W⁻¹`. q05 and q95 move
   by the same amount as q50.
3. **CQR** (`models/conformal.py`) widens or narrows each region's interval by the 95%
   quantile of its own recent misses on each side, measured relative to q50:
   - `s_lo = (q05 - y)/q50`
   - `s_hi = (y - q95)/q50`
   - the finite-sample level is `ceil((n+1)·0.95)/n`.

Both steps fit on a rolling window of out-of-sample errors from days D-1-56 .. D-2. Day D-1
is excluded because its actuals are incomplete at the issue time.

We implemented both steps directly instead of using MAPIE or `hierarchicalforecast`, as the
plan had suggested:
- MAPIE has no rolling-by-date calibration.
- `hierarchicalforecast` needs in-sample fitted values, which a quarterly-refit backtest does
  not produce.
- For two levels, each step is about 30 lines of NumPy. Unit tests check coherence, finite
  coverage and that the target day is never read.

### 2. WLS, not MinT-shrink
On the same backtest points (1 Feb 2024 – 30 Nov 2026, about 1,018 days scored after the 58-day warm-up):

| France | MAE | Coverage before CQR |
|---|---|---|
| base `lgbm_global` | 1,139 MW | 0.75 |
| OLS | 1,130 MW | 0.75 |
| **WLS** (error variances) | **1,115 MW** | 0.73 |
| MinT-shrink, 28-day window | 1,130 MW | 0.73 |
| MinT-shrink, 91-day window | 1,118 MW | — |

- WLS is best for France and for the sum of the regional MAEs.
- WLS is insensitive to the window length (28, 56 and 91 days all give 1,115 MW).
- MinT-shrink needs about 90 days before its 13×13 covariance is stable. With a short
  window it is worse than WLS.

The actuals themselves are coherent: the regions sum to France with a median gap of 0 MW.

### 3. Results (backtest `20261211T202638Z`, France, 48,849 common slots)

| Model | MAE | × RTE | Pinball | 90% coverage | Winkler |
|---|---|---|---|---|---|
| **`lgbm_wls_cqr`** (served) | **1,115** | **0.869** | 300.5 | **0.882** | 6,879 |
| `lgbm_global_cqr` | 1,135 | 0.884 | 298.5 | 0.883 | 6,564 |
| `lgbm_global` (raw) | 1,135 | 0.884 | 310.5 | 0.751 | 7,280 |
| RTE day-ahead | 1,284 | 1.000 | — | — | — |
| MSTL (Level 1) | 1,455 | 1.133 | 397.9 | 0.872 | 9,326 |

- **Regions:** with the served model, every region's coverage is between 0.879 and 0.891
  (raw quantiles: 0.77–0.88). Regional MAPE is 2.8–5.2%.
- **Coverage by period** (France):

  | Period | Coverage |
  |---|---|
  | Summer | 0.90 |
  | Winter | 0.86 |
  | Holidays | 0.84 |
  | Christmas week | 0.78 |

  The rolling window lags sudden regime changes. Online recalibration (ACI) is Level 3.
- **Champion rule** (`gbm_backtest.choose_champion`): the lowest pinball among models that
  meet the product requirements, namely coherent and with France coverage within 0.87–0.93.
  - `lgbm_global_cqr` has a 0.7% lower pinball but is not coherent.
  - Reconciliation shifts the interval along with the median, so the served intervals are
    about 5% wider (Winkler 6,879 vs 6,564).
- **Level 2 exit bar, France:** met. MAE is ≤ 1.15 × RTE (0.87) and coverage is in 0.87–0.93
  (0.88). This is the historical load track with honest weather.

### 4. Serving (`issue.py`, `live_features.py`)
The issuer rebuilds `mart_grid_features` rows for D in pandas from what the Hub held at t0.

- **Load:**
  - the national and regional `tr` revision logs, keeping for each key the latest row
    ingested at or before t0;
  - lags of 48 h, 168 h and 336 h, and the D-9..D-2 scale, computed with the dbt rules
    (point-in-time lookups and an inclusive time-range mean).
- **Temperature:**
  - observations come from the Météo-France latest-period files, cut at t0. That is about
    110 MB a day for the 12 departments, refreshed around 06:45 UTC.
  - the forecast is the newest Open-Meteo snapshot stamped at or before t0, at most 36 h
    old. The hourly collector writes these snapshots. With no snapshot, the issue is
    refused.
  - Training also used Météo-France observations, so train and serve inputs come from the
    same source.
- **Parity check:** `tests/test_live_features.py` rebuilds three dates from warehouse inputs
  and asserts the result matches the dbt mart, feature for feature (Postgres-marked). The
  dates are a winter weekday, the autumn DST day and 14 July.
- **Refusals** (one line each):
  - the issue is too early;
  - there is no weather snapshot;
  - any lag, temperature or scale input is missing, with the region named.
- **Output:** one file per model version and day, with 13 × 48 rows (46 on the spring DST
  day). The schema is unchanged and `region_code` takes all 13 values.
- **Measured run:** a dry run on the real archive took about 60 s, mostly the Météo-France
  download. Its France forecast summed exactly to the regions.

### 5. Model artifact and promotion
- `gridcast train-gbm` fits the boosters on every mart date (2021-01-01 .. latest) with
  observed temperatures. It freezes `P` and the per-region CQR corrections from the gbm
  backtest's last 56 days of out-of-sample errors. Fitting them on training residuals would
  make the bands too narrow.
- Card (`hub.GbmCard`): `model.json` plus `lgbm/q05.txt`, `q50.txt` and `q95.txt` (LightGBM
  text models, ~2.4 MB each).
- Promotion stays a reviewed git change. Committing `models/production/**` triggers
  `promote.yml`, which pushes the card to the HF model repo and moves `production`.
  - The first time, it tags the commit `production` pointed to before as `mstl-baseline`.
  - The daily job issues both models, so the Level 1 MSTL keeps a live track to compare
    against. That comparison is the input to the Level 3 promotion gate.
- The API serves the production card's own forecast, for France and each region. It falls
  back to any model's latest forecast for dates issued before the promotion.

## Consequences
- **Static calibration:** live intervals use corrections frozen at export
  (calibration window 2026-10-06..2026-11-30). They are not refitted daily. Two paths fix
  this:
  - quarterly `train-gbm` and a new promotion until Level 3;
  - after that, ACI on the live track.
- **Load track:** the backtest load inputs are consolidated, but live inputs are `tr` as of
  t0. The live track will show how much that costs, once cons-def catches up (Level 3
  reconcile job).
- **Where RTE still wins:** winter (1,653 vs 1,415 MW), bridge days and Christmas week. These
  are the next modelling targets: smoothed or lagged temperature, more stations, and holiday
  interactions.
- **Issue job:** it now depends on data.gouv.fr and the OVH mirror being reachable. If they
  are not, the LightGBM issue is refused and the MSTL baseline still issues.
- **Golden replays** with weather move to weekend 7, together with the alerting work they
  test. The Storm Ciarán and December 2022 events predate the honest weather archive
  (2024-01-19), so they will run with observed weather and be labelled as such.

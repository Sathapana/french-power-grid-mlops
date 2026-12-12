# ADR-0015: Drift checks by weather regime, and a promotion gate on the shadow track

**Status:** accepted (2026-12-12). Level 3, weekend 11.

## Context
The plan's Level 3 asks for two things:
- Drift reports "split by weather regime, to separate covariate drift from model
  degradation" (with Evidently).
- A promotion gate: a challenger replaces the champion only if it beats it on pinball loss
  and stays within the coverage band over the last weeks of the live shadow track.

Until now, promotion was a commit with no live evidence, and nothing watched the inputs.

## Decision

### 1. The issuer keeps what it saw
Every LightGBM issue writes its feature rows to `features/date=D/<version>__<stamp>.parquet`,
next to the forecast and in the same commit. Drift then compares what the model actually
received, not a rebuild.

### 2. Reference: the served model's backtest, by season
**What it holds:**
- `reference.parquet` beside the card: the backtest rows of the served model (forecast
  weather, February 2024 – November 2026), one slot in four;
- its features, actuals and band.

**How it ships:** 7.2 MB. `train-gbm` writes it, and the export uploads it. Only the drift job
downloads it.

**How it is compared:** live days are compared with reference days within 21 days of the
same day of the year. December is judged against Decembers.

### 3. Rules, calibrated on the backtest itself
**Calibration:** every 28-day window of the backtest (every 14 days, 70 windows) against
the rest of it.

| Signal | Rule | Backtest windows | Use |
|---|---|---|---|
| Error ratio within a regime (cold < 10 °C daily mean, else mild): live MAPE ÷ reference MAPE | > 1.5 | max 1.42, 95th percentile 1.29–1.32 | **degradation: retraining recommended** |
| Novelty: share of live values outside the season's 1–99% reference range, per feature | > 10% | about 2% typical; > 10% only in the Nov 2025 cold onset and the Jul 2026 heat | covariate drift, reported |
| Pooled 90% coverage | < 0.80 | once, in the Nov 2025 cold onset | under-coverage, reported (band tracking answers it first) |
| PSI per feature | not used | median 0.44–0.5 for an ordinary window | a 0.25 alarm would ring every week |

**Why the regime split matters:**
- A cold month raises every model's error, and novelty reports the inputs that moved.
- Degradation compares errors only within the same regime and season, so a cold spell
  alone does not recommend a retrain.

**On the backtest's 3 known periods:**

| Window | Novelty (covariate drift) | Degradation |
|---|---|---|
| November 2026 | none | none |
| December 2025, after the cold onset | 12% (`temp_minus_lag_168h`) | none |
| July 2026 heat | 15% (`temp_day_mean`) | none |

**The weekly run:** `drift.yml` (Mondays) writes `reports/drift/date=D/<version>.json` to the
Hub. When retraining is recommended, it opens an issue labelled `gridcast-drift` for that
version, then comments on it in later weeks.

### 4. Evidently is not used
Version 0.7.23 fails to import under the project's pandas 3.1.2: it imports
`pandas.core.dtypes.common.infer_dtype_from_object`, which pandas removed.

It would also add 79 packages (including scikit-learn, scipy, plotly and nltk) to a weekly
job, for a report whose presets neither split by regime nor score the model's errors. The
checks above are about 150 lines and tested.

### 5. Shadow track and gate
**Shadow track:** a candidate card committed to `models/challenger/` is exported under the
`challenger` tag. `issue.yml` issues it daily next to production; with no tag, the step
skips.

**Gate:** before `promote.yml` moves `production` to a newly committed card, `gridcast gate`
compares the two versions. It uses only target dates both issued, with every slot's actual
known, on the series both forecast. The challenger needs:
- at least 28 such days;
- a mean pinball loss (q05, q50, q95) below production's;
- 90% coverage within 0.87–0.93 (the backtest champion rule of ADR-0010, now live).

The gate fails the job, and the tag does not move.

**Exceptions:**
- A card with production's own version (a metadata edit, such as enabling band tracking)
  passes without a track.
- A manual run can skip the gate for an emergency rollback.

## Consequences
- **Live features:** the drift job has nothing to judge until the first LightGBM issue has
  features (from 13 December 2026). A regime is judged only once it has at least 26
  series-days.
- **Retraining stays local:** it needs the warehouse. A drift issue asks for it, and the
  new card then earns production through 4 weeks of shadow track, not through a backtest
  alone.
- **Shadow track cost:** every challenger issue adds a forecast and a features file per day
  to the archive, about 100 KB.
- **Still open:** reconciling `tr` against cons-def (Level 3, weekend 12) needs consolidated
  data for the collector's period, which RTE publishes about 3 months late.

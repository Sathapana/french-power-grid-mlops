# ADR-0013: Alert issues, verdict labels, and online band tracking

**Status:** accepted (2026-12-12). Level 3, weekend 9.

## Context
- **Precision is unmeasurable.** Since ADR-0011, alerts are written to the Hub and new
  incidents raise a workflow warning. The ≤ 2 false alarms per month target (ADR-0005) needs
  labels: the backtest's 3.2 incidents a month mix real events and noise.
- **The served band can drift.** The production card's conformal correction (ADR-0010) is
  frozen at training, while the backtest that justified it refitted the correction every
  day. A correction fitted on autumn days can under-cover in winter.

## Decision

### 1. One GitHub Issue per incident (`gridcast open-issues`, hourly after `alert`)
**What triggers an issue:** every incident in `alerts/` of the last 3 days has exactly one
issue, labelled `gridcast-alert` and `kind:load` or `kind:dq`.

**What the issue shows:**
- the incident's alerts: Paris time, region, kind, severity, actual, band;
- the model version and a link to the dashboard;
- how to label it.

**How it stays idempotent:**
- Alerts that join the incident later are added as a single comment.
- Hidden markers record the incident and the alert ids each issue or comment reports.
- Rerunning creates nothing.
- The step derives the issues from the archive, not from one alert run. A GitHub outage is a
  warning that the next hourly run repairs; it never fails the collector.

**Token:** the workflow's own `GITHUB_TOKEN` (`issues: write`). Issues it opens trigger no
workflow.

### 2. Verdict labels back to the Hub (`labels-sync.yml`)
**Verdicts:** a person adds one label per issue.

| Label | Meaning |
|---|---|
| `true_outage` | real load drop or surge (outage, strike, grid event) |
| `weather_regime` | real deviation from weather the forecast missed |
| `upstream_data_glitch` | the data was wrong or late |
| `false_alarm` | the rule fired on noise |

**Sync:** labelling or closing an alert issue triggers the sync (a nightly run is the
backstop). It rewrites `labels/incidents.parquet`, one row per issue, and commits nothing
when no label changed. Two verdicts on one issue are recorded as `conflict`.

**Precision** (`gridcast alert-report`, dashboard):
- It counts per incident, the unit a person labels.
- Every verdict except `false_alarm` is a true detection: the deviation was real, only its
  cause differs.
- False alarms per 30 days use the period's real length, so a partial month is not
  flattered.

### 3. Online tracking of the served band
Each side of the band moves by the running sum of its own misses:
```
offset_side(D) = 0.02 × Σ over issued days k ≤ D-2 of (miss_side(k) − 0.05)
q05' = q05 − offset_lo × q50        q95' = q95 + offset_hi × q50
```
- **The method:** quantile tracking (Angelopoulos, Candès and Tibshirani, 2023), the
  scale-space form of ACI (Gibbs and Candès, 2021).
- **Misses:** measured on the band *as issued*.
- **No state file:** the issuer rebuilds the sum at each issue from the card version's issued
  files and the actuals as of t0.
- **Reset:** a new card version starts from zero.
- **Configuration:** it lives in the card (`tracking`). A card without it keeps the frozen
  band.

Measured over the backtest from 2024-04-01 (`scripts/band_tracking.py`):

| Band | Coverage | Winter | France, worst month | Region-months < 80% | France Winkler (MW) |
|---|---|---|---|---|---|
| CQR rolled daily (the backtest's `lgbm_wls_cqr`) | 0.885 | 0.903 | 0.651 | 8.4% | 6,797 |
| CQR frozen per quarter | 0.871 | 0.818 | 0.590 | 23.1% | 7,113 |
| CQR frozen once (served, never retrained) | 0.886 | 0.848 | 0.753 | 14.2% | 6,668 |
| frozen once + tracking η = 0.01 | 0.899 | 0.899 | 0.716 | 4.1% | 6,722 |
| **frozen once + tracking η = 0.02** | 0.899 | 0.912 | 0.767 | **2.4%** | 6,773 |
| frozen once + tracking η = 0.05 | 0.900 | 0.914 | 0.828 | 0.5% | 7,302 |
| frozen per quarter + tracking η = 0.02 | 0.898 | 0.921 | 0.720 | 4.0% | 6,940 |

**Why η = 0.02:**
- Frozen corrections leave 14–23% of region-months below 80% coverage.
- η = 0.02 cuts that to 2.4% and brings coverage to 0.90.
- Its Winkler score (a width-plus-miss penalty) stays below the daily-rolled CQR's.
- Larger steps hold coverage tighter, but the band jitters and widens: Winkler +8% at
  η = 0.05.

**Lag:** 3 days instead of 2 costs 5% Winkler. D-2 is the last day complete at D-1 noon.

**Card version:** the production card gains `tracking` with its version unchanged. Its
boosters, reconciliation and corrections are the same. The offsets start at zero, since
the card has issued nothing yet, and stay at zero until its first issued day is 2 days old.

## Consequences
- **Labelling is manual work:** about 3 incidents a month, by the backtest. An unlabelled
  incident counts in the incident rate, not in precision.
- **Tracking reacts in days, not hours.** A one-day event (a storm, a strike) moves the next
  days' band by at most 0.02 × 0.95 ≈ 2% of q50 per side, and must still be caught by the
  alert rule, as the golden replays check.
- **Alerts:** the alert rule judges the band as issued, so it includes tracking.
- **Still to do (later weekends):**
  - monthly reconciliation of `tr` against cons-def: needs about 3 months of collector
    history;
  - drift reports by weather regime;
  - the per-fuel supply detector;
  - promotion gates on the live shadow track.

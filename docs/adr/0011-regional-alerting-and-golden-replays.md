# ADR-0011: Hourly alerting for 13 series and LightGBM golden replays

**Status:** accepted (2026-12-12). Level 2, weekend 7.

## Context
ADR-0005 defines the alert rule: 2 consecutive slots outside the 90% band, severity ≥ 1, a
2 h cooldown, and DQ blocking. It was tuned on MSTL's national forecasts. Since ADR-0010,
the issuer forecasts France and 12 regions with conformalized bands, and nothing yet runs
the rule on the live track.

## Decision

### 1. The rule is unchanged, checked on the served pipeline first
Replayed over the LightGBM backtest (`lgbm_wls_cqr`, 1 Feb 2024 – 30 Nov 2026, actuals =
consolidated data):

| Measure | Result |
|---|---|
| Load alerts per series, ordinary days | 0.31–0.89 per 30 days (France 0.49) |
| All 13 series | 223 alerts, 6.6 per 30 days |
| Grouped into incidents (below) | 108 incidents, **3.2 per 30 days** |
| DST days and public holidays | 5 alerts in 508 series-days |
| Flat lines in consolidated or `tr` regional data | none |

The severity floor of ADR-0005 carries over without retuning.

**The 3.2 incidents a month are not all false alarms.** The ≤ 2 false alerts a month target
counts false alarms only, and some incidents are real events. Precision needs labels
(Level 3).

### 2. Incidents, not alerts, are what pages
Weather and outages hit several regions at once. For example, on 13 April 2024 nine regions
alerted within a few hours.
- An alert joins an incident when it falls within 2 h of that incident's last alert, in any
  region of the same family (load or DQ).
- Only a new incident pages: a GitHub Actions warning on the collect run now; an Issue in
  Level 3.

### 3. `gridcast alert`, every hour after `collect`
- **What is judged:** today's and yesterday's forecasts (Paris dates). It uses the
  production card's own forecast, or the latest of any model if production issued none.
  Actuals are the revision log's latest values.
- **When a slot is judged:** once its actual exists. A slot still without an actual 2 h
  after it ends counts as `dq_missing`. When collect runs at :17, the `tr` feed already holds
  values up to :00 (lag measured: 17–32 min).
- **Append-only:**
  - new alerts go to `alerts/date=D/<stamp>.parquet`, keyed by date, region, kind and slot;
  - a run with nothing new commits nothing;
  - a later `tr` revision never retracts an alert that was raised.
- **Measured run:** a dry run on the real archive at 2026-12-12 10:16 UTC judged the first
  live forecast (MSTL, 11 Dec). It raised no alert: MAE was 3,409 MW and coverage 52%, but
  no slot reached severity 1.

### 4. Golden replays for the served pipeline (`eval/gbm_golden.py`)
Each fixture holds the served forecast (WLS + CQR) and the actuals for one event day, for
13 series. CI checks the alert behaviour without Postgres or boosters.
`gridcast golden-gbm --build` re-cuts the fixtures:
- **2024+ events** come from the backtest (honest forecast weather).
- **Earlier events** are "oracle" replays. A refit on data up to D-60 scores D-58..D with
  *observed* weather, so the calibration window is out of sample too. Observed weather makes
  these replays optimistic about temperature.

Expectations were set after looking at each replay:

| Event | Source | Alerts | Expected |
|---|---|---|---|
| Spring DST 2026-03-29 | backtest | none | none in any series |
| Autumn DST 2025-10-26 | backtest | none | none |
| Assumption 2025-08-15 | backtest | none | none |
| Cold onset 2025-11-18 | backtest | FR 3, Pays de la Loire 5, Brittany 1 | France and Pays de la Loire page |
| Brittany feed frozen 14:00–16:30 (synthetic) | backtest | DQ in Brittany only | DQ there, no load alert |
| Storm Ciarán 2023-11-02 | oracle | Brittany 6, from 03:30 | Brittany pages, nothing else |
| Cold snap 2022-12-12 | oracle | none (France MAE 4.0 GW, inside the band) | none |

- **Storm Ciarán** is the case for regional forecasts. The outages cut Brittany's load
  overnight; France's band absorbs this, Brittany's does not.
- **The 18 Nov 2025 cold onset still pages** with honest weather. France's MAE that day is
  5.2 GW: the forecast weather did not carry the drop well enough. It is a modelling target
  (ADR-0010) as well as a real event the rule must keep catching.
- The plan named Normandy for Ciarán too. Normandy does not alert, so the expectation
  follows the data.

## Consequences
- **Not yet in the archive's viewer:** the `alerts/` table gets a dataset-card config only
  once the first alert exists. A config whose pattern matches no file is untested against
  the HF viewer, which already failed once on this card.
- **Open question, 13 April 2024:** nine regions alert from midday, while France stays inside
  its band. The cause is not identified, so this day is kept out of the golden set until
  someone labels it (Level 3).
- **Paging channel:** a page is a workflow warning only. The plan's Level 3 step moves pages
  to GitHub Issues with labels, to measure precision.

## Correction (2026-12-12): an alert exactly 2 h later joins its incident
**The bug:** the 108 incidents above count an alert that comes exactly 2 h after an
incident's last alert as part of that incident. `monitor.assign_incidents` used `< 2 h`
instead, while `alerts.evaluate` re-alerts a series still outside its band exactly every
2 h. So one lasting deviation would have opened a new incident, page and GitHub issue
every 2 hours. On the backtest that meant 153 incidents instead of 108.

**The fix:** `≤ 2 h`, with a test. No live alert had been raised yet, so no duplicate issue
exists. The backtest's incident list (ADR-0012) is built with the corrected rule.


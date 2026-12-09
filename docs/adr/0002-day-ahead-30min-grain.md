# ADR-0002: Day-ahead forecast at 30-minute grain

**Status:** accepted (2026-12-09)

## Context
- In national `cons-def`, consumption, the generation mix and `taux_co2` are filled only on
  every other 15-min row for all of 2012–2026, so they are effectively 30-min.
  `prevision_j1` and `prevision_j` are filled every 15 min.
- Regional `cons-def` is 30-min. Only `tr` is truly 15-min, and it covers just a few months.
- The operational benchmark is RTE's day-ahead forecast `prevision_j1`, published the day
  before.

## Decision
- **Product:** a day-ahead probabilistic forecast, issued once a day at **D-1 12:00
  Europe/Paris**.
- **Shape:** **48 × 30-min slots** of day D (46 or 50 on DST days), with quantiles
  q05/q50/q95.
- **Comparison:** against `prevision_j1` at :00 and :30.
- **15-min data** is still ingested and kept for DQ checks (flat lines, freshness) and for
  display.

## Upstream DST quirks (verified 2026-12-09)
- **Autumn:** on every autumn DST day, **every éCO2mix dataset** (cons-def 2012–2025 and
  `tr` 2026-10-25, national and regional) leaves out the first occurrence of the repeated
  02:00–02:45 hour. UTC 00:00–00:45 is missing entirely, so the day has 48 half-hours, not
  50.
- **Spring:** days have 46 slots, but cons-def (every year 2012–2026, national and regional)
  emits **two rows per UTC instant from 01:00 to 01:45**:
  - one labelled with the real local time (03:xx);
  - one labelled with the non-existent local hour (02:xx), carrying different values at
    :30.

  `normalize()` keeps the row whose `heure` label matches `date_heure` in Paris time. Each
  label family is internally coherent (the regions sum to the national figure), so taking
  rows in file order would mix families and break the hierarchy. That is exactly the bug
  this check caught.
- **dbt tests:**
  - `stg_reference__calendar.expected_slots_published` is 46 / 48 / 48, and
    `assert_slots_per_paris_day` uses it.
  - The cons-def coherence test has no exclusions.
  - Any other gap must be listed in the `known_data_gaps` seed, with a reason.
- **Forecasts:** still issue 50 slots on autumn days. The first-hour pair is excluded from
  scoring and alerting because no actual will ever be published for it.

## Consequences
- The brief's "96 slots" becomes 48.
- 13+ years of consistent history are available for training.
- Anomaly detection compares actual `tr` values against the bands **issued in advance**.
  It isn't a nowcast.

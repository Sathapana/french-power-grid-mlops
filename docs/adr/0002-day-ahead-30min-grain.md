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

## Upstream DST gap (verified 2026-12-09 on the loaded backfill)
- On every autumn DST day, both cons-def datasets **leave out the first occurrence of the
  repeated 02:00–02:45 hour**. UTC 00:00–00:45 is missing entirely, so the day has 48 filled
  half-hours instead of 50. This holds for every year from 2012 to 2025, national and
  regional.
- Spring days are correct at 46 slots.
- **Weekend-2 dbt tests:** expected filled slots per Paris day are 46 for spring, **48 for
  autumn in cons-def (known gap, flagged, not failing)**, and 48 otherwise.
- **Forecasts:** still issue 50 slots on autumn days. Those two slots are excluded from
  scoring because the actuals don't exist.

## Consequences
- The brief's "96 slots" becomes 48.
- 13+ years of consistent history are available for training.
- Anomaly detection compares actual `tr` values against the bands **issued in advance**.
  It isn't a nowcast.

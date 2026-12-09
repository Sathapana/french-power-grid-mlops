# ADR-0005: Success bar and alerting policy

**Status:** accepted (2026-12-09)

## Success bar
- **Point forecast:** beats `t-168h` persistence and the calendar quantile band clearly, and
  comes within **15% of RTE `prevision_j1` MAE** on the honest track. Beating RTE outright
  is not required: its operational day-ahead error is about 1.5–2.5% MAPE.
- **Calibration:** nominal 90% intervals reach **87–93%** coverage on the honest track. RTE
  publishes no intervals, so this is where the project adds value.
- **Promotion gate (L3):** a challenger replaces the champion only if it beats it on pinball
  loss and stays inside the coverage band over the last N weeks of the live shadow track.

## Alert rule
- **Load alert:** fires when the actual `tr` value falls outside the 90% band issued at D-1
  for **2 or more consecutive 30-min slots**.
- **Cooldown:** repeats of the same alert within **2 h** are suppressed.
- **Severity:** the exceedance divided by the band width.
- **DQ alerts:** flat lines (zero-variance windows) and missing slots raise their own alert
  type, and **block** load alerts for the affected window.
- **Supply-mix alert (L3):** a robust z-score per fuel against a calendar-matched baseline,
  as its own alert type. It covers the 2023 strikes.

## Human-in-the-loop labelling (L3)
- Each alert opens a GitHub Issue, labelled `true_outage` / `weather_regime` /
  `upstream_data_glitch` / `false_alarm`.
- A nightly job syncs the labels into the archive.
- Alert precision and false alerts per month (target ≤ 2) are computed from these labels.

## Amendment (2026-12-10): severity floor for load alerts
The data contradicted the rule as written. Over the 2024-2026 backtest (MSTL, rolling
28-day bands), "2 consecutive slots outside the 90% band" fired on 34% of ordinary days,
about **44 alerts per 30 days**, and on 4 of 5 DST days and 22 of 29 holidays. A 90% band
leaves 10% of slots outside by design, and errors come in streaks, so this was expected.

A load alert now also needs **severity >= 1** at the firing slot: the actual is beyond the
band by at least one band width. Measured on the same backtest:

| Rule | Alerts / 30 ordinary days | DST days alerting | Holidays alerting | 18 Nov 2025 cold onset |
|---|---|---|---|---|
| 90% band, 2 slots | 43.8 | 4/5 | 22/29 | 12 |
| 98% band, 4 slots | 13.6 | 3/5 | 6/29 | 12 |
| **90% band, 2 slots, severity >= 1** | **0.9** | **0/5** | **0/29** | **7** |

The band itself stays at 90% (it is also what calibration is scored on). The constant is
`gridcast.alerts.MIN_SEVERITY`.
